"""Loopback Starlette application for diagnostics v1.

Routes are thin adapters over the shared registry, SQLite journal and run
manager.  The static lab bundle is served at the same loopback origin from the
separate Vite lab entry; no privileged controls live in the public showcase.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import re
import threading
from contextlib import asynccontextmanager
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import Request
from starlette.responses import RedirectResponse, Response
from starlette.routing import Route

from . import SCHEMA_VERSION, models as m
from .auth import AuthState, Session
from .errors import ServiceError
from .importers import prepare_artifact_import
from .jsonutil import StrictJsonError, canonical_json_bytes, canonical_json_dumps, strict_json_loads
from .registry import OPERATIONS, OPERATION_BY_NAME, capabilities as build_capabilities
from .simulator import RunManager
from .store import JournalStore

SECURITY_HEADERS: list[tuple[bytes, bytes]] = [
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"cache-control", b"no-store"),
]
LAB_CSP = (
    "default-src 'self'; connect-src 'self'; img-src 'self' data:; "
    "style-src 'self' 'unsafe-inline'; script-src 'self'; object-src 'none'; "
    "base-uri 'none'; frame-ancestors 'none'"
)
_ASSET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_DIGITS_RE = re.compile(r"^(0|[1-9][0-9]*)$")

MIME_TYPES = {
    ".js": "text/javascript",
    ".css": "text/css",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
}


def _cookie_from_header(headers: dict[str, str], name: str) -> str | None:
    raw = headers.get("cookie")
    if not raw:
        return None
    jar = SimpleCookie()
    try:
        jar.load(raw)
    except Exception:
        return None
    morsel = jar.get(name)
    return morsel.value if morsel is not None else None


def _error_dict(
    code: str,
    message: str,
    request_id: str | None = None,
    details: dict[str, str | int | bool | None] | None = None,
) -> dict[str, Any]:
    return m.ErrorResponse(
        error=m.ErrorDetail(
            code=code,
            message=message,
            request_id=request_id,
            details=details or {},
        )
    ).model_dump(mode="json")


def _canonical_response(status: int, model: Any, extra_headers: list[tuple[bytes, bytes]] | None = None) -> Response:
    if hasattr(model, "model_dump"):
        payload = model.model_dump(mode="json")
    else:
        payload = model
    body = canonical_json_bytes(payload)
    response = Response(content=body, status_code=status, media_type=None)
    response.raw_headers = [
        (k, v)
        for k, v in response.raw_headers
        if k.lower() != b"content-type"
    ]
    response.raw_headers.insert(0, (b"content-type", b"application/json"))
    if extra_headers:
        response.raw_headers.extend(extra_headers)
    return response


class LabSecurityMiddleware:
    """Exact Host + same-origin + operator-capability/session + CSRF gate."""

    def __init__(self, app: Any, auth: AuthState):
        self.app = app
        self.auth = auth

    async def _error(self, send: Any, status: int, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        body = canonical_json_bytes(_error_dict(code, message, details=details))
        headers = list(SECURITY_HEADERS) + [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        raw_headers = scope.get("headers", [])
        header_pairs = [(k.decode("latin1").lower(), v.decode("latin1")) for k, v in raw_headers]
        headers: dict[str, str] = {}
        duplicate_headers: set[str] = set()
        for key, value in header_pairs:
            if key in headers:
                duplicate_headers.add(key)
            headers[key] = value
        if "host" in duplicate_headers:
            await self._error(send, 400, "invalid_host", "duplicate Host header")
            return
        host = headers.get("host")
        if host != self.auth.expected_host:
            await self._error(send, 400, "invalid_host", "Host must exactly match the loopback origin")
            return
        origin = headers.get("origin")
        if origin is not None and origin != self.auth.expected_origin:
            await self._error(send, 403, "forbidden_origin", "foreign or null Origin is not allowed")
            return
        path = scope.get("path", "")
        method = scope.get("method", "GET")
        state = scope.setdefault("state", {})
        state["principal"] = None
        state["session"] = None
        if path.startswith("/diag/v1/") and path != "/diag/v1/session":
            capability = headers.get("x-q4sm-diag-capability")
            if capability is not None:
                grant = self.auth.resolve_capability(capability)
                if grant is None:
                    await self._error(send, 401, "invalid_capability", "operator capability is invalid")
                    return
                state["principal"] = grant.name
                state["scopes"] = sorted(grant.scopes)
            else:
                session = self.auth.get_session(
                    _cookie_from_header(headers, "q4sm_diag_session")
                )
                if session is None:
                    await self._error(send, 401, "unauthenticated", "operator capability or lab session is required")
                    return
                state["principal"] = session.principal
                state["scopes"] = sorted(session.scopes)
                state["session"] = session
                if method not in ("GET", "HEAD"):
                    csrf = headers.get("x-q4sm-csrf")
                    if not csrf or not hmac.compare_digest(csrf.encode(), session.csrf.encode()):
                        await self._error(send, 403, "csrf_invalid", "per-session CSRF header is required for writes")
                        return

        async def wrapped_send(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                existing = list(message.get("headers", []))
                existing_names = {k.lower() for k, _ in existing}
                for k, v in SECURITY_HEADERS:
                    if k not in existing_names:
                        existing.append((k, v))
                if path in ("/lab", "/lab/") or path.startswith("/assets/"):
                    if b"content-security-policy" not in existing_names:
                        existing.append((b"content-security-policy", LAB_CSP.encode()))
                message["headers"] = existing
            await send(message)

        await self.app(scope, receive, wrapped_send)


def _require_json_content_type(request: Request) -> None:
    raw = request.headers.get("content-type")
    if not raw:
        raise ServiceError(415, "unsupported_media_type", "Content-Type must be application/json")
    media = raw.split(";", 1)[0].strip().lower()
    if media != "application/json":
        raise ServiceError(415, "unsupported_media_type", "Content-Type must be application/json")


async def _read_body_bounded(request: Request, max_bytes: int) -> bytes:
    length_header = request.headers.get("content-length")
    if length_header is not None:
        if not and_digits(length_header):
            raise ServiceError(400, "invalid_content_length", "Content-Length must be a non-negative decimal integer")
        if int(length_header) > max_bytes:
            raise ServiceError(413, "payload_too_large", f"request body exceeds {max_bytes} bytes")
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise ServiceError(413, "payload_too_large", f"request body exceeds {max_bytes} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def and_digits(value: str) -> bool:
    return bool(re.fullmatch(r"[0-9]+", value))


async def _read_strict_json(request: Request, max_bytes: int, *, allow_empty: bool = False) -> Any:
    _require_json_content_type(request)
    raw = await _read_body_bounded(request, max_bytes)
    if not raw.strip():
        if allow_empty:
            return {}
        raise ServiceError(400, "invalid_json", "request body is empty")
    try:
        return strict_json_loads(raw)
    except StrictJsonError as exc:
        raise ServiceError(400, "invalid_json", f"strict JSON parse failed: {exc}") from exc
    except RecursionError as exc:
        raise ServiceError(400, "invalid_json", "JSON nesting exceeds bounded parser depth") from exc


def _rid_from_dict(data: Any) -> str | None:
    if isinstance(data, dict):
        rid = data.get("request_id")
        if isinstance(rid, str) and _REQUEST_ID_RE.fullmatch(rid):
            return rid
    return None


def _validate_model(model_cls: type[m.StrictModel], data: Any, *, request_id: str | None = None) -> m.StrictModel:
    try:
        return model_cls.model_validate(data)
    except ValidationError as exc:
        fields = []
        for err in exc.errors():
            loc = err.get("loc") or ("?",)
            fields.append(".".join(str(x) for x in loc))
        fields = sorted(set(fields))
        raise ServiceError(
            400,
            "invalid_request",
            "request does not match the strict operation schema: " + ", ".join(fields),
            request_id=request_id,
            details={"fields": ",".join(fields)},
        ) from exc


def _parse_query(request: Request, allowed: set[str], int_fields: set[str] = frozenset()) -> dict[str, Any]:
    data: dict[str, Any] = {}
    seen: set[str] = set()
    for key, value in request.query_params.multi_items():
        if key not in allowed:
            raise ServiceError(400, "invalid_request", f"unknown query parameter: {key}", details={"field": key})
        if key in seen:
            raise ServiceError(400, "invalid_request", f"duplicate query parameter: {key}", details={"field": key})
        seen.add(key)
        if key in int_fields:
            if not and_digits(value):
                raise ServiceError(400, "invalid_request", f"query parameter {key} must be a non-negative decimal integer", details={"field": key})
            data[key] = int(value)
        else:
            data[key] = value
    return data


class StreamRegistry:
    def __init__(self, max_clients: int):
        self.max_clients = max_clients
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {}

    def acquire(self, run_id: str) -> bool:
        with self._lock:
            count = self._counts.get(run_id, 0)
            if count >= self.max_clients:
                return False
            self._counts[run_id] = count + 1
            return True

    def release(self, run_id: str) -> None:
        with self._lock:
            count = self._counts.get(run_id, 0)
            if count <= 1:
                self._counts.pop(run_id, None)
            else:
                self._counts[run_id] = count - 1

    def current(self, run_id: str) -> int:
        with self._lock:
            return self._counts.get(run_id, 0)


class SSEStreamResponse:
    """Cursor-based SSE representation of events_read using ASGI streaming."""

    media_type = "text/event-stream"

    def __init__(
        self,
        *,
        store: JournalStore,
        run_id: str,
        after: int,
        filters: dict[str, Any],
        limits: m.RunLimits,
        service_limits: m.ServiceLimits,
        registry: StreamRegistry,
        test_before_refill: Any | None = None,
        principal: str | None = None,
    ):
        self.store = store
        self.run_id = run_id
        self.principal = principal
        self.after = after
        self.filters = filters
        self.limits = limits
        self.service_limits = service_limits
        self.registry = registry
        # Optional test-only async hook to gate a refill deterministically; never set by HTTP routes.
        self.test_before_refill = test_before_refill

    def _matches(self, event_dict: dict[str, Any]) -> bool:
        for field in ("phase", "position", "layer", "rank", "kind"):
            expected = self.filters.get(field)
            if expected is not None and event_dict.get(field) != expected:
                return False
        return True

    async def _send_asgi(self, send: Any, message: dict[str, Any]) -> bool:
        """Bound every ASGI send, including response.start and the final empty body."""
        try:
            await asyncio.wait_for(
                send(message),
                timeout=self.limits.subscriber_stall_timeout_ms / 1000.0,
            )
            return True
        except Exception:
            return False

    async def _send_chunk(self, send: Any, chunk: bytes) -> bool:
        return await self._send_asgi(
            send,
            {"type": "http.response.body", "body": chunk, "more_body": True},
        )

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        stalled = False
        peak_pending = 0
        disconnected = asyncio.Event()
        queue_capacity = self.limits.subscriber_queue_records
        q: asyncio.Queue[Any] = asyncio.Queue(maxsize=queue_capacity)
        pump_done = asyncio.Event()
        cursor = self.after
        filters_active = any(v is not None for v in self.filters.values())

        async def receive_watch() -> None:
            try:
                while True:
                    msg = await receive()
                    if msg.get("type") == "http.disconnect":
                        disconnected.set()
                        return
            except Exception:
                disconnected.set()

        async def pump() -> None:
            nonlocal cursor, peak_pending
            try:
                while not disconnected.is_set():
                    if self.test_before_refill is not None:
                        await self.test_before_refill(cursor)
                    try:
                        window = self.store.get_cursor_window(self.run_id, cursor, principal=self.principal)
                    except ServiceError as exc:
                        if exc.code != "stale_cursor":
                            raise
                        details = exc.details
                        recovery_cursor = int(details["recovery_cursor"])
                        low_seq = int(details["low_seq"])
                        high_seq = int(details["high_seq"])
                        missing_from = str(details.get("missing_from", cursor + 1))
                        missing_to = str(details.get("missing_to", recovery_cursor))
                        gap_payload = canonical_json_dumps(
                            {
                                "run_id": self.run_id,
                                "scope": "stream",
                                "reason": "journal_retention",
                                "dropped_count": max(1, recovery_cursor - cursor),
                                "from_seq": missing_from,
                                "to_seq": missing_to,
                                "missing_from_seq": missing_from,
                                "missing_to_seq": missing_to,
                                "recovery_cursor": str(recovery_cursor),
                                "next_cursor": str(recovery_cursor),
                                "low_seq": str(low_seq),
                                "high_seq": str(high_seq),
                            }
                        )
                        # Explicit loss notification; never advance a filtered checkpoint
                        # silently over events evicted while this stream was open.
                        await q.put(("gap", recovery_cursor, "gap", gap_payload))
                        peak_pending = max(peak_pending, q.qsize())
                        cursor = recovery_cursor
                        continue
                    if not window.rows:
                        if window.terminal_seq is not None and cursor >= window.high_seq:
                            return
                        await asyncio.sleep(0.02)
                        continue
                    terminal_seq = window.terminal_seq
                    for seq, event_json, _size in window.rows:
                        if disconnected.is_set():
                            return
                        event_dict = json.loads(event_json)
                        is_terminal_scanned = terminal_seq is not None and seq >= terminal_seq
                        if self._matches(event_dict):
                            item: Any = ("event", seq, event_dict["kind"], event_json)
                        elif filters_active:
                            checkpoint = canonical_json_dumps(
                                {
                                    "scanned_through": str(seq),
                                    "next_cursor": str(seq),
                                    "complete": is_terminal_scanned,
                                }
                            )
                            item = ("checkpoint", seq, "checkpoint", checkpoint)
                        else:
                            item = None
                        if item is not None:
                            # Backpressure, not a false overflow: a healthy client catches up through
                            # bounded records; a genuinely stalled reader is closed by send timeout.
                            await q.put(item)
                            peak_pending = max(peak_pending, q.qsize())
                        cursor = seq
                    if window.terminal_seq is not None and cursor >= window.high_seq:
                        return
            finally:
                pump_done.set()

        watch_task: asyncio.Task[Any] | None = None
        pump_task: asyncio.Task[Any] | None = None
        try:
            if not await self._send_asgi(
                send,
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", b"text/event-stream; charset=utf-8"),
                        (b"cache-control", b"no-cache, no-store"),
                        (b"x-accel-buffering", b"no"),
                        (b"connection", b"keep-alive"),
                    ],
                },
            ):
                stalled = True
                return
            watch_task = asyncio.create_task(receive_watch())
            pump_task = asyncio.create_task(pump())
            heartbeat_s = self.service_limits.heartbeat_ms / 1000.0
            loop = asyncio.get_running_loop()
            last_heartbeat = loop.time()
            try:
                while True:
                    if disconnected.is_set():
                        break
                    if pump_done.is_set() and q.empty():
                        break
                    try:
                        item = await asyncio.wait_for(q.get(), timeout=0.05)
                    except asyncio.TimeoutError:
                        if pump_done.is_set() and q.empty():
                            break
                        now = loop.time()
                        if now - last_heartbeat >= heartbeat_s:
                            if not await self._send_chunk(send, b": heartbeat\n\n"):
                                stalled = True
                                break
                            last_heartbeat = now
                        continue
                    kind = item[0]
                    if kind == "event":
                        _, seq, ekind, event_json = item
                        chunk = f"id: {seq}\nevent: {ekind}\ndata: {event_json}\n\n".encode("utf-8")
                    elif kind == "gap":
                        _, seq, _ekind, gap_json = item
                        chunk = f"id: {seq}\nevent: gap\ndata: {gap_json}\n\n".encode("utf-8")
                    else:
                        _, seq, _ekind, checkpoint = item
                        chunk = f"id: {seq}\nevent: checkpoint\ndata: {checkpoint}\n\n".encode("utf-8")
                    if not await self._send_chunk(send, chunk):
                        stalled = True
                        break
                if not stalled and not disconnected.is_set():
                    if not await self._send_asgi(
                        send,
                        {"type": "http.response.body", "body": b"", "more_body": False},
                    ):
                        stalled = True
            finally:
                disconnected.set()
                tasks = [task for task in (watch_task, pump_task) if task is not None]
                for task in tasks:
                    task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            try:
                self.store.record_runtime_stats(
                    self.run_id,
                    subscriber_peak=peak_pending if peak_pending > 0 else None,
                    subscriber_stall_disconnect=stalled,
                )
            except Exception:
                pass
            self.registry.release(self.run_id)


def create_app(
    store: JournalStore,
    manager: RunManager,
    auth: AuthState,
    *,
    lab_dist: Path,
    service_limits: m.ServiceLimits | None = None,
    shutdown_callback: Any = None,
    chat_service: Any | None = None,
) -> Starlette:
    limits = service_limits or m.ServiceLimits()
    stream_registry = StreamRegistry(limits.max_stream_clients)
    lab_dist = Path(lab_dist)
    assets_dir = lab_dist / "assets"

    def route_principal(request: Request) -> str:
        state = request.scope.get("state") or {}
        return str(state.get("principal") or "operator")

    def require_scopes(request: Request, *needed: str) -> str:
        state = request.scope.get("state") or {}
        scopes = set(state.get("scopes") or [])
        missing = [scope for scope in needed if scope not in scopes]
        if missing:
            raise ServiceError(
                403,
                "forbidden_scope",
                "authenticated principal lacks required scope(s): " + ", ".join(missing),
                details={"missing_scopes": ",".join(missing)},
            )
        return str(state.get("principal") or "operator")

    async def send_error(request: Request, exc: ServiceError) -> Response:
        return _canonical_response(
            exc.status,
            exc.error_response_dict(),
        )

    async def capabilities_route(request: Request) -> Response:
        if request.query_params:
            raise ServiceError(400, "invalid_request", "capabilities accepts no query parameters")
        require_scopes(request, "diag.read")
        data = _validate_model(m.EmptyRequest, {})
        del data
        return _canonical_response(
            200,
            build_capabilities(
                iq_profile=manager.iq_profile,
                chat_profile=chat_service.profile if chat_service is not None else None,
            ),
        )

    async def runs_route(request: Request) -> Response:
        if request.method == "GET":
            principal = require_scopes(request, "diag.read")
            query = _parse_query(
                request,
                {"source", "state", "cursor", "limit"},
                {"limit"},
            )
            req = _validate_model(m.RunsListRequest, query)
            return _canonical_response(200, store.list_runs(req, principal=principal))
        principal = require_scopes(request, "diag.capture")
        body = await _read_strict_json(request, limits.max_request_bytes)
        rid = _rid_from_dict(body)
        req = _validate_model(m.RunStartRequest, body, request_id=rid)
        try:
            ref, _created = manager.start_run(req, principal=principal)
        except ServiceError as exc:
            if exc.request_id is None:
                exc.request_id = req.request_id
            raise
        return _canonical_response(202, ref)

    async def run_status_route(request: Request) -> Response:
        principal = require_scopes(request, "diag.read")
        if request.query_params:
            raise ServiceError(400, "invalid_request", "run_status accepts no query parameters")
        req = _validate_model(m.RunStatusRequest, {"run_id": request.path_params["run_id"]})
        return _canonical_response(200, store.get_snapshot(req.run_id, principal=principal))

    async def cancel_route(request: Request) -> Response:
        principal = require_scopes(request, "diag.control")
        if request.query_params:
            raise ServiceError(400, "invalid_request", "run_cancel accepts no query parameters")
        body = await _read_strict_json(request, limits.max_request_bytes)
        if not isinstance(body, dict):
            raise ServiceError(400, "invalid_request", "cancel body must be a JSON object")
        rid = _rid_from_dict(body)
        body_model = _validate_model(m.CancelRequestBody, body, request_id=rid)
        data = {"run_id": request.path_params["run_id"], "request_id": body_model.request_id}
        req = _validate_model(m.RunCancelRequest, data, request_id=rid)
        header_pairs = [
            (key.decode("latin1").lower(), value.decode("latin1"))
            for key, value in (request.scope.get("headers") or [])
        ]
        expected_headers = {
            "x-q4sm-expected-chat-id": "chat_completion_id",
            "x-q4sm-expected-request-id": "request_id",
            "x-q4sm-expected-profile-id": "profile_id",
            "x-q4sm-expected-profile-generation": "profile_generation",
            "x-q4sm-expected-profile-sha256": "profile_sha256",
            "x-q4sm-expected-capture-preset": "capture_preset",
            "x-q4sm-expected-payload-sha256": "payload_sha256",
        }
        expected_binding: dict[str, str] = {}
        for header, field in expected_headers.items():
            values = [value for key, value in header_pairs if key == header]
            if len(values) > 1:
                raise ServiceError(400, "invalid_request", f"duplicate {header} header is not allowed", request_id=rid)
            if not values:
                continue
            value = values[0].strip()
            if not value or len(value) > 256:
                raise ServiceError(400, "invalid_request", f"{header} must be a non-empty bounded value", request_id=rid)
            expected_binding[field] = value
        snapshot = manager.cancel_run(req, principal=principal, expected_binding=expected_binding or None)
        return _canonical_response(200, snapshot)

    async def events_route(request: Request) -> Response:
        principal = require_scopes(request, "diag.read")
        query = _parse_query(
            request,
            {"after", "limit", "wait_ms", "phase", "position", "layer", "rank", "kind"},
            {"limit", "wait_ms", "position", "layer", "rank"},
        )
        data = {"run_id": request.path_params["run_id"], **query}
        req = _validate_model(m.EventsReadRequest, data)
        deadline = asyncio.get_running_loop().time() + req.wait_ms / 1000.0
        while True:
            page = store.get_events(req, principal=principal)
            if page.items or page.complete or page.scanned_through != req.after or req.wait_ms == 0:
                return _canonical_response(200, page)
            now = asyncio.get_running_loop().time()
            if now >= deadline:
                return _canonical_response(200, page)
            await asyncio.sleep(0.02)

    async def result_route(request: Request) -> Response:
        principal = require_scopes(request, "diag.read")
        if request.query_params:
            raise ServiceError(400, "invalid_request", "result_read accepts no query parameters")
        req = _validate_model(m.ResultReadRequest, {"run_id": request.path_params["run_id"]})
        return _canonical_response(200, store.get_result(req.run_id, principal=principal))

    async def chat_arms_route(request: Request) -> Response:
        principal = require_scopes(request, "diag.capture")
        if chat_service is None:
            raise ServiceError(503, "chat_binding_unavailable", "fixture chat binding service is not configured")
        if request.query_params:
            raise ServiceError(400, "invalid_request", "chat_arm accepts no query parameters")
        body = await _read_strict_json(request, limits.max_request_bytes)
        rid = _rid_from_dict(body)
        req = _validate_model(m.ChatArmRequest, body, request_id=rid)
        try:
            response = chat_service.issue_arm(principal, req)
        except ServiceError as exc:
            if exc.request_id is None:
                exc.request_id = req.request_id
            raise
        return _canonical_response(200, response)

    async def chat_runs_route(request: Request) -> Response:
        principal = require_scopes(request, "diag.capture")
        if chat_service is None:
            raise ServiceError(503, "chat_binding_unavailable", "fixture chat binding service is not configured")
        if request.query_params:
            raise ServiceError(400, "invalid_request", "chat_start accepts no query parameters")
        header_pairs = [
            (key.decode("latin1").lower(), value.decode("latin1"))
            for key, value in (request.scope.get("headers") or [])
        ]
        for name in ("authorization", "x-q4sm-chat-authorization", "x-api-key"):
            if sum(1 for k, _ in header_pairs if k == name) > 1:
                raise ServiceError(400, "chat_auth_ambiguous", f"duplicate {name} header is not allowed")
        headers = {k: v for k, v in header_pairs}
        chat_service.resolve_typed_chat_principal(headers, principal)
        body = await _read_strict_json(request, limits.max_request_bytes)
        rid = _rid_from_dict(body)
        req = _validate_model(m.ChatStartRequest, body, request_id=rid)
        try:
            response = chat_service.start_typed_chat(principal, req)
        except ServiceError as exc:
            if exc.request_id is None:
                exc.request_id = req.request_id
            raise
        return _canonical_response(202, response)

    async def chat_run_read_route(request: Request) -> Response:
        principal = require_scopes(request, "diag.read")
        if chat_service is None:
            raise ServiceError(503, "chat_binding_unavailable", "fixture chat binding service is not configured")
        query = _parse_query(request, {"after", "limit"}, {"limit"})
        data = {"run_id": request.path_params["run_id"], **query}
        req = _validate_model(m.ChatRunReadRequest, data)
        return _canonical_response(200, chat_service.read_chat_run(principal, req))

    async def artifacts_route(request: Request) -> Response:
        if request.method == "GET":
            principal = require_scopes(request, "diag.read")
            query = _parse_query(request, {"format", "cursor", "limit"}, {"limit"})
            req = _validate_model(m.ArtifactsListRequest, query)
            return _canonical_response(200, store.list_artifacts(req, principal))
        principal = require_scopes(request, "diag.capture")
        if request.query_params:
            raise ServiceError(400, "invalid_request", "artifact_import accepts no query parameters")
        body = await _read_strict_json(request, limits.max_import_request_bytes)
        rid = _rid_from_dict(body)
        req = _validate_model(m.ArtifactImportRequest, body, request_id=rid)
        try:
            prepared = prepare_artifact_import(req, limits)
        except ServiceError as exc:
            if exc.request_id is None:
                exc.request_id = req.request_id
            raise
        record = store.create_artifact(principal, prepared)
        return _canonical_response(201, record)

    async def artifact_read_route(request: Request) -> Response:
        principal = require_scopes(request, "diag.read")
        query = _parse_query(request, {"part", "offset", "length"}, {"length"})
        data = {"artifact_id": request.path_params["artifact_id"], **query}
        req = _validate_model(m.ArtifactReadRequest, data)
        return _canonical_response(200, store.read_artifact(req, principal))

    async def stream_route(request: Request) -> Response:
        principal = require_scopes(request, "diag.read")
        query = _parse_query(
            request,
            {"after", "phase", "position", "layer", "rank", "kind"},
            {"position", "layer", "rank"},
        )
        last_event_id = request.headers.get("last-event-id")
        if last_event_id is not None:
            if not and_digits(last_event_id):
                raise ServiceError(400, "invalid_cursor", "Last-Event-ID must be a non-negative decimal integer")
            after_value = last_event_id
        else:
            after_value = query.get("after", "0")
        data = {"run_id": request.path_params["run_id"], "after": after_value}
        for field in ("phase", "position", "layer", "rank", "kind"):
            if field in query:
                data[field] = query[field]
        req = _validate_model(m.StreamQuery, data)
        # Validate cursor/filter shape before opening the stream.
        initial_probe = m.EventsReadRequest(
            run_id=req.run_id,
            after=req.after,
            limit=1,
            wait_ms=0,
            phase=req.phase,
            position=req.position,
            layer=req.layer,
            rank=req.rank,
            kind=req.kind,
        )
        store.get_events(initial_probe, principal=principal)
        snapshot = store.get_snapshot(req.run_id, principal=principal)
        run_limits = snapshot.descriptor.limits
        if not stream_registry.acquire(req.run_id):
            raise ServiceError(429, "stream_limit", "at most four SSE clients are allowed per run")
        try:
            return SSEStreamResponse(
                store=store,
                run_id=req.run_id,
                after=int(req.after),
                filters={
                    "phase": req.phase,
                    "position": req.position,
                    "layer": req.layer,
                    "rank": req.rank,
                    "kind": req.kind,
                },
                limits=run_limits,
                service_limits=limits,
                registry=stream_registry,
                principal=principal,
            )
        except Exception:
            stream_registry.release(req.run_id)
            raise

    async def session_route(request: Request) -> Response:
        body = await _read_strict_json(request, 1024, allow_empty=True)
        if body != {}:
            raise ServiceError(400, "invalid_request", "session exchange body must be {}")
        cookie_header = request.headers.get("cookie")
        headers_dict = {"cookie": cookie_header} if cookie_header else {}
        bootstrap = _cookie_from_header(headers_dict, "q4sm_diag_bootstrap")
        existing_session = auth.get_session(
            _cookie_from_header(headers_dict, "q4sm_diag_session")
        )
        session = auth.consume_bootstrap(bootstrap, existing_session=existing_session)
        if session is None:
            raise ServiceError(401, "bootstrap_invalid", "one-use lab bootstrap cookie is missing, used or expired")
        payload = {
            "schema_version": SCHEMA_VERSION,
            "csrf_token": session.csrf,
            "expires_in_ms": 3600 * 1000,
        }
        response = _canonical_response(
            200,
            payload,
            extra_headers=[
                (
                    b"set-cookie",
                    f"q4sm_diag_session={session.token}; HttpOnly; SameSite=Strict; Path=/diag/v1; Max-Age=3600".encode(),
                ),
                (
                    b"set-cookie",
                    b"q4sm_diag_bootstrap=; HttpOnly; SameSite=Strict; Path=/diag/v1/session; Max-Age=0",
                ),
            ],
        )
        return response

    async def lab_route(request: Request) -> Response:
        lab_file = lab_dist / "lab.html"
        if not lab_file.is_file() or lab_file.is_symlink():
            raise ServiceError(503, "lab_unavailable", "lab build is not available at this service")
        content = lab_file.read_bytes()
        headers = {"content-type": "text/html; charset=utf-8"}
        response = Response(content=content, status_code=200, headers=headers, media_type=None)
        if request.method == "GET":
            bootstrap = auth.issue_bootstrap()
            response.raw_headers.append(
                (
                    b"set-cookie",
                    f"q4sm_diag_bootstrap={bootstrap}; HttpOnly; SameSite=Strict; Path=/diag/v1/session; Max-Age=60".encode(),
                )
            )
        return response

    async def root_route(request: Request) -> Response:
        return RedirectResponse(url="/lab", status_code=307)

    async def asset_route(request: Request) -> Response:
        filename = request.path_params["filename"]
        if not _ASSET_RE.fullmatch(filename) or filename.startswith(".") or filename.lower().endswith(".map"):
            raise ServiceError(404, "not_found", "asset not found")
        suffix = Path(filename).suffix.lower()
        if suffix not in MIME_TYPES:
            raise ServiceError(404, "not_found", "asset type not served")
        candidate = assets_dir / filename
        if not candidate.is_file() or candidate.is_symlink():
            raise ServiceError(404, "not_found", "asset not found")
        try:
            resolved = candidate.resolve(strict=True)
            if resolved.parent != assets_dir.resolve(strict=True):
                raise ServiceError(404, "not_found", "asset not found")
        except Exception as exc:
            raise ServiceError(404, "not_found", "asset not found") from exc
        data = resolved.read_bytes()
        return Response(content=data, status_code=200, headers={"content-type": MIME_TYPES[suffix]}, media_type=None)

    routes = [
        Route("/", root_route, methods=["GET"]),
        Route("/lab", lab_route, methods=["GET"]),
        Route("/lab/", lab_route, methods=["GET"]),
        Route("/assets/{filename}", asset_route, methods=["GET"]),
        Route("/diag/v1/session", session_route, methods=["POST"]),
        Route("/diag/v1/capabilities", capabilities_route, methods=["GET"]),
        Route("/diag/v1/runs", runs_route, methods=["GET", "POST"]),
        Route("/diag/v1/chat/arms", chat_arms_route, methods=["POST"]),
        Route("/diag/v1/chat/runs", chat_runs_route, methods=["POST"]),
        Route("/diag/v1/chat/runs/{run_id}", chat_run_read_route, methods=["GET"]),
        Route("/diag/v1/artifacts", artifacts_route, methods=["GET", "POST"]),
        Route("/diag/v1/artifacts/{artifact_id}", artifact_read_route, methods=["GET"]),
        Route("/diag/v1/runs/{run_id}", run_status_route, methods=["GET"]),
        Route("/diag/v1/runs/{run_id}/cancel", cancel_route, methods=["POST"]),
        Route("/diag/v1/runs/{run_id}/events", events_route, methods=["GET"]),
        Route("/diag/v1/runs/{run_id}/stream", stream_route, methods=["GET"]),
        Route("/diag/v1/runs/{run_id}/result", result_route, methods=["GET"]),
    ]

    @asynccontextmanager
    async def lifespan(app: Starlette):
        try:
            yield
        finally:
            if chat_service is not None:
                try:
                    chat_service.shutdown()
                except Exception:
                    pass
            if shutdown_callback is not None:
                shutdown_callback()

    app = Starlette(routes=routes, lifespan=lifespan)
    app.add_middleware(LabSecurityMiddleware, auth=auth)

    async def service_exception_handler(request: Request, exc: ServiceError) -> Response:
        return _canonical_response(exc.status, exc.error_response_dict())

    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> Response:
        code = "not_found" if exc.status_code == 404 else "method_not_allowed" if exc.status_code == 405 else "http_error"
        return _canonical_response(exc.status_code, _error_dict(code, str(exc.detail)))

    async def generic_exception_handler(request: Request, exc: Exception) -> Response:
        return _canonical_response(500, _error_dict("internal_error", "internal service error"))

    app.add_exception_handler(ServiceError, service_exception_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(Exception, generic_exception_handler)
    app.state.store = store
    app.state.manager = manager
    app.state.auth = auth
    app.state.lab_dist = lab_dist
    app.state.service_limits = limits
    app.state.stream_registry = stream_registry
    app.state.chat_service = chat_service
    return app
