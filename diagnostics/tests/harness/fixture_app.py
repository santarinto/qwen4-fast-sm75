"""Disposable test-only ASGI composition around the real diagnostics app.

The fixture serves the edited tools/chat_ui.html bytes and deterministic
synthetic chat/health/telemetry/manifest/models/split-SSE routes, and delegates
/lab, /assets, /diag/v1 routes unchanged to the real diagnostics.app.create_app
application (same scope, middleware, streaming and lifespan).  It never
imports or runs tools/serve.py main, EngineWorker, hardware probes or real
search, and never launches a real engine; only the fixed offline CPU fake IQ
test profile may be enabled through RunManager's test-only flag.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

INSPECTOR_SIGNAL_HEADER = "x-q4sm-inspector-fixture"
INSPECTOR_SIGNAL_VALUE = "enabled"
INSPECTOR_ASSETS_PREFIX = "/inspector-assets/"
ASSET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
ASSET_MANIFEST_SCHEMA = "q4sm.inspector-assets.v1"
FIXTURE_CHAT_TOKEN_DEFAULT = "fixture-chat-token"

SECURITY_HEADERS: list[tuple[bytes, bytes]] = [
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"cache-control", b"no-store"),
]

MIME_TYPES = {
    ".js": "text/javascript",
    ".css": "text/css",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
}


@dataclass(frozen=True)
class FixtureAsset:
    name: str
    path: Path
    sha256: str
    bytes: int
    content_type: str
    data: bytes


@dataclass
class FixtureHarnessConfig:
    shell_path: Path
    lab_dist: Path
    expected_host: str
    expected_origin: str
    inspector_assets_dir: Path | None = None
    inspector_signal: bool = True
    missing_inspector_assets: bool = False
    diagnostics_offline_file: Path | None = None
    chat_barrier_file: Path | None = None
    request_log_path: Path | None = None
    fixture_chat_token: str = FIXTURE_CHAT_TOKEN_DEFAULT
    chat_fixture: dict[str, Any] | None = None


def load_inspector_assets(
    directory: Path | None,
    *,
    missing_override: bool = False,
) -> tuple[dict[str, FixtureAsset], dict[str, Any]]:
    status: dict[str, Any] = {
        "directory": str(directory) if directory else None,
        "manifest_present": False,
        "manifest_valid": False,
        "missing_override": missing_override,
        "files": [],
        "error": None,
    }
    assets: dict[str, FixtureAsset] = {}
    if missing_override:
        status["error"] = "test-only missing assets override"
        return assets, status
    if directory is None:
        status["error"] = "no inspector assets directory configured"
        return assets, status
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        status["error"] = "manifest.json is missing"
        return assets, status
    status["manifest_present"] = True
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        status["error"] = f"manifest parse error: {type(exc).__name__}"
        return assets, status
    if not isinstance(manifest, dict) or manifest.get("schema") != ASSET_MANIFEST_SCHEMA:
        status["error"] = "manifest schema mismatch"
        return assets, status
    entries = manifest.get("files")
    if not isinstance(entries, list):
        status["error"] = "manifest files list missing"
        return assets, status
    base = directory.resolve(strict=True)
    for entry in entries:
        if not isinstance(entry, dict):
            status["error"] = "invalid manifest entry"
            assets.clear()
            return assets, status
        name = entry.get("name")
        if (
            not isinstance(name, str)
            or not ASSET_NAME_RE.fullmatch(name)
            or name == "manifest.json"
            or name.startswith(".")
            or name.lower().endswith(".map")
        ):
            status["error"] = f"invalid manifest file name: {name!r}"
            assets.clear()
            return assets, status
        suffix = Path(name).suffix.lower()
        if suffix not in MIME_TYPES:
            status["error"] = f"unsupported manifest asset type: {name}"
            assets.clear()
            return assets, status
        candidate = directory / name
        if not candidate.is_file() or candidate.is_symlink():
            status["error"] = f"manifest asset missing: {name}"
            assets.clear()
            return assets, status
        try:
            resolved = candidate.resolve(strict=True)
            if resolved.parent != base:
                raise ValueError("asset escaped directory")
        except Exception:
            status["error"] = f"manifest asset path invalid: {name}"
            assets.clear()
            return assets, status
        data = resolved.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if entry.get("sha256") != digest or entry.get("bytes") != len(data):
            status["error"] = f"manifest digest mismatch: {name}"
            assets.clear()
            return assets, status
        assets[name] = FixtureAsset(
            name=name,
            path=resolved,
            sha256=digest,
            bytes=len(data),
            content_type=MIME_TYPES[suffix],
            data=data,
        )
        status["files"].append({"name": name, "bytes": len(data), "sha256": digest})
    status["manifest_valid"] = True
    return assets, status


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")


class FixtureRequestLog:
    def __init__(self, path: Path | None):
        self.path = path
        self.lock = threading.Lock()
        self.seq = 0
        self.entries: list[dict[str, Any]] = []
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, entry: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            self.seq += 1
            item = {"seq": self.seq, **entry}
            self.entries.append(item)
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(item, sort_keys=True) + "\n")
                    handle.flush()
            return item


def _header_pairs(scope: dict[str, Any]) -> list[tuple[str, str]]:
    return [
        (key.decode("latin1").lower(), value.decode("latin1"))
        for key, value in (scope.get("headers") or [])
    ]


def _cookie_names(headers: dict[str, str]) -> list[str]:
    raw = headers.get("cookie")
    if not raw:
        return []
    names: list[str] = []
    for part in raw.split(";"):
        candidate = part.split("=", 1)[0].strip()
        if candidate and candidate not in names:
            names.append(candidate)
    return names


def _auth_metadata(headers: dict[str, str], expected_token: str) -> dict[str, Any]:
    raw = headers.get("authorization")
    if not raw:
        return {
            "authorization_present": False,
            "authorization_scheme": "absent",
            "authorization_matches_fixture_token": False,
        }
    scheme = raw.split(" ", 1)[0].strip().lower() or "other"
    if scheme not in ("bearer", "basic", "other"):
        scheme = "other"
    return {
        "authorization_present": True,
        "authorization_scheme": scheme,
        "authorization_matches_fixture_token": raw == f"Bearer {expected_token}",
    }


class FixtureHarnessApp:
    """Raw ASGI wrapper: fixture routes + unchanged diagnostics app delegation."""

    def __init__(self, config: FixtureHarnessConfig, diagnostics_app: Any):
        self.config = config
        self.inner = diagnostics_app
        self.assets, self.asset_status = load_inspector_assets(
            config.inspector_assets_dir,
            missing_override=config.missing_inspector_assets,
        )
        self.log = FixtureRequestLog(config.request_log_path)
        self.chat_requests_total = 0
        self.chat_requests_completed = 0
        self.chat_active = 0
        self.telemetry_reads = 0
        self.chat_barrier_entered = 0
        self._state_lock = threading.Lock()
        self._shutdown_event = asyncio.Event()

    # ------------------------------------------------------------------ ASGI
    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            # Preserve lifespan (including inner shutdown callback) and websocket handling unchanged.
            await self.inner(scope, receive, send)
            return

        method = str(scope.get("method", "GET")).upper()
        path = str(scope.get("path", ""))
        raw_path = scope.get("raw_path")
        raw_path_text = (
            raw_path.decode("latin1")
            if isinstance(raw_path, (bytes, bytearray))
            else path
        )
        query = scope.get("query_string", b"")
        header_pairs = _header_pairs(scope)
        headers: dict[str, str] = {}
        host_values: list[str] = []
        origin_values: list[str] = []
        for key, value in header_pairs:
            if key == "host":
                host_values.append(value)
            if key == "origin":
                origin_values.append(value)
            headers[key] = value
        host = headers.get("host")
        origin = headers.get("origin")
        metadata: dict[str, Any] = {
            "method": method,
            "path": path,
            "query_present": bool(query),
            "host_present": host is not None,
            "host_ok": len(host_values) == 1 and host == self.config.expected_host,
            "origin": origin,
            "origin_ok": not origin_values or (len(origin_values) == 1 and origin == self.config.expected_origin),
            "duplicate_host": len(host_values) > 1,
            "duplicate_origin": len(origin_values) > 1,
            "cookie_names": _cookie_names(headers),
            "csrf_present": "x-q4sm-csrf" in headers,
            **_auth_metadata(headers, self.config.fixture_chat_token),
        }

        # Delegate diagnostic/lab/assets routes unchanged except test-only offline gate.
        is_diag_route = (
            path in ("/lab", "/lab/")
            or path.startswith("/diag/")
            or path.startswith("/assets/")
        )
        if is_diag_route:
            if (
                self.config.diagnostics_offline_file is not None
                and self.config.diagnostics_offline_file.exists()
                and (path in ("/lab", "/lab/") or path.startswith("/diag/"))
            ):
                await self._send_fixture_error(
                    send,
                    method,
                    path,
                    metadata,
                    503,
                    "service_unavailable",
                    "fixture diagnostics service offline",
                    route="diag_offline",
                    denied_reason="test-only diagnostics offline file present",
                )
                return
            metadata["route"] = "diag_delegate"
            entry = {"route": "diag_delegate", **metadata}
            recorded = {"done": False, "status": None}
            inner_send = send

            async def logging_send(message: dict[str, Any]) -> None:
                if message.get("type") == "http.response.start":
                    recorded["status"] = int(message.get("status", 0))
                    if not recorded["done"]:
                        recorded["done"] = True
                        self.log.record({**entry, "status": recorded["status"]})
                await inner_send(message)

            try:
                await self.inner(scope, receive, logging_send)
            except BaseException:
                if not recorded["done"]:
                    recorded["done"] = True
                    self.log.record({**entry, "status": 500, "denied_reason": "inner_exception"})
                raise
            else:
                if not recorded["done"]:
                    self.log.record({**entry, "status": 0, "denied_reason": "no_response"})
            return

        # Fixture routes enforce exact Host and Origin as well.
        if len(host_values) != 1 or host != self.config.expected_host:
            await self._send_fixture_error(
                send,
                method,
                path,
                metadata,
                400,
                "invalid_host",
                "Host must exactly match the fixture loopback origin",
                route="fixture_rejected",
                denied_reason="invalid_host",
            )
            return
        if origin_values and (len(origin_values) != 1 or origin != self.config.expected_origin):
            await self._send_fixture_error(
                send,
                method,
                path,
                metadata,
                403,
                "forbidden_origin",
                "foreign or null Origin is not allowed",
                route="fixture_rejected",
                denied_reason="forbidden_origin",
            )
            return

        # Inspector assets: manifest allowlist only.
        if raw_path_text.startswith(INSPECTOR_ASSETS_PREFIX) or path.startswith(INSPECTOR_ASSETS_PREFIX):
            await self._handle_inspector_asset(send, method, path, raw_path_text, metadata)
            return

        if path in ("/", "/index.html"):
            if method != "GET":
                await self._deny(send, method, path, metadata, 405, "method_not_allowed", "fixture shell is GET only")
                return
            raw = self.config.shell_path.read_bytes()
            self._record_simple(method, path, metadata, 200, "shell")
            await self._respond(
                send,
                200,
                raw,
                "text/html; charset=utf-8",
                extra_headers=[(b"cache-control", b"no-store")],
            )
            return

        if path == "/manifest.webmanifest":
            if method != "GET":
                await self._deny(send, method, path, metadata, 405, "method_not_allowed", "manifest is GET only")
                return
            payload = {
                "name": "qwen4_fast Local Chat",
                "short_name": "qwen4_fast",
                "start_url": "/",
                "display": "standalone",
                "background_color": "#0a0a0b",
                "theme_color": "#0a0a0b",
            }
            self._record_simple(method, path, metadata, 200, "manifest")
            await self._respond(send, 200, _canonical_json_bytes(payload), "application/json; charset=utf-8")
            return

        if path in ("/health", "/v1/health"):
            if method != "GET":
                await self._deny(send, method, path, metadata, 405, "method_not_allowed", "health is GET only")
                return
            payload = self._health_payload()
            extra = (
                [(INSPECTOR_SIGNAL_HEADER.encode(), INSPECTOR_SIGNAL_VALUE.encode())]
                if self.config.inspector_signal
                else []
            )
            self._record_simple(method, path, metadata, 200, "health")
            await self._respond(
                send,
                200,
                _canonical_json_bytes(payload),
                "application/json; charset=utf-8",
                extra_headers=extra,
            )
            return

        if path == "/v1/telemetry":
            if method != "GET":
                await self._deny(send, method, path, metadata, 405, "method_not_allowed", "telemetry is GET only")
                return
            with self._state_lock:
                self.telemetry_reads += 1
            payload = self._telemetry_payload()
            self._record_simple(method, path, metadata, 200, "telemetry")
            await self._respond(send, 200, _canonical_json_bytes(payload), "application/json; charset=utf-8")
            return

        if path in ("/v1/models", "/models"):
            if method != "GET":
                await self._deny(send, method, path, metadata, 405, "method_not_allowed", "models is GET only")
                return
            payload = self._models_payload()
            self._record_simple(method, path, metadata, 200, "models")
            await self._respond(send, 200, _canonical_json_bytes(payload), "application/json; charset=utf-8")
            return

        if path == "/v1/chat/completions":
            if method != "POST":
                await self._deny(send, method, path, metadata, 405, "method_not_allowed", "chat completions is POST only")
                return
            await self._handle_chat(scope, receive, send, path, metadata)
            return

        if path in ("/v1/search", "/search"):
            await self._deny(
                send,
                method,
                path,
                metadata,
                403,
                "fixture_search_denied",
                "fixture harness denies search; no network or real search is allowed",
            )
            return

        await self._deny(
            send,
            method,
            path,
            metadata,
            404,
            "not_found",
            "fixture harness route is not allowed",
            denied_reason="unexpected_route",
        )

    # -------------------------------------------------------------- helpers
    def _health_payload(self) -> dict[str, Any]:
        payload = {
            "status": "ok",
            "service": "qwen4_fast",
            "model": "qwen4-35b-a3b",
            "max_seq": 65536,
            "track": "fixture",
            "backend": "synthetic-fixture-cpu · no model",
            "mode": "hybrid",
            "sampling_enabled": False,
            "features": ["search"],
            "pid": 4242,
        }
        if self.config.chat_fixture is not None:
            payload["chat_fixture"] = self.config.chat_fixture
        return payload

    def _telemetry_payload(self) -> dict[str, Any]:
        with self._state_lock:
            total = self.chat_requests_total
            active = self.chat_active
            completed = self.chat_requests_completed
        return {
            "status": "ok",
            "service": "qwen4_fast",
            "model": "qwen4-35b-a3b",
            "backend": "synthetic-fixture-cpu · no model",
            "track": "fixture",
            "max_seq": 65536,
            "mode": "hybrid",
            "sampling_enabled": False,
            "default_temp": 0.0,
            "default_top_p": 0.95,
            "default_top_k": 20,
            "default_reasoning_effort": "high",
            "pid": 4242,
            "uptime_sec": 0.0,
            "requests_total": total,
            "active_requests": active,
            "last_prompt_tokens": 5 if completed else 0,
            "last_completion_tokens": 2 if completed else 0,
            "last_prefill_tps": 100.0 if completed else 0.0,
            "last_decode_tps": 12.5 if completed else 0.0,
            "last_avg_accept": 1.0 if completed else 0.0,
            "last_finish_reason": "stop" if completed else "",
            "vram_used_mb": None,
            "vram_total_mb": None,
            "gpu_vram_used_mb": None,
            "gpu_vram_total_mb": None,
            "gpu_name": "",
            "gpu_util_pct": None,
            "gpu_temp_c": None,
            "memory_type": "",
        }

    def _models_payload(self) -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": "qwen4-35b-a3b",
                    "object": "model",
                    "created": 1700000000,
                    "owned_by": "qwen4_fast",
                    "context_length": 65536,
                    "max_model_len": 65536,
                },
                {
                    "id": "Qwen4-35B-A3B",
                    "object": "model",
                    "created": 1700000000,
                    "owned_by": "qwen4_fast",
                    "context_length": 65536,
                    "max_model_len": 65536,
                },
            ],
        }

    def _record_simple(
        self,
        method: str,
        path: str,
        metadata: dict[str, Any],
        status: int,
        route: str,
        denied_reason: str | None = None,
    ) -> None:
        entry = {**metadata, "method": method, "path": path, "status": status, "route": route}
        if denied_reason:
            entry["denied_reason"] = denied_reason
        self.log.record(entry)

    async def _deny(
        self,
        send: Any,
        method: str,
        path: str,
        metadata: dict[str, Any],
        status: int,
        code: str,
        message: str,
        *,
        denied_reason: str | None = None,
    ) -> None:
        await self._send_fixture_error(
            send,
            method,
            path,
            metadata,
            status,
            code,
            message,
            route="fixture_rejected",
            denied_reason=denied_reason or code,
        )

    async def _send_fixture_error(
        self,
        send: Any,
        method: str,
        path: str,
        metadata: dict[str, Any],
        status: int,
        code: str,
        message: str,
        *,
        route: str,
        denied_reason: str | None = None,
    ) -> None:
        payload = {"error": {"code": code, "message": message, "request_id": None, "details": {}}}
        self._record_simple(method, path, metadata, status, route, denied_reason)
        await self._respond(
            send,
            status,
            _canonical_json_bytes(payload),
            "application/json; charset=utf-8",
        )

    async def _respond(
        self,
        send: Any,
        status: int,
        body: bytes,
        content_type: str,
        *,
        extra_headers: list[tuple[bytes, bytes]] | None = None,
        headers_extra: list[tuple[bytes, bytes]] | None = None,
    ) -> None:
        headers = list(SECURITY_HEADERS)
        headers.extend(
            [
                (b"content-type", content_type.encode("ascii")),
                (b"content-length", str(len(body)).encode("ascii")),
            ]
        )
        if extra_headers:
            for name, value in extra_headers:
                # Replace an existing header of the same name (e.g. cache-control).
                lower = name.lower()
                headers = [(k, v) for k, v in headers if k.lower() != lower]
                headers.append((lower, value))
        if headers_extra:
            headers.extend(headers_extra)
        try:
            await send({"type": "http.response.start", "status": status, "headers": headers})
            await send({"type": "http.response.body", "body": body, "more_body": False})
        except Exception:
            # Client disconnect during a fixture response is not a server error.
            pass

    async def _handle_inspector_asset(
        self,
        send: Any,
        method: str,
        path: str,
        raw_path_text: str,
        metadata: dict[str, Any],
    ) -> None:
        if method != "GET":
            await self._deny(send, method, path, metadata, 405, "method_not_allowed", "inspector assets are GET only")
            return
        # Only exact /inspector-assets/<manifest-name> is valid; reject encoded/traversal/arbitrary paths.
        raw_query_split = raw_path_text.split("?", 1)[0]
        if raw_query_split.startswith(INSPECTOR_ASSETS_PREFIX):
            candidate = raw_query_split[len(INSPECTOR_ASSETS_PREFIX) :]
        else:
            candidate = ""
        if (
            not raw_query_split.startswith(INSPECTOR_ASSETS_PREFIX)
            or not ASSET_NAME_RE.fullmatch(candidate)
            or "%" in candidate
            or "\\" in candidate
            or ".." in candidate
            or "/" in candidate
        ):
            await self._deny(
                send,
                method,
                path,
                metadata,
                404,
                "not_found",
                "inspector asset not found",
                denied_reason="invalid_asset_path",
            )
            return
        asset = self.assets.get(candidate)
        if asset is None:
            await self._deny(
                send,
                method,
                path,
                metadata,
                404,
                "not_found",
                "inspector asset is not listed in the fixture manifest",
                denied_reason="unknown_asset",
            )
            return
        # Serve the startup-verified cached bytes; never reread a mutable path after manifest verification.
        self._record_simple(method, path, metadata, 200, "inspector_asset")
        await self._respond(
            send,
            200,
            asset.data,
            asset.content_type,
            extra_headers=[(b"cache-control", b"no-store")],
        )

    async def _read_body(self, receive: Any) -> bytes | None:
        chunks: list[bytes] = []
        total = 0
        while True:
            message = await receive()
            if message.get("type") == "http.disconnect":
                return None
            if message.get("type") != "http.request":
                continue
            body = message.get("body", b"")
            chunks.append(body)
            total += len(body)
            if total > 2 * 1024 * 1024:
                raise ValueError("fixture request body too large")
            if not message.get("more_body", False):
                return b"".join(chunks)

    async def _wait_chat_release_or_disconnect(
        self,
        receive: Any,
        barrier_file: Path | None,
    ) -> bool:
        """Return True when the client disconnected while the fixture held the stream."""
        if barrier_file is None:
            return False
        with self._state_lock:
            self.chat_barrier_entered += 1
        disconnected = asyncio.Event()

        async def watch() -> None:
            try:
                while True:
                    message = await receive()
                    if message.get("type") == "http.disconnect":
                        disconnected.set()
                        return
            except Exception:
                disconnected.set()

        task = asyncio.create_task(watch())
        try:
            while not disconnected.is_set():
                if barrier_file.exists():
                    return False
                await asyncio.sleep(0.02)
            return True
        finally:
            if not task.done():
                task.cancel()
            with contextlib.suppress(BaseException):
                await task

    async def _handle_chat(
        self,
        scope: dict[str, Any],
        receive: Any,
        send: Any,
        path: str,
        metadata: dict[str, Any],
    ) -> None:
        try:
            raw_body = await self._read_body(receive)
        except ValueError:
            await self._deny(send, "POST", path, metadata, 413, "payload_too_large", "fixture chat body too large")
            return
        if raw_body is None:
            self._record_simple("POST", path, metadata, 499, "chat", "client_disconnected_before_body")
            return
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except Exception:
            await self._deny(send, "POST", path, metadata, 400, "invalid_json", "chat body is not valid JSON")
            return
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
            await self._deny(send, "POST", path, metadata, 400, "invalid_request", "chat body requires a messages list")
            return
        stream = bool(body.get("stream", False))
        with self._state_lock:
            self.chat_requests_total += 1
            self.chat_active += 1
        started = time.monotonic()
        disconnected = False
        completed = False
        try:
            if not stream:
                payload = {
                    "id": "chatcmpl-fixture-0001",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "qwen4-35b-a3b",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Fixture reply."},
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                    "timings": {
                        "prompt_tokens": 5,
                        "completion_tokens": 2,
                        "prefill_tokens_per_second": 100.0,
                        "decode_tokens_per_second": 12.5,
                        "spec_avg_accept": 1.0,
                    },
                }
                await self._respond(
                    send,
                    200,
                    _canonical_json_bytes(payload),
                    "application/json; charset=utf-8",
                )
                completed = True
                return

            headers = [
                (b"content-type", b"text/event-stream; charset=utf-8"),
                (b"cache-control", b"no-store"),
                (b"x-accel-buffering", b"no"),
                (b"connection", b"keep-alive"),
                *SECURITY_HEADERS[:3],
            ]
            try:
                await send({"type": "http.response.start", "status": 200, "headers": headers})
            except Exception:
                disconnected = True
                return

            async def send_chunk(data: bytes, *, split: bool = False) -> bool:
                nonlocal disconnected
                try:
                    if split and len(data) > 8:
                        mid = len(data) // 2
                        await send({"type": "http.response.body", "body": data[:mid], "more_body": True})
                        await asyncio.sleep(0.01)
                        await send({"type": "http.response.body", "body": data[mid:], "more_body": True})
                    else:
                        await send({"type": "http.response.body", "body": data, "more_body": True})
                    return True
                except Exception:
                    disconnected = True
                    return False

            def frame(obj: Any) -> bytes:
                return b"data: " + _canonical_json_bytes(obj) + b"\n\n"

            base = {
                "id": "chatcmpl-fixture-0001",
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": "qwen4-35b-a3b",
            }
            reasoning = {
                **base,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "reasoning_content": "Fixture reasoning: synthetic plan."},
                        "finish_reason": None,
                    }
                ],
            }
            content_one = {
                **base,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "Fixture "},
                        "finish_reason": None,
                    }
                ],
            }
            content_two = {
                **base,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "reply."},
                        "finish_reason": None,
                    }
                ],
            }
            finish = {
                **base,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            usage = {
                **base,
                "choices": [],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            }
            timings = {
                **base,
                "choices": [],
                "timings": {
                    "prompt_tokens": 5,
                    "completion_tokens": 2,
                    "prefill_tokens_per_second": 100.0,
                    "decode_tokens_per_second": 12.5,
                    "spec_avg_accept": 1.0,
                },
            }
            if not await send_chunk(frame(reasoning), split=True):
                return
            if not await send_chunk(frame(content_one)):
                return
            if await self._wait_chat_release_or_disconnect(receive, self.config.chat_barrier_file):
                disconnected = True
                return
            if not await send_chunk(frame(content_two)):
                return
            if not await send_chunk(frame(finish)):
                return
            if not await send_chunk(frame(usage)):
                return
            if not await send_chunk(frame(timings)):
                return
            if not await send_chunk(b"data: [DONE]\n\n"):
                return
            try:
                await send({"type": "http.response.body", "body": b"", "more_body": False})
                completed = True
            except Exception:
                disconnected = True
        finally:
            with self._state_lock:
                self.chat_active = max(0, self.chat_active - 1)
                if completed:
                    self.chat_requests_completed += 1
            self.log.record(
                {
                    **metadata,
                    "method": "POST",
                    "path": path,
                    "status": 200,
                    "route": "chat",
                    "stream": stream,
                    "chat_completed": completed,
                    "chat_disconnected": disconnected,
                    "duration_ms": round((time.monotonic() - started) * 1000.0, 1),
                }
            )
