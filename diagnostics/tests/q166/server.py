"""Q4SM-166 offline fixture server: real serve.py handler + diagnostics app.

The public ASGI origin serves the actual Local Chat shell, diagnostics app and
Inspector assets.  Profiled chat POSTs carrying X-Q4SM-Chat-Arm are proxied to
an internal loopback ThreadingHTTPServer running tools/serve.py
make_handler(ChatFixtureContext, binding_seam=ChatBindingService).  Unprofiled
requests retain the existing scripted Foundation fixture response.  No serve.main,
real engine, model, GPU or external network is used.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import json
import os
import secrets
import sys
import threading
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from http.server import ThreadingHTTPServer

from diagnostics import SCHEMA_VERSION, SERVICE_VERSION, SLICE_ID, chat as chat_mod, models as m
from diagnostics.adapters.iq_stdio.profile import FAKE_TEST_MODES, offline_fake_iq_profile
from diagnostics.app import create_app
from diagnostics.auth import DIAGNOSTIC_SCOPES, AuthState
from diagnostics.jsonutil import canonical_json_bytes
from diagnostics.registry import schema_digest
from diagnostics.server import _bind_loopback_socket, _prepare_runtime_dir, _write_private_file
from diagnostics.simulator import RunManager
from diagnostics.store import JournalStore
from diagnostics.tests.harness.fixture_app import (
    FIXTURE_CHAT_TOKEN_DEFAULT,
    FixtureHarnessApp,
    FixtureHarnessConfig,
    SECURITY_HEADERS,
    _auth_metadata,
    _cookie_names,
    _header_pairs,
)
from tools import serve

REPO_ROOT = Path(__file__).resolve().parents[3]
SECONDARY_CHAT_TOKEN_DEFAULT = "fixture-other-chat-token"
CHAT_FAULTS = ("truncate", "foreign_chunk_id", "drop_done_after_compute")


def _split_sse_blocks(raw: bytes) -> list[bytes]:
    return [block + b"\n\n" for block in raw.split(b"\n\n") if block.strip()]


class _ChatBindingFixtureApp:
    def __init__(
        self,
        config: FixtureHarnessConfig,
        inner_fixture: FixtureHarnessApp,
        *,
        upstream_host: str,
        upstream_port: int,
        chat_service: Any | None = None,
        test_chat_fault: str | None = None,
    ):
        self.config = config
        self.inner_fixture = inner_fixture
        self.upstream_host = upstream_host
        self.upstream_port = int(upstream_port)
        self.chat_service = chat_service
        self.test_chat_fault = test_chat_fault

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.inner_fixture(scope, receive, send)
            return
        method = str(scope.get("method", "GET")).upper()
        path = str(scope.get("path", ""))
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
        if method == "POST" and path == "/v1/chat/completions" and "x-q4sm-chat-arm" in headers:
            await self._proxy_bound_chat(scope, receive, send, path, headers, host_values, origin_values)
            return
        await self.inner_fixture(scope, receive, send)

    def _metadata(
        self,
        method: str,
        path: str,
        headers: dict[str, str],
        host_values: list[str],
        origin_values: list[str],
    ) -> dict[str, Any]:
        host = headers.get("host")
        origin = headers.get("origin")
        return {
            "method": method,
            "path": path,
            "host_present": host is not None,
            "host_ok": len(host_values) == 1 and host == self.config.expected_host,
            "origin": origin,
            "origin_ok": not origin_values or (len(origin_values) == 1 and origin == self.config.expected_origin),
            "duplicate_host": len(host_values) > 1,
            "duplicate_origin": len(origin_values) > 1,
            "cookie_names": _cookie_names(headers),
            "csrf_present": "x-q4sm-csrf" in headers,
            "arm_header_present": "x-q4sm-chat-arm" in headers,
            **_auth_metadata(headers, self.config.fixture_chat_token),
        }

    async def _error(
        self,
        send: Any,
        status: int,
        code: str,
        message: str,
        metadata: dict[str, Any],
        *,
        route: str = "chat_bound",
    ) -> None:
        payload = {"error": {"code": code, "message": message, "request_id": None, "details": {}}}
        self.inner_fixture.log.record({**metadata, "route": route, "status": status, "denied_reason": code})
        await self._respond(send, status, canonical_json_bytes(payload), "application/json; charset=utf-8")

    async def _respond(
        self,
        send: Any,
        status: int,
        body: bytes,
        content_type: str,
        *,
        headers: list[tuple[bytes, bytes]] | None = None,
    ) -> None:
        response_headers = list(SECURITY_HEADERS)
        response_headers.extend(
            [
                (b"content-type", content_type.encode("ascii")),
                (b"content-length", str(len(body)).encode("ascii")),
            ]
        )
        if headers:
            response_headers.extend(headers)
        try:
            await send({"type": "http.response.start", "status": status, "headers": response_headers})
            await send({"type": "http.response.body", "body": body, "more_body": False})
        except Exception:
            pass

    async def _send_stream_body(self, send: Any, body: bytes) -> bool:
        try:
            await send({"type": "http.response.body", "body": body, "more_body": True})
            return True
        except Exception:
            return False

    async def _finish_stream(self, send: Any) -> bool:
        try:
            await send({"type": "http.response.body", "body": b"", "more_body": False})
            return True
        except Exception:
            return False

    async def _proxy_bound_chat(
        self,
        scope: dict[str, Any],
        receive: Any,
        send: Any,
        path: str,
        headers: dict[str, str],
        host_values: list[str],
        origin_values: list[str],
    ) -> None:
        metadata = self._metadata("POST", path, headers, host_values, origin_values)
        if len(host_values) != 1 or headers.get("host") != self.config.expected_host:
            await self._error(send, 400, "invalid_host", "Host must exactly match the fixture loopback origin", metadata)
            return
        if origin_values and (len(origin_values) != 1 or headers.get("origin") != self.config.expected_origin):
            await self._error(send, 403, "forbidden_origin", "foreign or null Origin is not allowed", metadata)
            return
        chunks: list[bytes] = []
        total = 0
        disconnected = False
        while True:
            message = await receive()
            if message.get("type") == "http.disconnect":
                disconnected = True
                break
            if message.get("type") != "http.request":
                continue
            body = message.get("body", b"")
            chunks.append(body)
            total += len(body)
            if total > 2 * 1024 * 1024:
                await self._error(send, 413, "payload_too_large", "chat body exceeds fixture limit", metadata)
                return
            if not message.get("more_body", False):
                break
        if disconnected:
            self.inner_fixture.log.record(
                {**metadata, "route": "chat_bound", "status": 499, "denied_reason": "client_disconnected_before_body"}
            )
            return
        raw_body = b"".join(chunks)
        upstream_headers: dict[str, str] = {
            "Host": self.config.expected_host,
            "Content-Type": headers.get("content-type", "application/json"),
            "Content-Length": str(len(raw_body)),
            "X-Q4SM-Chat-Arm": headers["x-q4sm-chat-arm"],
            "Connection": "close",
        }
        for name in ("authorization", "x-api-key", "origin"):
            if name in headers:
                upstream_headers[name.replace("_", "-")] = headers[name]
        url = f"http://{self.upstream_host}:{self.upstream_port}/v1/chat/completions"
        async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=None) as client:
            try:
                request = client.build_request("POST", url, headers=upstream_headers, content=raw_body)
                response = await client.send(request, stream=True)
            except Exception as exc:
                await self._error(
                    send,
                    502,
                    "chat_upstream_unavailable",
                    f"fixture chat handler unavailable: {type(exc).__name__}",
                    metadata,
                )
                return
            try:
                upstream_status = response.status_code
                content_type = response.headers.get("content-type", "application/octet-stream")
                if upstream_status != 200 or "text/event-stream" not in content_type.lower():
                    raw = await response.aread()
                    extra = []
                    for name in ("x-q4sm-run-id", "x-q4sm-chat-id"):
                        if name in response.headers:
                            extra.append((name.encode(), response.headers[name].encode("latin1")))
                    self.inner_fixture.log.record({**metadata, "route": "chat_bound", "status": upstream_status})
                    await self._respond(send, upstream_status, raw, content_type, headers=extra)
                    return
                run_id = response.headers.get("x-q4sm-run-id", "")
                chat_id = response.headers.get("x-q4sm-chat-id", "")
                response_headers: list[tuple[bytes, bytes]] = list(SECURITY_HEADERS)
                for name in (
                    "content-type",
                    "cache-control",
                    "connection",
                    "x-accel-buffering",
                    "x-q4sm-run-id",
                    "x-q4sm-chat-id",
                ):
                    if name in response.headers:
                        response_headers.append((name.encode("ascii"), response.headers[name].encode("latin1")))
                try:
                    await send({"type": "http.response.start", "status": 200, "headers": response_headers})
                except Exception:
                    await response.aclose()
                    self.inner_fixture.log.record(
                        {**metadata, "route": "chat_bound", "status": 200, "chat_disconnected": True}
                    )
                    return
                disconnected_event = asyncio.Event()

                async def watch_disconnect() -> None:
                    try:
                        while True:
                            msg = await receive()
                            if msg.get("type") == "http.disconnect":
                                disconnected_event.set()
                                return
                    except Exception:
                        disconnected_event.set()

                watcher = asyncio.create_task(watch_disconnect())
                completed = False
                stream_stopped = False
                fault_applied: str | None = None
                try:
                    if self.test_chat_fault is not None:
                        fault_applied, completed, stream_stopped = await self._stream_fault(
                            response,
                            send,
                            disconnected_event,
                            chat_id,
                        )
                    else:
                        iterator = response.aiter_raw().__aiter__()
                        while True:
                            if disconnected_event.is_set():
                                stream_stopped = True
                                await response.aclose()
                                break
                            next_task = asyncio.create_task(iterator.__anext__())
                            disc_task = asyncio.create_task(disconnected_event.wait())
                            done, _pending = await asyncio.wait(
                                {next_task, disc_task}, return_when=asyncio.FIRST_COMPLETED
                            )
                            if disc_task in done and disc_task.result():
                                next_task.cancel()
                                with contextlib.suppress(BaseException):
                                    await next_task
                                stream_stopped = True
                                await response.aclose()
                                break
                            disc_task.cancel()
                            with contextlib.suppress(BaseException):
                                await disc_task
                            try:
                                chunk = next_task.result()
                            except StopAsyncIteration:
                                completed = True
                                break
                            if not await self._send_stream_body(send, chunk):
                                stream_stopped = True
                                await response.aclose()
                                break
                        if completed and not stream_stopped:
                            if not await self._finish_stream(send):
                                stream_stopped = True
                finally:
                    watcher.cancel()
                    with contextlib.suppress(BaseException):
                        await watcher
                if fault_applied and self.chat_service is not None and run_id:
                    try:
                        self.chat_service.mark_delivery_incomplete_at_edge(
                            run_id,
                            f"edge_delivery_fault:{fault_applied}",
                        )
                    except Exception:
                        pass
                self.inner_fixture.log.record(
                    {
                        **metadata,
                        "route": "chat_bound",
                        "status": 200,
                        "stream": True,
                        "chat_completed": completed and not stream_stopped,
                        "chat_disconnected": stream_stopped,
                        "chat_fault": fault_applied,
                    }
                )
            finally:
                with contextlib.suppress(Exception):
                    await response.aclose()

    async def _stream_fault(
        self,
        response: httpx.Response,
        send: Any,
        disconnected_event: asyncio.Event,
        chat_id: str,
    ) -> tuple[str | None, bool, bool]:
        """Deterministic downstream fault modes for delivery vs compute evidence."""
        fault = self.test_chat_fault
        if fault == "truncate":
            # Forward a small prefix, then close both client and upstream while the
            # worker is still held/active. The internal server must cancel compute.
            try:
                raw = await response.aread()
            except Exception:
                return None, False, True
            blocks = _split_sse_blocks(raw)
            for block in blocks[:2]:
                if not await self._send_stream_body(send, block):
                    return None, False, True
            await self._finish_stream(send)
            await response.aclose()
            return "truncate", False, True
        raw = await response.aread()
        blocks = _split_sse_blocks(raw)
        if fault == "foreign_chunk_id":
            mutated = False
            forwarded: list[bytes] = []
            for block in blocks:
                if block.startswith(b"data: ") and block.rstrip().endswith(b"[DONE]") is False:
                    data = block[len(b"data: ") :].rstrip(b"\n")
                    try:
                        obj = json.loads(data.decode("utf-8"))
                    except Exception:
                        obj = None
                    if (
                        isinstance(obj, dict)
                        and not mutated
                        and chat_id
                        and obj.get("id") == chat_id
                        and obj.get("choices")
                        and any((c.get("delta") or {}).get("content") for c in obj["choices"])
                    ):
                        obj["id"] = "chatcmpl-foreign-substituted"
                        block = b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n"
                        mutated = True
                forwarded.append(block)
            if not mutated:
                forwarded = blocks
            for block in forwarded:
                if not await self._send_stream_body(send, block):
                    return "foreign_chunk_id", False, True
            completed = await self._finish_stream(send)
            return "foreign_chunk_id", completed, not completed
        if fault == "drop_done_after_compute":
            # Let upstream finish all compute and delivery writes, but forward only
            # up to the last content chunk without finish_reason or [DONE]. Compute
            # remains succeeded; assistant delivery must never certify complete.
            forwarded = 0
            for index, block in enumerate(blocks):
                is_tail = False
                if block.strip().endswith(b"[DONE]"):
                    is_tail = True
                elif block.startswith(b"data: "):
                    try:
                        obj = json.loads(block[len(b"data: ") :].strip().decode("utf-8"))
                        if isinstance(obj, dict) and obj.get("choices"):
                            if obj["choices"][0].get("finish_reason") is not None:
                                is_tail = True
                    except Exception:
                        is_tail = False
                if is_tail:
                    continue
                if index >= len(blocks) - 1:
                    continue
                if not await self._send_stream_body(send, block):
                    return "drop_done_after_compute", False, True
                forwarded += 1
            completed = await self._finish_stream(send)
            await response.aclose()
            return "drop_done_after_compute", completed, not completed
        # Unknown fault name: fail closed without forwarding stream.
        await response.aclose()
        return "unsupported", False, True


def run_chat_binding_server(
    runtime_dir: Path,
    *,
    port: int = 0,
    lab_dist: Path | None = None,
    inspector_assets_dir: Path | None = None,
    shell_path: Path | None = None,
    request_log_path: Path | None = None,
    inspector_signal: bool = True,
    missing_inspector_assets: bool = False,
    diagnostics_offline_file: Path | None = None,
    test_iq_fake_mode: str = "normal",
    test_chat_arm_ttl_ms: int = m.CHAT_ARM_TTL_MS,
    test_chat_deadline_ms: int = m.CHAT_DEADLINE_MS,
    test_chat_queue_capacity: int = m.CHAT_QUEUE_CAPACITY,
    test_chat_profile_generation: str = m.CHAT_PROFILE_GENERATION,
    test_chat_delivery_stall_ms: int = 0,
    test_chat_sink_fail_after: int | None = None,
    test_chat_fault: str | None = None,
    fixture_chat_token: str = FIXTURE_CHAT_TOKEN_DEFAULT,
    secondary_chat_token: str = SECONDARY_CHAT_TOKEN_DEFAULT,
    secondary_principal: str = "other-operator",
) -> int:
    if test_iq_fake_mode not in FAKE_TEST_MODES:
        raise RuntimeError(f"unsupported test IQ fake mode: {test_iq_fake_mode}")
    if test_chat_fault is not None and test_chat_fault not in CHAT_FAULTS:
        raise RuntimeError(f"unsupported test chat fault: {test_chat_fault}")
    runtime_dir = Path(runtime_dir)
    lock_fd = _prepare_runtime_dir(runtime_dir)
    store: JournalStore | None = None
    manager: RunManager | None = None
    chat_service: chat_mod.ChatBindingService | None = None
    internal_httpd: ThreadingHTTPServer | None = None
    internal_thread: threading.Thread | None = None
    sock = None
    endpoint_path = runtime_dir / "endpoint.json"
    capability_path = runtime_dir / "operator-capability"
    chat_token_path = runtime_dir / "chat-token"
    secondary_capability_path = runtime_dir / "secondary-capability"
    secondary_chat_token_path = runtime_dir / "secondary-chat-token"
    capture_only_capability_path = runtime_dir / "capture-only-capability"
    extra_files = [chat_token_path, secondary_capability_path, secondary_chat_token_path, capture_only_capability_path]
    cleaned = {"done": False}

    def cleanup() -> None:
        if cleaned["done"]:
            return
        cleaned["done"] = True
        if chat_service is not None:
            try:
                chat_service.shutdown()
            except Exception:
                pass
        if internal_httpd is not None:
            try:
                internal_httpd.shutdown()
            except Exception:
                pass
            try:
                internal_httpd.server_close()
            except Exception:
                pass
        if internal_thread is not None:
            internal_thread.join(timeout=2.0)
        if manager is not None:
            manager.shutdown()
        if store is not None:
            store.close()
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        for path in [endpoint_path, capability_path, *extra_files]:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(lock_fd)
        except OSError:
            pass

    try:
        store = JournalStore(runtime_dir)
        interrupted = store.recover_interrupted()
        iq_profile = offline_fake_iq_profile(mode=test_iq_fake_mode)
        manager = RunManager(store, iq_profile=iq_profile)
        sock, actual_port = _bind_loopback_socket(port)
        expected_host = f"127.0.0.1:{actual_port}"
        expected_origin = f"http://{expected_host}"
        capability = secrets.token_urlsafe(32)
        auth = AuthState(capability, expected_host, expected_origin)
        secondary_capability = secrets.token_urlsafe(32)
        capture_only_capability = secrets.token_urlsafe(32)
        auth.add_capability(secondary_capability, secondary_principal, DIAGNOSTIC_SCOPES)
        auth.add_capability(capture_only_capability, "capture-only", frozenset({"diag.read", "diag.capture"}))
        auth.add_chat_token(fixture_chat_token, "operator", frozenset({"chat.invoke"}))
        auth.add_chat_token(secondary_chat_token, secondary_principal, frozenset({"chat.invoke"}))
        chat_service = chat_mod.ChatBindingService(
            store,
            manager,
            iq_profile,
            auth=auth,
            generation=test_chat_profile_generation,
            arm_ttl_ms=test_chat_arm_ttl_ms,
            deadline_ms=test_chat_deadline_ms,
            queue_capacity=test_chat_queue_capacity,
            worker_ledger_path=runtime_dir / "chat-worker-ledger.jsonl",
            delivery_stall_ms=test_chat_delivery_stall_ms,
            test_sink_fail_after=test_chat_sink_fail_after,
        )
        fake_ctx = chat_mod.ChatFixtureContext(chat_token=fixture_chat_token)
        handler_cls = serve.make_handler(fake_ctx, binding_seam=chat_service)
        internal_httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        internal_httpd.daemon_threads = True
        internal_port = int(internal_httpd.server_address[1])
        internal_thread = threading.Thread(
            target=internal_httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            name="q166-internal-serve",
            daemon=True,
        )
        internal_thread.start()
        lab_dist_path = Path(lab_dist) if lab_dist else REPO_ROOT / "web" / "dist"
        chat_fixture = {
            "profile_id": chat_service.profile.profile_id,
            "profile_generation": chat_service.profile.generation,
            "profile_sha256": chat_service.profile.profile_sha256,
            "capture_preset": chat_service.profile.capture_preset,
            "model_id": chat_service.profile.model_id,
            "input_ids": list(chat_service.profile.input_ids),
            "max_input_ids": chat_service.profile.max_input_ids,
            "max_output_ids": chat_service.profile.max_output_ids,
            "deadline_ms": chat_service.profile.deadline_ms,
            "arm_ttl_ms": chat_service.profile.arm_ttl_ms,
            "worker_mode": test_iq_fake_mode,
            "synthetic": True,
            "muse_unavailable": True,
        }
        config = FixtureHarnessConfig(
            shell_path=Path(shell_path) if shell_path else REPO_ROOT / "tools" / "chat_ui.html",
            lab_dist=lab_dist_path,
            inspector_assets_dir=Path(inspector_assets_dir)
            if inspector_assets_dir
            else lab_dist_path / "inspector-assets",
            expected_host=expected_host,
            expected_origin=expected_origin,
            inspector_signal=inspector_signal,
            missing_inspector_assets=missing_inspector_assets,
            diagnostics_offline_file=Path(diagnostics_offline_file) if diagnostics_offline_file else None,
            request_log_path=Path(request_log_path) if request_log_path else runtime_dir / "requests.jsonl",
            fixture_chat_token=fixture_chat_token,
            chat_fixture=chat_fixture,
        )
        inner = create_app(
            store,
            manager,
            auth,
            lab_dist=lab_dist_path,
            shutdown_callback=cleanup,
            chat_service=chat_service,
        )
        inner_fixture = FixtureHarnessApp(config, inner)
        app = _ChatBindingFixtureApp(
            config,
            inner_fixture,
            upstream_host="127.0.0.1",
            upstream_port=internal_port,
            chat_service=chat_service,
            test_chat_fault=test_chat_fault,
        )
        digest = schema_digest()
        endpoint = {
            "schema_version": SCHEMA_VERSION,
            "service_version": SERVICE_VERSION,
            "slice_id": SLICE_ID,
            "host": "127.0.0.1",
            "port": actual_port,
            "base_url": f"http://{expected_host}/diag/v1",
            "lab_url": f"http://{expected_host}/lab",
            "pid": os.getpid(),
            "schema_digest": digest,
            "chat_binding": chat_fixture,
        }
        _write_private_file(capability_path, (capability + "\n").encode("utf-8"))
        _write_private_file(chat_token_path, (fixture_chat_token + "\n").encode("utf-8"))
        _write_private_file(secondary_capability_path, (secondary_capability + "\n").encode("utf-8"))
        _write_private_file(secondary_chat_token_path, (secondary_chat_token + "\n").encode("utf-8"))
        _write_private_file(capture_only_capability_path, (capture_only_capability + "\n").encode("utf-8"))
        _write_private_file(endpoint_path, canonical_json_bytes(endpoint) + b"\n")
        sys.stderr.write(
            f"Q166 chat fixture listening on {expected_origin} (schema {digest[:12]}"
            + (f", interrupted={len(interrupted)}" if interrupted else "")
            + f", fake_mode={test_iq_fake_mode}, internal_port={internal_port})\n"
        )
        sys.stderr.flush()
        config_app = uvicorn.Config(
            app,
            log_level="warning",
            access_log=False,
            timeout_keep_alive=5,
            server_header=False,
            date_header=False,
        )
        server = uvicorn.Server(config_app)
        server.run(sockets=[sock])
        return 0
    finally:
        cleanup()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Q4SM-166 offline bound chat fixture server")
    parser.add_argument("--runtime-dir", required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--lab-dist", default=None)
    parser.add_argument("--inspector-assets-dir", default=None)
    parser.add_argument("--shell-path", default=None)
    parser.add_argument("--request-log", default=None)
    parser.add_argument("--test-iq-fake-mode", choices=list(FAKE_TEST_MODES), default="normal")
    parser.add_argument("--test-chat-arm-ttl-ms", type=int, default=m.CHAT_ARM_TTL_MS)
    parser.add_argument("--test-chat-deadline-ms", type=int, default=m.CHAT_DEADLINE_MS)
    parser.add_argument("--test-chat-queue-capacity", type=int, default=m.CHAT_QUEUE_CAPACITY)
    parser.add_argument("--test-chat-profile-generation", default=m.CHAT_PROFILE_GENERATION)
    parser.add_argument("--test-chat-delivery-stall-ms", type=int, default=0)
    parser.add_argument("--test-chat-sink-fail-after", type=int, default=None)
    parser.add_argument("--test-chat-fault", choices=list(CHAT_FAULTS), default=None)
    parser.add_argument("--inspector-signal", dest="inspector_signal", action="store_true", default=True)
    parser.add_argument("--no-inspector-signal", dest="inspector_signal", action="store_false")
    parser.add_argument("--missing-inspector-assets", action="store_true")
    parser.add_argument("--diagnostics-offline-file", default=None)
    parser.add_argument("--fixture-chat-token", default=FIXTURE_CHAT_TOKEN_DEFAULT)
    parser.add_argument("--secondary-chat-token", default=SECONDARY_CHAT_TOKEN_DEFAULT)
    args = parser.parse_args(argv)
    try:
        return run_chat_binding_server(
            Path(args.runtime_dir),
            port=args.port,
            lab_dist=Path(args.lab_dist) if args.lab_dist else None,
            inspector_assets_dir=Path(args.inspector_assets_dir) if args.inspector_assets_dir else None,
            shell_path=Path(args.shell_path) if args.shell_path else None,
            request_log_path=Path(args.request_log) if args.request_log else None,
            inspector_signal=args.inspector_signal,
            missing_inspector_assets=args.missing_inspector_assets,
            diagnostics_offline_file=Path(args.diagnostics_offline_file) if args.diagnostics_offline_file else None,
            test_iq_fake_mode=args.test_iq_fake_mode,
            test_chat_arm_ttl_ms=args.test_chat_arm_ttl_ms,
            test_chat_deadline_ms=args.test_chat_deadline_ms,
            test_chat_queue_capacity=args.test_chat_queue_capacity,
            test_chat_profile_generation=args.test_chat_profile_generation,
            test_chat_delivery_stall_ms=args.test_chat_delivery_stall_ms,
            test_chat_sink_fail_after=args.test_chat_sink_fail_after,
            test_chat_fault=args.test_chat_fault,
            fixture_chat_token=args.fixture_chat_token,
            secondary_chat_token=args.secondary_chat_token,
        )
    except RuntimeError as exc:
        sys.stderr.write(f"Q166 chat fixture refused to start: {exc}\n")
        return 2
    except OSError as exc:
        sys.stderr.write(f"Q166 chat fixture socket error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
