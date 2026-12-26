"""Live HTTP tests for the disposable fixture ASGI composition around real create_app."""
from __future__ import annotations

import json
import re
import socket
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import httpx

from diagnostics.tests.harness.fixture_app import FixtureHarnessApp, FixtureHarnessConfig
from diagnostics.tests.harness.support import (
    read_request_log,
    start_fixture,
    temp_workdir,
)
from diagnostics.tests.slice.support import (
    REPO_ROOT,
    canonical_json_bytes,
    fake_iq_processes,
    http_client,
    iq_run_start_body,
    wait_until,
)
from diagnostics.jsonutil import canonical_json_dumps


SIGNAL_HEADER = "x-q4sm-inspector-fixture"


def parse_sse_data(raw: bytes) -> list[str]:
    items: list[str] = []
    for block in raw.decode("utf-8").split("\n\n"):
        if not block.strip() or block.startswith(":"):
            continue
        for line in block.splitlines():
            if line.startswith("data: "):
                items.append(line[6:])
    return items


class DelegationContractTests(unittest.TestCase):
    def test_wrapper_forwards_lifespan_and_diag_scope_unchanged(self) -> None:
        import asyncio

        with temp_workdir("q4sm165-delegate-") as td:
            seen: dict[str, Any] = {"lifespan": [], "http": [], "sent": []}

            async def fake_inner(scope: dict[str, Any], receive: Any, send: Any) -> None:
                if scope["type"] == "lifespan":
                    while True:
                        message = await receive()
                        seen["lifespan"].append(message["type"])
                        if message["type"] == "lifespan.startup":
                            await send({"type": "lifespan.startup.complete"})
                        elif message["type"] == "lifespan.shutdown":
                            await send({"type": "lifespan.shutdown.complete"})
                            return
                else:
                    seen["http"].append(scope)
                    message = await receive()
                    seen["body_received"] = message
                    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
                    await send({"type": "http.response.body", "body": b'{"ok":true}', "more_body": False})

            config = FixtureHarnessConfig(
                shell_path=REPO_ROOT / "tools" / "chat_ui.html",
                lab_dist=REPO_ROOT / "web" / "dist",
                expected_host="127.0.0.1:9999",
                expected_origin="http://127.0.0.1:9999",
                request_log_path=td / "requests.jsonl",
            )
            app = FixtureHarnessApp(config, fake_inner)

            async def drive_lifespan() -> None:
                queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
                await queue.put({"type": "lifespan.startup"})
                await queue.put({"type": "lifespan.shutdown"})

                async def receive() -> dict[str, Any]:
                    return await queue.get()

                async def send(message: dict[str, Any]) -> None:
                    seen["sent"].append(message)

                await app({"type": "lifespan", "asgi": {"version": "3.0"}}, receive, send)

            asyncio.run(drive_lifespan())
            self.assertEqual(seen["lifespan"], ["lifespan.startup", "lifespan.shutdown"])
            self.assertEqual(
                [m["type"] for m in seen["sent"]],
                ["lifespan.startup.complete", "lifespan.shutdown.complete"],
            )

            async def drive_http() -> None:
                body_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
                await body_queue.put({"type": "http.request", "body": b"", "more_body": False})
                incoming = {"type": "http.request", "body": b"", "more_body": False}
                sent: list[dict[str, Any]] = []

                async def receive() -> dict[str, Any]:
                    return await body_queue.get()

                async def send(message: dict[str, Any]) -> None:
                    sent.append(message)

                scope = {
                    "type": "http",
                    "asgi": {"version": "3.0"},
                    "http_version": "1.1",
                    "method": "GET",
                    "scheme": "http",
                    "path": "/diag/v1/capabilities",
                    "raw_path": b"/diag/v1/capabilities",
                    "query_string": b"",
                    "headers": [
                        (b"host", b"127.0.0.1:9999"),
                        (b"x-q4sm-diag-capability", b"unchanged-capability"),
                    ],
                    "state": {"marker": "preserved"},
                    "client": ("127.0.0.1", 12345),
                    "server": ("127.0.0.1", 9999),
                }
                await app(scope, receive, send)
                self.assertIs(seen["http"][-1], scope)
                self.assertEqual(seen["http"][-1]["state"], {"marker": "preserved"})
                self.assertEqual(seen["body_received"], incoming)
                self.assertEqual(sent[0]["type"], "http.response.start")
                self.assertEqual(sent[0]["status"], 200)
                self.assertEqual(sent[1]["body"], b'{"ok":true}')
                # Inner response was not duplicated or rewritten by wrapper.
                self.assertEqual(len(sent), 2)

            asyncio.run(drive_http())

    def test_fixture_harness_source_has_no_real_server_engine_or_search(self) -> None:
        harness_dir = REPO_ROOT / "diagnostics" / "tests" / "harness"
        modules = [
            path
            for path in harness_dir.glob("*.py")
            if not path.name.startswith("test_") and path.name != "__init__.py"
        ]
        self.assertGreaterEqual(len(modules), 5)
        for path in modules:
            raw_text = path.read_text(encoding="utf-8")
            text = re.sub(r'""".*?"""', "", raw_text, flags=re.DOTALL)
            text = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
            for forbidden in (
                "tools.serve",
                "from tools import serve",
                "EngineWorker",
                "ServerContext",
                "web_search_ddg",
                "probe_gpu_memory",
                "load_qwen4_tokenizer",
            ):
                self.assertNotIn(forbidden, text, f"{path.name} contains forbidden {forbidden}")
            if path.name in ("fixture_app.py", "server.py"):
                self.assertNotIn("subprocess", text, f"{path.name} must not launch processes")
                self.assertNotIn("serve.py", text, f"{path.name} must not reference serve.py")


class FixtureShellAndChatTests(unittest.TestCase):
    def test_shell_bytes_signal_stub_routes_and_denials(self) -> None:
        shell = (REPO_ROOT / "tools" / "chat_ui.html").read_bytes()
        with temp_workdir("q4sm165-routes-") as td, start_fixture(td) as fixture:
            client = http_client()
            try:
                for path in ("/", "/index.html"):
                    r = client.get(fixture.origin + path)
                    self.assertEqual(r.status_code, 200)
                    self.assertEqual(r.content, shell)
                    self.assertEqual(r.headers["content-type"], "text/html; charset=utf-8")
                health = client.get(fixture.origin + "/health")
                self.assertEqual(health.status_code, 200)
                self.assertEqual(health.headers[SIGNAL_HEADER], "enabled")
                self.assertEqual(health.json()["model"], "qwen4-35b-a3b")
                self.assertEqual(health.json()["pid"], 4242)
                manifest = client.get(fixture.origin + "/manifest.webmanifest")
                self.assertEqual(manifest.status_code, 200)
                self.assertEqual(manifest.json()["start_url"], "/")
                models = client.get(fixture.origin + "/v1/models")
                self.assertEqual(models.status_code, 200)
                self.assertEqual([m["id"] for m in models.json()["data"]], ["qwen4-35b-a3b", "Qwen4-35B-A3B"])
                telemetry = client.get(fixture.origin + "/v1/telemetry")
                self.assertEqual(telemetry.status_code, 200)
                self.assertEqual(telemetry.json()["active_requests"], 0)
                self.assertEqual(telemetry.json()["last_decode_tps"], 0.0)
                # Denied unexpected calls including real search.
                for path, method, body, expected in (
                    ("/v1/search", "POST", b'{"query":"forbidden"}', 403),
                    ("/search", "POST", b'{"query":"forbidden"}', 403),
                    ("/v1/unknown", "GET", None, 404),
                    ("/assets/whatever.js", "GET", None, 404),
                    ("/health", "POST", b"{}", 405),
                ):
                    r = client.request(
                        method,
                        fixture.origin + path,
                        content=body,
                        headers={"Content-Type": "application/json"} if body else {},
                    )
                    self.assertEqual(r.status_code, expected, path)
                    self.assertNotIn("access-control-allow-origin", r.headers)
                # Exact Host and Origin enforced on fixture routes too.
                r = client.get(fixture.origin + "/health", headers={"Host": "evil.example"})
                self.assertEqual(r.status_code, 400)
                self.assertEqual(r.json()["error"]["code"], "invalid_host")
                for origin in ("http://evil.example", "null"):
                    r = client.get(fixture.origin + "/health", headers={"Origin": origin})
                    self.assertEqual(r.status_code, 403)
                    self.assertEqual(r.json()["error"]["code"], "forbidden_origin")
                    r = client.get(fixture.origin + "/inspector-assets/inspector.js", headers={"Origin": origin})
                    self.assertEqual(r.status_code, 403)
                    r = client.post(
                        fixture.origin + "/v1/chat/completions",
                        headers={"Origin": origin, "Content-Type": "application/json"},
                        content=b'{"messages":[{"role":"user","content":"x"}],"stream":true}',
                    )
                    self.assertEqual(r.status_code, 403)
                    self.assertEqual(r.json()["error"]["code"], "forbidden_origin")
                # Duplicate Host rejected with an explicit error.
                with socket.create_connection(("127.0.0.1", fixture.port), timeout=3) as sock:
                    sock.sendall(
                        f"GET /health HTTP/1.1\r\nHost: {fixture.endpoint['host']}:{fixture.port}\r\n"
                        f"Host: {fixture.endpoint['host']}:{fixture.port}\r\nConnection: close\r\n\r\n".encode()
                    )
                    raw = b""
                    while True:
                        part = sock.recv(4096)
                        if not part:
                            break
                        raw += part
                self.assertEqual(raw.split(b"\r\n", 1)[0], b"HTTP/1.1 400 Bad Request")
                self.assertIn(b"Connection: close", raw)
                # Manifest-listed assets only.
                asset_meta = json.loads((REPO_ROOT / "web/dist/inspector-assets/manifest.json").read_text())
                names = [entry["name"] for entry in asset_meta["files"]]
                self.assertEqual(names, ["inspector.js"])
                expected = (REPO_ROOT / "web/dist/inspector-assets/inspector.js").read_bytes()
                asset = client.get(fixture.origin + "/inspector-assets/inspector.js")
                self.assertEqual(asset.status_code, 200)
                self.assertEqual(asset.content, expected)
                self.assertEqual(asset.headers["content-type"], "text/javascript")
                for path in (
                    "/inspector-assets/manifest.json",
                    "/inspector-assets/unknown.js",
                    "/inspector-assets/",
                    "/inspector-assets/inspector.js.map",
                    "/inspector-assets/..%2Flab.html",
                    "/inspector-assets/%2e%2e%2flab.html",
                ):
                    bad = client.get(fixture.origin + path)
                    self.assertEqual(bad.status_code, 404, path)
                    self.assertEqual(bad.json()["error"]["code"], "not_found")
                # Real lab route is delegated unchanged with CSP/bootstrap cookie.
                lab = client.get(fixture.lab_url)
                self.assertEqual(lab.status_code, 200)
                self.assertIn("frame-ancestors 'none'", lab.headers.get("content-security-policy", ""))
                cookies = lab.headers.get_list("set-cookie")
                self.assertEqual(len(cookies), 1)
                self.assertIn("q4sm_diag_bootstrap=", cookies[0])
                self.assertIn("Path=/diag/v1/session", cookies[0])
                log = read_request_log(fixture.request_log)
                routes = [e["route"] for e in log]
                self.assertIn("shell", routes)
                self.assertIn("health", routes)
                self.assertIn("inspector_asset", routes)
                self.assertIn("diag_delegate", routes)
                rejected = [e for e in log if e["route"] == "fixture_rejected"]
                self.assertTrue(any(e["denied_reason"] == "fixture_search_denied" for e in rejected))
                self.assertTrue(any(e["denied_reason"] == "unexpected_route" for e in rejected))
                self.assertTrue(any(e["denied_reason"] == "invalid_asset_path" for e in rejected))
            finally:
                client.close()

    def test_manifest_asset_bytes_cached_at_startup_not_reread_after_mutation(self) -> None:
        import shutil

        with temp_workdir("q4sm165-asset-cache-") as td:
            assets_dir = td / "inspector-assets"
            shutil.copytree(REPO_ROOT / "web" / "dist" / "inspector-assets", assets_dir)
            original = (assets_dir / "inspector.js").read_bytes()
            with start_fixture(td, inspector_assets_dir=assets_dir) as fixture:
                client = http_client()
                try:
                    first = client.get(fixture.origin + "/inspector-assets/inspector.js")
                    self.assertEqual(first.status_code, 200)
                    self.assertEqual(first.content, original)
                    # Mutate the independent temporary copy after startup and manifest verification.
                    (assets_dir / "inspector.js").write_bytes(b"mutated-after-startup")
                    second = client.get(fixture.origin + "/inspector-assets/inspector.js")
                    self.assertEqual(second.status_code, 200)
                    self.assertEqual(second.content, original)
                    self.assertNotEqual(second.content, b"mutated-after-startup")
                    # Replacing the manifest after startup also cannot alter the cached allowlist/data.
                    (assets_dir / "manifest.json").write_text("{}", encoding="utf-8")
                    third = client.get(fixture.origin + "/inspector-assets/inspector.js")
                    self.assertEqual(third.status_code, 200)
                    self.assertEqual(third.content, original)
                finally:
                    client.close()

    def test_no_signal_mode_omits_fixture_header_only(self) -> None:
        with temp_workdir("q4sm165-nosig-") as td, start_fixture(td, inspector_signal=False) as fixture:
            client = http_client()
            try:
                r = client.get(fixture.origin + "/health")
                self.assertEqual(r.status_code, 200)
                self.assertNotIn(SIGNAL_HEADER, r.headers)
                self.assertEqual(r.json()["model"], "qwen4-35b-a3b")
            finally:
                client.close()

    def test_split_chat_sse_hold_reasoning_content_usage_timings_done_and_abort(self) -> None:
        with temp_workdir("q4sm165-chat-") as td:
            chat_barrier = td / "chat-release"
            with start_fixture(td, chat_barrier_file=chat_barrier) as fixture:
                body = canonical_json_bytes(
                    {
                        "model": "qwen4-35b-a3b",
                        "messages": [{"role": "user", "content": "fixture prompt"}],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                )
                with httpx.Client(trust_env=False, timeout=8.0) as client:
                    # Telemetry while split stream is held reflects one active synthetic chat request.
                    chunks: list[bytes] = []
                    release_error: list[BaseException] = []

                    def later_release() -> None:
                        try:
                            time.sleep(0.25)
                            tele = client.get(fixture.origin + "/v1/telemetry").json()
                            assert tele["active_requests"] == 1, tele
                            assert tele["requests_total"] == 1, tele
                            assert tele["last_decode_tps"] == 0.0, tele
                            chat_barrier.write_text("release\n", encoding="utf-8")
                        except BaseException as exc:  # pragma: no cover - asserted below
                            release_error.append(exc)

                    thread = threading.Thread(target=later_release, daemon=True)
                    thread.start()
                    with client.stream(
                        "POST",
                        fixture.origin + "/v1/chat/completions",
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": "Bearer fixture-chat-token",
                        },
                        content=body,
                    ) as response:
                        self.assertEqual(response.status_code, 200)
                        self.assertEqual(response.headers["content-type"], "text/event-stream; charset=utf-8")
                        for chunk in response.iter_bytes():
                            chunks.append(chunk)
                    thread.join(timeout=4.0)
                    self.assertEqual(release_error, [])
                    frames = parse_sse_data(b"".join(chunks))
                    self.assertEqual(frames[-1], "[DONE]")
                    objs = [json.loads(f) for f in frames[:-1]]
                    self.assertTrue(any(o["choices"] and o["choices"][0]["delta"].get("reasoning_content") == "Fixture reasoning: synthetic plan." for o in objs))
                    content = "".join(
                        o["choices"][0]["delta"].get("content", "")
                        for o in objs
                        if o.get("choices") and o["choices"][0]["delta"].get("content")
                    )
                    self.assertEqual(content, "Fixture reply.")
                    self.assertTrue(any(o.get("usage", {}).get("completion_tokens") == 2 for o in objs))
                    self.assertTrue(any(o.get("timings", {}).get("decode_tokens_per_second") == 12.5 for o in objs))
                    self.assertTrue(any(o.get("choices") and o["choices"][0].get("finish_reason") == "stop" for o in objs))
                    telemetry_after = client.get(fixture.origin + "/v1/telemetry").json()
                    self.assertEqual(telemetry_after["active_requests"], 0)
                    self.assertEqual(telemetry_after["requests_total"], 1)
                    self.assertEqual(telemetry_after["last_decode_tps"], 12.5)

                    # Independent chat abort/disconnect is observed and releases synthetic active count.
                    chat_barrier.unlink(missing_ok=True)
                    aborted_chunks: list[bytes] = []
                    with client.stream(
                        "POST",
                        fixture.origin + "/v1/chat/completions",
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": "Bearer fixture-chat-token",
                        },
                        content=body,
                    ) as response:
                        self.assertEqual(response.status_code, 200)
                        iterator = response.iter_bytes()
                        first = next(iterator)
                        aborted_chunks.append(first)
                        # Close stream before releasing barrier/disconnect -> fixture watcher sees disconnect.
                    wait_until(
                        lambda: any(
                            e.get("route") == "chat" and e.get("chat_disconnected") is True
                            for e in read_request_log(fixture.request_log)
                        ),
                        timeout=4.0,
                        label="fixture chat abort logged",
                    )
                    telemetry_abort = client.get(fixture.origin + "/v1/telemetry").json()
                    self.assertEqual(telemetry_abort["active_requests"], 0)
                    self.assertEqual(telemetry_abort["requests_total"], 2)
                    log = read_request_log(fixture.request_log)
                    chats = [e for e in log if e.get("route") == "chat"]
                    self.assertTrue(all(e["authorization_matches_fixture_token"] for e in chats))
                    self.assertTrue(all(e["authorization_present"] and not e.get("csrf_present") for e in chats))

    def test_real_worker_selection_denied_before_spawn_and_grouped_iq_timestamps(self) -> None:
        # Default-disabled fixture has no IQ profile: engine start denied before spawn.
        with temp_workdir("q4sm165-deny-") as td, start_fixture(td) as fixture:
            client = http_client()
            try:
                r = client.get(fixture.lab_url)
                self.assertEqual(r.status_code, 200)
                session_res = client.post(
                    fixture.origin + "/diag/v1/session",
                    headers={"Content-Type": "application/json", "Origin": fixture.origin},
                    content=b"{}",
                )
                self.assertEqual(session_res.status_code, 200)
                csrf = session_res.json()["csrf_token"]
                denied = client.post(
                    fixture.base_url + "/runs",
                    headers={
                        "Content-Type": "application/json",
                        "Origin": fixture.origin,
                        "X-Q4SM-CSRF": csrf,
                    },
                    content=canonical_json_bytes(iq_run_start_body("denied-real-worker", [101], 1)),
                )
                self.assertEqual(denied.status_code, 403)
                self.assertEqual(denied.json()["error"]["code"], "engine_start_denied")
                self.assertEqual(denied.json()["error"]["details"]["reason"], "iq_stdio_adapter_default_disabled")
                self.assertEqual(client.get(fixture.base_url + "/runs").json()["total"], 0)
                self.assertEqual(fake_iq_processes(), [])
            finally:
                client.close()

        # Fixed fake profile enabled only in test mode: grouped burst shares observation timestamp, no invented timing.
        with temp_workdir("q4sm165-grouped-") as td:
            barrier = td / "iq-release"
            barrier.write_text("release\n", encoding="utf-8")
            with start_fixture(
                td,
                barrier_file=barrier,
                iq_fake_worker=True,
                iq_fake_mode="grouped",
            ) as fixture:
                client = http_client()
                try:
                    r = client.get(fixture.lab_url)
                    self.assertEqual(r.status_code, 200)
                    session_res = client.post(
                        fixture.origin + "/diag/v1/session",
                        headers={"Content-Type": "application/json", "Origin": fixture.origin},
                        content=b"{}",
                    )
                    csrf = session_res.json()["csrf_token"]
                    # Extra executable/args controls are rejected by strict schema before any spawn.
                    bad_body = iq_run_start_body("bad-fields", [101, 102, 103], 2)
                    bad_body["source"]["executable"] = "/bin/sh"
                    bad = client.post(
                        fixture.base_url + "/runs",
                        headers={
                            "Content-Type": "application/json",
                            "Origin": fixture.origin,
                            "X-Q4SM-CSRF": csrf,
                        },
                        content=canonical_json_bytes(bad_body),
                    )
                    self.assertEqual(bad.status_code, 400)
                    self.assertEqual(bad.json()["error"]["code"], "invalid_request")
                    self.assertEqual(fake_iq_processes(), [])
                    started = client.post(
                        fixture.base_url + "/runs",
                        headers={
                            "Content-Type": "application/json",
                            "Origin": fixture.origin,
                            "X-Q4SM-CSRF": csrf,
                        },
                        content=canonical_json_bytes(iq_run_start_body("grouped-1", [101, 102, 103], 2)),
                    )
                    self.assertEqual(started.status_code, 202)
                    rid = started.json()["run_id"]
                    wait_until(
                        lambda: client.get(fixture.base_url + f"/runs/{rid}").json()["terminal"],
                        timeout=8.0,
                        label="grouped IQ terminal",
                    )
                    snap = client.get(fixture.base_url + f"/runs/{rid}").json()
                    self.assertEqual(snap["state"], "succeeded")
                    events = client.get(fixture.base_url + f"/runs/{rid}/events").json()
                    tokens = [e for e in events["items"] if e["kind"] == "token"]
                    self.assertEqual([t["payload"]["token_id"] for t in tokens], [201, 202])
                    self.assertEqual(tokens[0]["observed_ns"], tokens[1]["observed_ns"])
                    self.assertNotIn(
                        True,
                        [e["kind"] in {"layer_begin", "layer_end", "cpu", "copy", "kernel", "wait"} for e in events["items"]],
                    )
                    result = client.get(fixture.base_url + f"/runs/{rid}/result").json()
                    self.assertEqual(result["result"]["output_ids"], [201, 202])
                    wait_until(lambda: not fake_iq_processes(), timeout=3.0, label="grouped child reaped")
                finally:
                    client.close()


if __name__ == "__main__":
    unittest.main()
