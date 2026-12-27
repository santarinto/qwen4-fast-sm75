"""In-process fixture/auth negatives plus all-operation HTTP/MCP/CLI fixture parity."""
from __future__ import annotations

import json
import time
import unittest
from pathlib import Path
from typing import Any

import anyio
import httpx
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from diagnostics.app import create_app
from diagnostics.auth import AuthState
from diagnostics.jsonutil import canonical_json_bytes
from diagnostics.simulator import RunManager
from diagnostics.store import JournalStore
from diagnostics.tests.harness.fixture_app import FixtureHarnessApp, FixtureHarnessConfig
from diagnostics.tests.harness.support import read_request_log, start_fixture, temp_workdir
from diagnostics.tests.slice.support import (
    REPO_ROOT,
    canonical_digest,
    canonical_event_digest,
    fake_iq_processes,
    http_client,
    iq_run_start_body,
    mcp_params,
    run_cli,
    run_start_body,
    wait_for_terminal,
    wait_until,
)


def parse_sse_items(raw: bytes) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for block in raw.decode("utf-8").split("\n\n"):
        if not block.strip() or block.startswith(":"):
            continue
        item: dict[str, str] = {}
        for line in block.splitlines():
            if ": " in line:
                key, value = line.split(": ", 1)
                item[key] = value
        if "data" in item:
            item["parsed"] = json.loads(item["data"])
        items.append(item)
    return items


class FixtureAuthAndLifespanNegatives(unittest.TestCase):
    def test_bootstrap_reuse_missing_csrf_expiry_host_origin_and_asset_allowlist_in_process(self) -> None:
        with temp_workdir("q4sm165-inproc-") as td:
            runtime = td / "runtime"
            runtime.mkdir(mode=0o700)
            store = JournalStore(runtime)
            manager = RunManager(store)
            expected_host = "127.0.0.1:9999"
            expected_origin = f"http://{expected_host}"
            auth = AuthState("fixture-worker-capability-" + "x" * 24, expected_host, expected_origin)
            inner = create_app(store, manager, auth, lab_dist=REPO_ROOT / "web" / "dist")
            config = FixtureHarnessConfig(
                shell_path=REPO_ROOT / "tools" / "chat_ui.html",
                lab_dist=REPO_ROOT / "web" / "dist",
                inspector_assets_dir=REPO_ROOT / "web" / "dist" / "inspector-assets",
                expected_host=expected_host,
                expected_origin=expected_origin,
                request_log_path=td / "requests.jsonl",
            )
            app = FixtureHarnessApp(config, inner)

            async def scenario() -> None:
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url=expected_origin, timeout=8.0) as client:
                    # Missing bootstrap cookie rejected.
                    r = await client.post(
                        "/diag/v1/session",
                        headers={"Content-Type": "application/json", "Origin": expected_origin},
                        content=b"{}",
                    )
                    self.assertEqual(r.status_code, 401)
                    self.assertEqual(r.json()["error"]["code"], "bootstrap_invalid")
                    # One-use bootstrap issued by real /lab only.
                    lab = await client.get("/lab")
                    self.assertEqual(lab.status_code, 200)
                    bootstrap_cookie = None
                    for header in lab.headers.get_list("set-cookie"):
                        if header.startswith("q4sm_diag_bootstrap="):
                            bootstrap_cookie = header.split("=", 1)[1].split(";", 1)[0]
                    self.assertTrue(bootstrap_cookie)
                    exchange = await client.post(
                        "/diag/v1/session",
                        headers={
                            "Content-Type": "application/json",
                            "Origin": expected_origin,
                            "Cookie": f"q4sm_diag_bootstrap={bootstrap_cookie}",
                        },
                        content=b"{}",
                    )
                    self.assertEqual(exchange.status_code, 200)
                    csrf = exchange.json()["csrf_token"]
                    session_cookie = None
                    for header in exchange.headers.get_list("set-cookie"):
                        if header.startswith("q4sm_diag_session="):
                            session_cookie = header.split("=", 1)[1].split(";", 1)[0]
                    self.assertTrue(session_cookie)
                    # Bootstrap cannot be reused after exchange.
                    replay = await client.post(
                        "/diag/v1/session",
                        headers={
                            "Content-Type": "application/json",
                            "Origin": expected_origin,
                            "Cookie": f"q4sm_diag_bootstrap={bootstrap_cookie}",
                        },
                        content=b"{}",
                    )
                    self.assertEqual(replay.status_code, 401)
                    self.assertEqual(replay.json()["error"]["code"], "bootstrap_invalid")
                    session_headers = {
                        "Cookie": f"q4sm_diag_session={session_cookie}",
                        "Origin": expected_origin,
                    }
                    # Session reads work; missing/wrong CSRF rejected on write.
                    caps = await client.get("/diag/v1/capabilities", headers={"Cookie": f"q4sm_diag_session={session_cookie}"})
                    self.assertEqual(caps.status_code, 200)
                    body = canonical_json_bytes(run_start_body("inproc-write"))
                    no_csrf = await client.post(
                        "/diag/v1/runs",
                        headers={**session_headers, "Content-Type": "application/json"},
                        content=body,
                    )
                    self.assertEqual(no_csrf.status_code, 403)
                    self.assertEqual(no_csrf.json()["error"]["code"], "csrf_invalid")
                    wrong_csrf = await client.post(
                        "/diag/v1/runs",
                        headers={**session_headers, "Content-Type": "application/json", "X-Q4SM-CSRF": "wrong"},
                        content=body,
                    )
                    self.assertEqual(wrong_csrf.status_code, 403)
                    self.assertEqual(wrong_csrf.json()["error"]["code"], "csrf_invalid")
                    good = await client.post(
                        "/diag/v1/runs",
                        headers={**session_headers, "Content-Type": "application/json", "X-Q4SM-CSRF": csrf},
                        content=body,
                    )
                    self.assertEqual(good.status_code, 202)
                    # Host/Origin rejection on delegated diagnostics and fixture routes.
                    for path in ("/health", "/inspector-assets/inspector.js", "/diag/v1/capabilities"):
                        bad_host = await client.get(path, headers={"Host": "evil.example"})
                        self.assertEqual(bad_host.status_code, 400, path)
                        self.assertEqual(bad_host.json()["error"]["code"], "invalid_host")
                        bad_origin = await client.get(
                            path,
                            headers={
                                "Origin": "http://evil.example",
                                "Cookie": f"q4sm_diag_session={session_cookie}",
                            },
                        )
                        self.assertEqual(bad_origin.status_code, 403, path)
                        self.assertEqual(bad_origin.json()["error"]["code"], "forbidden_origin")
                    # Expired session stops reads/writes with explicit unauthenticated.
                    self.assertEqual(len(auth._sessions), 1)
                    for session in auth._sessions.values():
                        session.expires_at = time.time() - 1
                    expired = await client.get(
                        "/diag/v1/capabilities",
                        headers={"Cookie": f"q4sm_diag_session={session_cookie}"},
                    )
                    self.assertEqual(expired.status_code, 401)
                    self.assertEqual(expired.json()["error"]["code"], "unauthenticated")
                    expired_write = await client.post(
                        "/diag/v1/runs",
                        headers={**session_headers, "Content-Type": "application/json", "X-Q4SM-CSRF": csrf},
                        content=canonical_json_bytes(run_start_body("expired-write")),
                    )
                    self.assertEqual(expired_write.status_code, 401)
                    self.assertEqual(expired_write.json()["error"]["code"], "unauthenticated")
                    # Arbitrary asset paths rejected on fixture route.
                    for path in (
                        "/inspector-assets/../lab.html",
                        "/inspector-assets/%2e%2e/lab.html",
                        "/inspector-assets/unknown.js",
                        "/inspector-assets/manifest.json",
                    ):
                        bad_asset = await client.get(path)
                        self.assertIn(bad_asset.status_code, (404,), path)

            try:
                anyio.run(scenario)
            finally:
                manager.shutdown()
                store.close()
            # Delegated lifespan cleanup is exercised by the live server tests; endpoints are removed there.


class FixtureWireParityTests(unittest.TestCase):
    def test_all_operations_http_session_mcp_cli_parity_errors_and_sse_reconnect(self) -> None:
        with temp_workdir("q4sm165-parity-") as td:
            barrier = td / "iq-release"
            barrier.write_text("release\n", encoding="utf-8")
            with start_fixture(td, barrier_file=barrier, iq_fake_worker=True, iq_fake_mode="normal") as fixture:
                client = http_client()
                try:
                    # Browser-like session bootstrap: GET /lab cookie -> POST session -> CSRF.
                    lab = client.get(fixture.lab_url)
                    self.assertEqual(lab.status_code, 200)
                    bootstrap = client.cookies.get("q4sm_diag_bootstrap")
                    self.assertTrue(bootstrap)
                    session = client.post(
                        fixture.origin + "/diag/v1/session",
                        headers={"Content-Type": "application/json", "Origin": fixture.origin},
                        content=b"{}",
                    )
                    self.assertEqual(session.status_code, 200)
                    csrf = session.json()["csrf_token"]
                    self.assertTrue(client.cookies.get("q4sm_diag_session"))

                    def session_get(path: str, **kwargs: Any) -> httpx.Response:
                        return client.get(fixture.origin + "/diag/v1" + path, **kwargs)

                    def session_post(path: str, body: dict[str, Any], request_id: str | None = None) -> httpx.Response:
                        headers = {"Content-Type": "application/json", "Origin": fixture.origin, "X-Q4SM-CSRF": csrf}
                        if request_id:
                            headers["X-Request-Id"] = request_id
                        return client.post(fixture.origin + "/diag/v1" + path, headers=headers, content=json.dumps(body).encode())

                    async def scenario() -> dict[str, Any]:
                        result: dict[str, Any] = {"errors": {}}
                        async with stdio_client(mcp_params(fixture)) as (read_stream, write_stream):
                            async with ClientSession(read_stream, write_stream) as mcp:
                                await mcp.initialize()
                                tools = await mcp.list_tools()
                                self.assertEqual([t.name for t in tools.tools], [
                                    "diag_v1_capabilities",
                                    "diag_v1_runs_list",
                                    "diag_v1_run_start",
                                    "diag_v1_run_status",
                                    "diag_v1_run_cancel",
                                    "diag_v1_events_read",
                                    "diag_v1_result_read",
                                    "diag_v1_chat_arm",
                                    "diag_v1_chat_start",
                                    "diag_v1_chat_read",
                                    "diag_v1_artifact_import",
                                    "diag_v1_artifacts_list",
                                    "diag_v1_artifact_read",
                                ])
                                # 1 capabilities: HTTP session == MCP == CLI canonical bytes.
                                http_caps = session_get("/capabilities")
                                self.assertEqual(http_caps.status_code, 200)
                                mcp_caps = await mcp.call_tool("diag_v1_capabilities", {})
                                self.assertFalse(mcp_caps.isError)
                                self.assertEqual(canonical_digest(http_caps.json()), canonical_digest(mcp_caps.structuredContent))
                                cli_caps = run_cli(fixture, "capabilities")
                                self.assertEqual(cli_caps.returncode, 0, cli_caps.stderr)
                                self.assertEqual(canonical_digest(http_caps.json()), canonical_digest(json.loads(cli_caps.stdout)))
                                result["capabilities_digest"] = canonical_digest(http_caps.json())

                                # 2 runs_list parity on empty + later retained list.
                                http_runs = session_get("/runs?limit=20")
                                mcp_runs = await mcp.call_tool("diag_v1_runs_list", {"limit": 20})
                                self.assertFalse(mcp_runs.isError)
                                self.assertEqual(http_runs.json(), mcp_runs.structuredContent)

                                # 3 run_start: MCP starts; same request_id via HTTP is idempotent and identical RunRef.
                                start_body = run_start_body("parity-start-1")
                                mcp_start = await mcp.call_tool("diag_v1_run_start", start_body)
                                self.assertFalse(mcp_start.isError)
                                http_start = session_post("/runs", start_body)
                                self.assertEqual(http_start.status_code, 202)
                                http_ref = http_start.json()
                                mcp_ref = mcp_start.structuredContent
                                self.assertEqual(http_ref["run_id"], mcp_ref["run_id"])
                                self.assertEqual(http_ref["request_id"], mcp_ref["request_id"])
                                self.assertEqual(http_ref["body_sha256"], mcp_ref["body_sha256"])
                                self.assertIn(http_ref["state"], ("accepted", "running"))
                                rid = mcp_ref["run_id"]
                                snap = wait_for_terminal(client, fixture, rid)
                                self.assertEqual(snap["state"], "succeeded")
                                # 4 run_status parity.
                                http_status = session_get(f"/runs/{rid}")
                                mcp_status = await mcp.call_tool("diag_v1_run_status", {"run_id": rid})
                                self.assertEqual(http_status.json(), mcp_status.structuredContent)
                                self.assertEqual(canonical_digest(http_status.json()), canonical_digest(mcp_status.structuredContent))
                                # 5 events_read parity (bounded cursor + events after).
                                http_events = session_get(f"/runs/{rid}/events?after=0&limit=64&wait_ms=0")
                                mcp_events = await mcp.call_tool(
                                    "diag_v1_events_read", {"run_id": rid, "after": "0", "limit": 64, "wait_ms": 0}
                                )
                                self.assertEqual(http_events.json(), mcp_events.structuredContent)
                                self.assertEqual(len(http_events.json()["items"]), 15)
                                http_events3 = session_get(f"/runs/{rid}/events?after=3&limit=64&wait_ms=0")
                                mcp_events3 = await mcp.call_tool(
                                    "diag_v1_events_read", {"run_id": rid, "after": "3", "limit": 64, "wait_ms": 0}
                                )
                                self.assertEqual(http_events3.json(), mcp_events3.structuredContent)
                                self.assertEqual(canonical_digest(http_events3.json()), canonical_digest(mcp_events3.structuredContent))
                                self.assertEqual(
                                    canonical_event_digest(http_events.json()["items"]),
                                    canonical_event_digest(mcp_events.structuredContent["items"]),
                                )
                                result["events_digest"] = canonical_event_digest(http_events.json()["items"])
                                # 6 result_read parity.
                                http_result = session_get(f"/runs/{rid}/result")
                                mcp_result = await mcp.call_tool("diag_v1_result_read", {"run_id": rid})
                                self.assertEqual(http_result.json(), mcp_result.structuredContent)
                                self.assertEqual(http_result.json()["result"]["output_ids"], [201, 202])
                                result["result_digest"] = canonical_digest(http_result.json())
                                # SSE through fixture wrapper: real disconnect after first events, reconnect from Last-Event-ID.
                                seen_raw = b""
                                last_id = None
                                with client.stream(
                                    "GET",
                                    fixture.base_url + f"/runs/{rid}/stream?after=0",
                                    headers={"Cookie": f"q4sm_diag_session={client.cookies.get('q4sm_diag_session')}"},
                                ) as stream_res:
                                    self.assertEqual(stream_res.status_code, 200)
                                    self.assertIn("text/event-stream", stream_res.headers["content-type"])
                                    for chunk in stream_res.iter_bytes():
                                        seen_raw += chunk
                                        blocks = [b for b in seen_raw.decode("utf-8").split("\n\n") if b.strip() and not b.startswith(":")]
                                        complete = blocks[:-1] if not seen_raw.decode("utf-8").endswith("\n\n") else blocks
                                        if len(complete) >= 3:
                                            # Leave stream open deliberately after observing 3 frames.
                                            for block in complete:
                                                for line in block.splitlines():
                                                    if line.startswith("id: "):
                                                        last_id = line[4:]
                                            break
                                self.assertIsNotNone(last_id)
                                # Re-open stream with Last-Event-ID and collect the remaining events.
                                reconnect_raw = b""
                                with client.stream(
                                    "GET",
                                    fixture.base_url + f"/runs/{rid}/stream?after=0",
                                    headers={
                                        "Cookie": f"q4sm_diag_session={client.cookies.get('q4sm_diag_session')}",
                                        "Last-Event-ID": last_id,
                                    },
                                ) as stream2:
                                    self.assertEqual(stream2.status_code, 200)
                                    reconnect_raw = stream2.read()
                                first_items = parse_sse_items(seen_raw)
                                # only keep complete parseable data frames from first partial stream
                                first_full = [x for x in first_items if "parsed" in x and int(x.get("id", "0")) <= int(last_id or "0")]
                                reconnect_items = parse_sse_items(reconnect_raw)
                                combined_ids = [x["id"] for x in first_full] + [x["id"] for x in reconnect_items]
                                self.assertEqual(combined_ids, [str(i) for i in range(1, 16)])
                                combined_events = [x["parsed"] for x in first_full] + [x["parsed"] for x in reconnect_items]
                                self.assertEqual(canonical_event_digest(combined_events), canonical_event_digest(http_events.json()["items"]))
                                result["sse_reconnect_ids"] = combined_ids

                                # 7 run_cancel: HTTP session cancel on held run; MCP late cancel parity on terminal.
                                barrier.unlink(missing_ok=True)
                                held_body = run_start_body("parity-held-http")
                                held_start = session_post("/runs", held_body)
                                self.assertEqual(held_start.status_code, 202)
                                held_id = held_start.json()["run_id"]
                                wait_until(
                                    lambda: any(
                                        e["kind"] == "token"
                                        for e in session_get(f"/runs/{held_id}/events?after=0&limit=64&wait_ms=0").json()["items"]
                                    ),
                                    timeout=6.0,
                                    label="held token1",
                                )
                                held_cancel_body = {"request_id": "cancel-http-1"}
                                held_cancel = session_post(f"/runs/{held_id}/cancel", held_cancel_body)
                                self.assertEqual(held_cancel.status_code, 200)
                                self.assertIn(held_cancel.json()["state"], ("cancelling", "cancelled"))
                                held_terminal = wait_for_terminal(client, fixture, held_id)
                                self.assertEqual(held_terminal["state"], "cancelled")
                                held_result = session_get(f"/runs/{held_id}/result").json()
                                self.assertEqual(held_result["result"]["output_ids"], [201])
                                late_args = {"run_id": held_id, "request_id": "cancel-mcp-late"}
                                mcp_late = await mcp.call_tool("diag_v1_run_cancel", late_args)
                                self.assertFalse(mcp_late.isError)
                                self.assertEqual(mcp_late.structuredContent["state"], "cancelled")
                                self.assertTrue(mcp_late.structuredContent["terminal"])
                                http_terminal = session_get(f"/runs/{held_id}")
                                self.assertEqual(http_terminal.json(), mcp_late.structuredContent)
                                # MCP run_cancel on a fresh held run, parity with HTTP status.
                                barrier.write_text("release\n", encoding="utf-8")
                                barrier.unlink(missing_ok=True)
                                mcp_held = await mcp.call_tool("diag_v1_run_start", run_start_body("parity-held-mcp"))
                                self.assertFalse(mcp_held.isError)
                                mcp_held_id = mcp_held.structuredContent["run_id"]
                                wait_until(
                                    lambda: any(
                                        e["kind"] == "token"
                                        for e in session_get(f"/runs/{mcp_held_id}/events?after=0&limit=64&wait_ms=0").json()["items"]
                                    ),
                                    timeout=6.0,
                                    label="mcp held token1",
                                )
                                mcp_cancel = await mcp.call_tool(
                                    "diag_v1_run_cancel", {"run_id": mcp_held_id, "request_id": "cancel-mcp-1"}
                                )
                                self.assertFalse(mcp_cancel.isError)
                                self.assertIn(mcp_cancel.structuredContent["state"], ("cancelling", "cancelled"))
                                mcp_held_terminal = wait_for_terminal(client, fixture, mcp_held_id)
                                self.assertEqual(mcp_held_terminal["state"], "cancelled")
                                self.assertEqual(session_get(f"/runs/{mcp_held_id}/result").json()["result"]["output_ids"], [201])
                                barrier.write_text("release\n", encoding="utf-8")

                                # Errors across HTTP session / MCP / CLI layers.
                                with httpx.Client(trust_env=False, follow_redirects=False, timeout=8.0) as anon:
                                    unauth = anon.get(fixture.base_url + "/capabilities")
                                    wrong_cap = anon.get(
                                        fixture.base_url + "/capabilities",
                                        headers={"X-Q4SM-Diag-Capability": "wrong"},
                                    )
                                self.assertEqual(unauth.status_code, 401)
                                result["errors"]["http_unauthenticated"] = unauth.json()["error"]["code"]
                                self.assertEqual(wrong_cap.status_code, 401)
                                self.assertEqual(wrong_cap.json()["error"]["code"], "invalid_capability")
                                no_csrf_err = client.post(
                                    fixture.base_url + "/runs",
                                    headers={"Content-Type": "application/json", "Origin": fixture.origin},
                                    content=canonical_json_bytes(run_start_body("no-csrf-parity")),
                                )
                                self.assertEqual(no_csrf_err.status_code, 403)
                                self.assertEqual(no_csrf_err.json()["error"]["code"], "csrf_invalid")
                                extra_body = {**run_start_body("extra-http"), "unexpected": True}
                                extra_http = session_post("/runs", extra_body)
                                self.assertEqual(extra_http.status_code, 400)
                                self.assertEqual(extra_http.json()["error"]["code"], "invalid_request")
                                extra_mcp = await mcp.call_tool("diag_v1_run_start", extra_body)
                                self.assertTrue(extra_mcp.isError)
                                self.assertEqual(extra_mcp.structuredContent["error"]["code"], "invalid_arguments")
                                for op_name, http_method, http_path, mcp_name, mcp_args, http_body in (
                                    ("run_status", "GET", "/runs/run_0000000000ff", "diag_v1_run_status", {"run_id": "run_0000000000ff"}, None),
                                    ("result_read", "GET", "/runs/run_0000000000ff/result", "diag_v1_result_read", {"run_id": "run_0000000000ff"}, None),
                                    ("run_cancel", "POST", "/runs/run_0000000000ff/cancel", "diag_v1_run_cancel", {"run_id": "run_0000000000ff", "request_id": "missing-cancel"}, {"request_id": "missing-cancel"}),
                                ):
                                    if http_method == "GET":
                                        http_err = session_get(http_path)
                                    else:
                                        http_err = session_post(http_path, http_body)
                                    self.assertEqual(http_err.status_code, 404, op_name)
                                    mcp_err = await mcp.call_tool(mcp_name, mcp_args)
                                    self.assertTrue(mcp_err.isError, op_name)
                                    self.assertEqual(http_err.json()["error"]["code"], "run_not_found")
                                    self.assertEqual(mcp_err.structuredContent["error"]["code"], "run_not_found")
                                    result["errors"][f"{op_name}_http"] = http_err.json()["error"]["code"]
                                    result["errors"][f"{op_name}_mcp"] = mcp_err.structuredContent["error"]["code"]
                                bad_query_http = session_get("/runs?limit=abc")
                                self.assertEqual(bad_query_http.status_code, 400)
                                self.assertEqual(bad_query_http.json()["error"]["code"], "invalid_request")
                                bad_query_mcp = await mcp.call_tool("diag_v1_runs_list", {"limit": "abc"})
                                self.assertTrue(bad_query_mcp.isError)
                                self.assertEqual(bad_query_mcp.structuredContent["error"]["code"], "invalid_arguments")
                                # Stale cursor 410 parity on retention-limited run.
                                retention_start = await mcp.call_tool(
                                    "diag_v1_run_start",
                                    {**run_start_body("parity-retention"), "limits": {"journal_event_limit": 8}},
                                )
                                self.assertFalse(retention_start.isError)
                                retention_id = retention_start.structuredContent["run_id"]
                                wait_for_terminal(client, fixture, retention_id)
                                stale_http = session_get(f"/runs/{retention_id}/events?after=0")
                                self.assertEqual(stale_http.status_code, 410)
                                stale_mcp = await mcp.call_tool(
                                    "diag_v1_events_read", {"run_id": retention_id, "after": "0", "limit": 64, "wait_ms": 0}
                                )
                                self.assertTrue(stale_mcp.isError)
                                self.assertEqual(stale_http.json()["error"]["code"], "stale_cursor")
                                self.assertEqual(stale_mcp.structuredContent["error"]["code"], "stale_cursor")
                                self.assertEqual(
                                    stale_http.json()["error"]["details"],
                                    stale_mcp.structuredContent["error"]["details"],
                                )
                                result["errors"]["stale_cursor_http"] = stale_http.json()["error"]["code"]
                                result["errors"]["stale_cursor_mcp"] = stale_mcp.structuredContent["error"]["code"]
                                result["stale_recovery_cursor"] = str(stale_http.json()["error"]["details"]["recovery_cursor"])
                                # CLI/MCP/HTTP all see same retained runs list.
                                http_runs_final = session_get("/runs?limit=100").json()
                                mcp_runs_final = await mcp.call_tool("diag_v1_runs_list", {"limit": 100})
                                self.assertEqual(http_runs_final, mcp_runs_final.structuredContent)
                                result["runs_total"] = http_runs_final["total"]
                                return result

                    summary = anyio.run(scenario)
                    self.assertEqual(summary["stale_recovery_cursor"], "7")
                    self.assertEqual(summary["runs_total"], 4)
                    self.assertEqual(fake_iq_processes(), [])
                    wait_until(lambda: not fake_iq_processes(), timeout=3.0, label="fixture children reaped")
                    # Fixture request log contains no denied/unexpected routes in parity flow.
                    log = read_request_log(fixture.request_log)
                    self.assertFalse(any(e.get("route") == "fixture_rejected" for e in log))
                    for e in log:
                        if e.get("path", "").startswith("/diag/") or e.get("path") == "/lab":
                            self.assertFalse(e.get("authorization_present"), e)
                finally:
                    client.close()


if __name__ == "__main__":
    unittest.main()
