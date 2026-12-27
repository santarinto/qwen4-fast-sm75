"""End-to-end tests: real HTTP, real stdio MCP SDK, CLI, SSE, lifecycle and negatives."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import time
import unittest
from pathlib import Path
from typing import Any

import anyio
import httpx
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from diagnostics import models as m
from diagnostics import registry
from diagnostics.jsonutil import canonical_json_bytes, canonical_json_dumps, strict_json_loads
from diagnostics.tests.slice.support import (
    PYTHON,
    REPO_ROOT,
    RunningService,
    canonical_digest,
    canonical_event_digest,
    http_client,
    post_start,
    run_cli,
    run_cli_offline,
    start_service,
    stop_process,
    temp_workdir,
    wait_for_terminal,
    wait_for_token1,
    wait_until,
)


def mcp_params(service: RunningService) -> StdioServerParameters:
    return StdioServerParameters(
        command=PYTHON,
        args=["-B", "-m", "diagnostics.mcp_server", "--runtime-dir", str(service.runtime_dir)],
        cwd=str(REPO_ROOT),
    )


def parse_sse_events(raw: bytes) -> list[dict[str, str]]:
    text = raw.decode("utf-8")
    blocks = [b for b in text.split("\n\n") if b.strip() and not b.startswith(":")]
    parsed: list[dict[str, str]] = []
    for block in blocks:
        item: dict[str, str] = {}
        for line in block.split("\n"):
            if ": " in line:
                key, value = line.split(": ", 1)
                item[key] = value
        parsed.append(item)
    return parsed


class HTTPContractTests(unittest.TestCase):
    def test_http_contract_negative_auth_strict_json_and_methods(self) -> None:
        with temp_workdir("q4sm156-neg-") as td, start_service(td) as service:
            client = http_client()
            try:
                base = service.base_url
                # Auth and exact Host/Origin rules.
                r = client.get(base + "/capabilities")
                self.assertEqual(r.status_code, 401)
                self.assertEqual(r.json()["error"]["code"], "unauthenticated")
                self.assertNotIn("access-control-allow-origin", r.headers)
                r = client.get(base + "/capabilities", headers=service.headers(**{"X-Q4SM-Diag-Capability": "wrong"}))
                self.assertEqual(r.status_code, 401)
                self.assertEqual(r.json()["error"]["code"], "invalid_capability")
                r = client.get(base + "/capabilities", headers=service.headers(**{"Host": "evil.example"}))
                self.assertEqual(r.status_code, 400)
                self.assertEqual(r.json()["error"]["code"], "invalid_host")
                for origin in ("http://evil.example", "null"):
                    r = client.get(base + "/capabilities", headers=service.headers(Origin=origin))
                    self.assertEqual(r.status_code, 403, origin)
                    self.assertEqual(r.json()["error"]["code"], "forbidden_origin")
                    self.assertNotIn("access-control-allow-origin", r.headers)
                # Capabilities success has security headers and no CORS.
                r = client.get(base + "/capabilities", headers=service.headers())
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.headers["content-type"], "application/json")
                self.assertEqual(r.headers.get("x-content-type-options"), "nosniff")
                self.assertEqual(r.headers.get("x-frame-options"), "DENY")
                self.assertEqual(r.headers.get("referrer-policy"), "no-referrer")
                self.assertIn("no-store", r.headers.get("cache-control", ""))
                self.assertNotIn("access-control-allow-origin", r.headers)
                # Strict content type, length, duplicate keys, nonfinite, extra fields, coercion.
                url = base + "/runs"
                body = json.dumps(
                    {
                        "request_id": "neg-1",
                        "source": {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"},
                        "preset": "sim_two_token_v1",
                    }
                ).encode()
                r = client.post(url, headers=service.headers(**{"Content-Type": "text/plain"}), content=body)
                self.assertEqual(r.status_code, 415)
                self.assertEqual(r.json()["error"]["code"], "unsupported_media_type")
                r = client.post(
                    url,
                    headers=service.headers(**{"Content-Type": "application/json"}),
                    content=b'{"request_id":"dup","request_id":"dup2","source":{"kind":"simulated"},"preset":"sim_two_token_v1"}',
                )
                self.assertEqual(r.status_code, 400)
                self.assertEqual(r.json()["error"]["code"], "invalid_json")
                self.assertIn("duplicate", r.json()["error"]["message"])
                for raw in (
                    b'{"request_id":"nf","source":{"kind":"simulated"},"preset":"sim_two_token_v1","limits":{"deadline_ms":NaN}}',
                    b'{"request_id":"nf2","source":{"kind":"simulated"},"preset":"sim_two_token_v1","limits":{"deadline_ms":1e999}}',
                ):
                    r = client.post(url, headers=service.headers(**{"Content-Type": "application/json"}), content=raw)
                    self.assertEqual(r.status_code, 400)
                    self.assertEqual(r.json()["error"]["code"], "invalid_json")
                extra = {
                    "request_id": "extra-1",
                    "source": {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"},
                    "preset": "sim_two_token_v1",
                    "unexpected": True,
                }
                r = client.post(
                    url,
                    headers=service.headers(**{"Content-Type": "application/json"}),
                    content=json.dumps(extra).encode(),
                )
                self.assertEqual(r.status_code, 400)
                self.assertEqual(r.json()["error"]["code"], "invalid_request")
                bad_type = json.loads(body)
                bad_type["limits"] = {"deadline_ms": "100"}
                r = client.post(
                    url,
                    headers=service.headers(**{"Content-Type": "application/json"}),
                    content=json.dumps(bad_type).encode(),
                )
                self.assertEqual(r.status_code, 400)
                self.assertEqual(r.json()["error"]["code"], "invalid_request")
                bad_float = json.loads(body)
                bad_float["limits"] = {"deadline_ms": 100.0}
                r = client.post(
                    url,
                    headers=service.headers(**{"Content-Type": "application/json"}),
                    content=json.dumps(bad_float).encode(),
                )
                self.assertEqual(r.status_code, 400)
                r = client.post(
                    url,
                    headers=service.headers(**{"Content-Type": "application/json"}),
                    content=b" " * (20 * 1024),
                )
                self.assertEqual(r.status_code, 413)
                self.assertEqual(r.json()["error"]["code"], "payload_too_large")
                # Strict query parsing and unsupported version routes.
                r = client.get(base + "/runs?bogus=1", headers=service.headers())
                self.assertEqual(r.status_code, 400)
                self.assertEqual(r.json()["error"]["code"], "invalid_request")
                r = client.get(base + "/runs?limit=1&limit=2", headers=service.headers())
                self.assertEqual(r.status_code, 400)
                r = client.get(base + "/runs?limit=abc", headers=service.headers())
                self.assertEqual(r.status_code, 400)
                r = client.get(base + "/runs", headers=service.headers(**{"Host": "127.0.0.1"}))
                self.assertEqual(r.status_code, 400)
                r = client.request("PUT", url, headers=service.headers())
                self.assertEqual(r.status_code, 405)
                self.assertEqual(r.json()["error"]["code"], "method_not_allowed")
                r = client.get(service.origin + "/diag/v2/capabilities", headers=service.headers())
                self.assertEqual(r.status_code, 404)
                self.assertEqual(r.json()["error"]["code"], "not_found")
                # A valid call with the exact contract still works.
                r = client.get(base + "/runs", headers=service.headers())
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["items"], [])
            finally:
                client.close()

    def test_engine_start_denied_via_http_mcp_cli_and_offline_failures(self) -> None:
        with temp_workdir("q4sm156-engine-") as td:
            # start_service is a context manager; enter manually so we can stop and test offline.
            cm = start_service(td)
            service = cm.__enter__()
            try:
                client = http_client()
                base = service.base_url
                engine_body = {
                    "request_id": "eng-http",
                    "source": {"kind": "engine", "engine": "iq_stdio"},
                    "preset": "sim_two_token_v1",
                }
                r = client.post(
                    base + "/runs",
                    headers=service.headers(**{"Content-Type": "application/json"}),
                    content=canonical_json_bytes(engine_body),
                )
                self.assertEqual(r.status_code, 403)
                self.assertEqual(r.json()["error"]["code"], "engine_start_denied")
                self.assertEqual(r.json()["error"]["request_id"], "eng-http")
                self.assertEqual(r.json()["error"]["details"]["engine"], "iq_stdio")
                cli = run_cli(service, "start", "--request-id", "eng-cli", "--source-kind", "engine", "--engine", "iq_stdio")
                self.assertEqual(cli.returncode, 1)
                cli_err = json.loads(cli.stderr.strip())
                self.assertEqual(cli_err["error"]["code"], "engine_start_denied")
                self.assertEqual(cli_err["error"]["request_id"], "eng-cli")

                async def mcp_engine_and_schema() -> None:
                    async with stdio_client(mcp_params(service)) as (read_stream, write_stream):
                        async with ClientSession(read_stream, write_stream) as session:
                            init = await session.initialize()
                            self.assertEqual(init.serverInfo.name, "qwen4-diagnostics-v1")
                            listed = await session.list_tools()
                            expected = registry.mcp_tools()
                            self.assertEqual([t.name for t in listed.tools], [t["name"] for t in expected])
                            for actual, exp in zip(listed.tools, expected):
                                self.assertEqual(actual.inputSchema, exp["inputSchema"])
                                self.assertEqual(actual.outputSchema, exp["outputSchema"])
                            result = await session.call_tool(
                                "diag_v1_run_start",
                                {
                                    "request_id": "eng-mcp",
                                    "source": {"kind": "engine", "engine": "iq_stdio"},
                                    "preset": "sim_two_token_v1",
                                },
                            )
                            self.assertTrue(result.isError)
                            self.assertEqual(result.structuredContent["error"]["code"], "engine_start_denied")
                            self.assertEqual(result.structuredContent["error"]["request_id"], "eng-mcp")

                anyio.run(mcp_engine_and_schema)
                # No run was created by denied engine starts.
                r = client.get(base + "/runs", headers=service.headers())
                self.assertEqual(r.json()["total"], 0)
                client.close()
                # Stop service: CLI and MCP must fail when absent.
                stop_process(service)
                self.assertFalse((service.runtime_dir / "endpoint.json").exists())
                offline_cli = run_cli_offline(service.runtime_dir, "capabilities")
                self.assertEqual(offline_cli.returncode, 1)
                offline_err = json.loads(offline_cli.stderr.strip())
                self.assertEqual(offline_err["error"]["code"], "service_unavailable")
                missing_dir = td / "no-such-runtime"
                missing_cli = run_cli_offline(missing_dir, "capabilities")
                self.assertEqual(missing_cli.returncode, 1)
                self.assertEqual(json.loads(missing_cli.stderr)["error"]["code"], "service_unavailable")

                async def mcp_offline() -> None:
                    async with stdio_client(mcp_params(service)) as (read_stream, write_stream):
                        async with ClientSession(read_stream, write_stream) as session:
                            await session.initialize()
                            listed = await session.list_tools()
                            self.assertEqual(len(listed.tools), 13)
                            cap = await session.call_tool("diag_v1_capabilities", {})
                            self.assertTrue(cap.isError)
                            self.assertEqual(cap.structuredContent["error"]["code"], "service_unavailable")
                            start = await session.call_tool("diag_v1_run_start", {"request_id": "offline-mcp", "source": {"kind": "simulated"}, "preset": "sim_two_token_v1"})
                            self.assertTrue(start.isError)
                            self.assertEqual(start.structuredContent["error"]["code"], "service_unavailable")
                            self.assertEqual(start.structuredContent["error"]["request_id"], "offline-mcp")

                anyio.run(mcp_offline)
            finally:
                cm.__exit__(None, None, None)


class LifecycleAndParityTests(unittest.TestCase):
    def test_full_http_mcp_cli_sse_parity_with_barrier_and_replay(self) -> None:
        with temp_workdir("q4sm156-parity-") as td, start_service(td) as service:
            client = http_client()
            try:
                base = service.base_url
                caps_http = client.get(base + "/capabilities", headers=service.headers()).json()
                r = post_start(client, service, "parity-1")
                self.assertEqual(r.status_code, 202)
                run_ref = r.json()
                self.assertEqual(run_ref["state"], "accepted")
                rid = run_ref["run_id"]
                events_before = wait_for_token1(client, service, rid)
                self.assertFalse(events_before["complete"])
                self.assertEqual([e["kind"] for e in events_before["items"]], ["state", "state", "cpu", "layer_begin", "layer_end", "layer_begin", "layer_end", "token"])
                self.assertFalse(any(e["kind"] == "state" and e["payload"]["state"] in ("succeeded", "failed", "timed_out", "cancelled") for e in events_before["items"]))
                result_before = client.get(base + f"/runs/{rid}/result", headers=service.headers()).json()
                self.assertEqual(result_before["status"], "not_ready")
                status_before = client.get(base + f"/runs/{rid}", headers=service.headers()).json()
                self.assertFalse(status_before["terminal"])
                self.assertIn(status_before["state"], ("accepted", "running"))

                mcp_state: dict[str, Any] = {}

                async def mcp_run() -> None:
                    async with stdio_client(mcp_params(service)) as (read_stream, write_stream):
                        async with ClientSession(read_stream, write_stream) as session:
                            init = await session.initialize()
                            mcp_state["init"] = {"serverInfo": {"name": init.serverInfo.name, "version": init.serverInfo.version}}
                            listed = await session.list_tools()
                            mcp_state["tools"] = [t.name for t in listed.tools]
                            self.assertEqual(mcp_state["tools"], [t["name"] for t in registry.mcp_tools()])
                            cap = await session.call_tool("diag_v1_capabilities", {})
                            self.assertFalse(cap.isError)
                            mcp_state["capabilities"] = cap.structuredContent
                            self.assertEqual(cap.structuredContent["schema_digest"], caps_http["schema_digest"])
                            self.assertEqual(canonical_digest(cap.structuredContent), canonical_digest(caps_http))
                            mcp_state["tools_list"] = [
                                {
                                    "name": t.name,
                                    "inputSchema": t.inputSchema,
                                    "outputSchema": t.outputSchema,
                                }
                                for t in listed.tools
                            ]
                            ev = await session.call_tool(
                                "diag_v1_events_read",
                                {"run_id": rid, "after": "0", "limit": 64, "wait_ms": 100},
                            )
                            self.assertFalse(ev.isError)
                            mcp_state["events_before"] = ev.structuredContent
                            self.assertEqual(canonical_digest(ev.structuredContent), canonical_digest(events_before))
                            self.assertFalse(ev.structuredContent["complete"])
                            not_ready = await session.call_tool("diag_v1_result_read", {"run_id": rid})
                            self.assertFalse(not_ready.isError)
                            mcp_state["result_before"] = not_ready.structuredContent
                            self.assertEqual(not_ready.structuredContent["status"], "not_ready")
                            status_before_mcp = await session.call_tool("diag_v1_run_status", {"run_id": rid})
                            mcp_state["status_before"] = status_before_mcp.structuredContent
                            self.assertFalse(status_before_mcp.structuredContent["terminal"])
                            # Release barrier while SDK session is alive.
                            service.barrier_file.write_text("release\n", encoding="utf-8")

                            async def wait_terminal_mcp() -> Any:
                                for _ in range(120):
                                    st = await session.call_tool("diag_v1_run_status", {"run_id": rid})
                                    if st.structuredContent.get("terminal"):
                                        return st.structuredContent
                                    await anyio.sleep(0.05)
                                raise AssertionError("MCP wait terminal timeout")

                            mcp_state["snapshot_final"] = await wait_terminal_mcp()
                            self.assertEqual(mcp_state["snapshot_final"]["state"], "succeeded")
                            ev_full = await session.call_tool("diag_v1_events_read", {"run_id": rid, "after": "0", "limit": 64, "wait_ms": 0})
                            self.assertFalse(ev_full.isError)
                            mcp_state["events_full"] = ev_full.structuredContent
                            self.assertEqual(len(ev_full.structuredContent["items"]), 15)
                            self.assertTrue(ev_full.structuredContent["complete"])
                            ev_after3 = await session.call_tool("diag_v1_events_read", {"run_id": rid, "after": "3", "limit": 64, "wait_ms": 0})
                            mcp_state["events_after3"] = ev_after3.structuredContent
                            res = await session.call_tool("diag_v1_result_read", {"run_id": rid})
                            mcp_state["result_final"] = res.structuredContent
                            self.assertEqual(res.structuredContent["status"], "ready")
                            self.assertEqual(res.structuredContent["result"]["output_ids"], [201, 202])
                            # MCP late cancel after terminal returns existing terminal snapshot.
                            late = await session.call_tool(
                                "diag_v1_run_cancel", {"run_id": rid, "request_id": "mcp-late-cancel"}
                            )
                            self.assertFalse(late.isError)
                            mcp_state["late_cancel"] = late.structuredContent
                            self.assertEqual(late.structuredContent["state"], "succeeded")
                    # closed

                anyio.run(mcp_run)
                snapshot_final = wait_for_terminal(client, service, rid)
                self.assertEqual(snapshot_final["state"], "succeeded")
                events_http = client.get(base + f"/runs/{rid}/events", headers=service.headers(), params={"after": "0", "limit": "64", "wait_ms": "0"}).json()
                self.assertEqual(len(events_http["items"]), 15)
                events_http3 = client.get(base + f"/runs/{rid}/events", headers=service.headers(), params={"after": "3", "limit": "64", "wait_ms": "0"}).json()
                self.assertEqual([e["seq"] for e in events_http3["items"]], [str(x) for x in range(4, 16)])
                result_http = client.get(base + f"/runs/{rid}/result", headers=service.headers()).json()
                self.assertEqual(result_http["status"], "ready")
                # HTTP == MCP canonical bytes/digests and exact event/result hashes.
                self.assertEqual(canonical_digest(events_http), canonical_digest(mcp_state["events_full"]))
                self.assertEqual(canonical_digest(events_http3), canonical_digest(mcp_state["events_after3"]))
                self.assertEqual(canonical_digest(result_http), canonical_digest(mcp_state["result_final"]))
                self.assertEqual(canonical_digest(caps_http), canonical_digest(mcp_state["capabilities"]))
                self.assertEqual(mcp_state["late_cancel"]["terminal_event_seq"], snapshot_final["terminal_event_seq"])
                event_digest_http = canonical_event_digest(events_http["items"])
                event_digest_mcp = canonical_event_digest(mcp_state["events_full"]["items"])
                self.assertEqual(event_digest_http, event_digest_mcp)
                self.assertEqual(len({e["seq"] for e in events_http["items"]}), 15)
                self.assertEqual([e["seq"] for e in events_http3["items"]], [e["seq"] for e in events_http["items"] if int(e["seq"]) > 3])
                self.assertEqual(
                    canonical_event_digest(events_http3["items"]),
                    canonical_event_digest([e for e in events_http["items"] if int(e["seq"]) > 3]),
                )
                # CLI against the same service: capabilities, status, events after 3, result, watch, start.
                cli_caps = run_cli(service, "capabilities")
                self.assertEqual(cli_caps.returncode, 0, cli_caps.stderr)
                self.assertEqual(canonical_digest(json.loads(cli_caps.stdout)), canonical_digest(caps_http))
                cli_events = run_cli(service, "events", rid, "--after", "3")
                self.assertEqual(cli_events.returncode, 0, cli_events.stderr)
                cli_events_json = json.loads(cli_events.stdout)
                self.assertEqual(canonical_digest(cli_events_json), canonical_digest(events_http3))
                cli_events_watch = run_cli(service, "events", rid, "--after", "0", "--watch", "--wait-ms", "100")
                self.assertEqual(cli_events_watch.returncode, 0, cli_events_watch.stderr)
                watch_pages = [json.loads(line) for line in cli_events_watch.stdout.strip().splitlines()]
                self.assertEqual(len(watch_pages), 1)
                self.assertEqual(canonical_digest(watch_pages[0]), canonical_digest(events_http))
                cli_result = run_cli(service, "result", rid)
                self.assertEqual(cli_result.returncode, 0, cli_result.stderr)
                self.assertEqual(canonical_digest(json.loads(cli_result.stdout)), canonical_digest(result_http))
                cli_status = run_cli(service, "status", rid)
                self.assertEqual(cli_status.returncode, 0, cli_status.stderr)
                self.assertEqual(json.loads(cli_status.stdout)["state"], "succeeded")
                # CLI can start a run against the same service (barrier file now exists -> no hold).
                cli_start = run_cli(service, "start", "--request-id", "cli-parity-2")
                self.assertEqual(cli_start.returncode, 0, cli_start.stderr)
                cli_ref = json.loads(cli_start.stdout)
                self.assertEqual(cli_ref["request_id"], "cli-parity-2")
                cli_snap = wait_for_terminal(client, service, cli_ref["run_id"])
                self.assertEqual(cli_snap["state"], "succeeded")
                cli_res2 = run_cli(service, "result", cli_ref["run_id"])
                self.assertEqual(cli_res2.returncode, 0)
                self.assertEqual(json.loads(cli_res2.stdout)["result"]["output_ids"], [201, 202])
                # SSE from cursor 3 and reconnect with Last-Event-ID:3.
                with client.stream(
                    "GET",
                    base + f"/runs/{rid}/stream",
                    headers=service.headers(),
                    params={"after": "3"},
                ) as stream_resp:
                    self.assertEqual(stream_resp.status_code, 200)
                    self.assertEqual(stream_resp.headers["content-type"], "text/event-stream; charset=utf-8")
                    self.assertIn("no-store", stream_resp.headers.get("cache-control", ""))
                    self.assertEqual(stream_resp.headers.get("x-accel-buffering"), "no")
                    sse_bytes = b"".join(stream_resp.iter_bytes())
                sse_events = parse_sse_events(sse_bytes)
                self.assertEqual([e["id"] for e in sse_events], [str(x) for x in range(4, 16)])
                self.assertEqual([e["event"] for e in sse_events], [e["kind"] for e in events_http3["items"]])
                for sse_event, http_event in zip(sse_events, events_http3["items"]):
                    self.assertEqual(sse_event["data"], canonical_json_dumps(http_event))
                self.assertEqual(
                    canonical_digest([json.loads(e["data"]) for e in sse_events]),
                    canonical_digest(events_http3["items"]),
                )
                with client.stream(
                    "GET",
                    base + f"/runs/{rid}/stream",
                    headers=service.headers(**{"Last-Event-ID": "3"}),
                    params={"after": "0"},
                ) as reconnect_resp:
                    self.assertEqual(reconnect_resp.status_code, 200)
                    reconnect_bytes = b"".join(reconnect_resp.iter_bytes())
                reconnect_events = parse_sse_events(reconnect_bytes)
                self.assertEqual([e["id"] for e in reconnect_events], [str(x) for x in range(4, 16)])
                self.assertEqual(reconnect_bytes, sse_bytes)
                self.assertEqual(len([e["seq"] for e in events_http3["items"]]), len(set(e["seq"] for e in events_http3["items"])))
                # SSE full stream includes seq 1 and stops after terminal seq 15.
                with client.stream("GET", base + f"/runs/{rid}/stream", headers=service.headers()) as full_resp:
                    full_events = parse_sse_events(b"".join(full_resp.iter_bytes()))
                self.assertEqual([e["id"] for e in full_events], [str(x) for x in range(1, 16)])
                # Repeated request key same body dedups; changed body conflicts.
                dup = post_start(client, service, "parity-1")
                self.assertEqual(dup.status_code, 202)
                self.assertEqual(dup.json()["run_id"], rid)
                changed = post_start(client, service, "parity-1", deadline_ms=20_000)
                self.assertEqual(changed.status_code, 409)
                self.assertEqual(changed.json()["error"]["code"], "idempotency_conflict")
                # Save exact evidence digests for test inspection/debug.
                self.assertNotEqual(event_digest_http, "")
            finally:
                client.close()

    def test_saturation_cancel_twice_timeout_and_mcp_cancel(self) -> None:
        with temp_workdir("q4sm156-cancel-") as td, start_service(td) as service:
            client = http_client()
            try:
                base = service.base_url
                r = post_start(client, service, "sat-1")
                self.assertEqual(r.status_code, 202)
                rid = r.json()["run_id"]
                wait_for_token1(client, service, rid)
                # Saturation: one active, zero queue.
                busy = post_start(client, service, "sat-2")
                self.assertEqual(busy.status_code, 409)
                self.assertEqual(busy.json()["error"]["code"], "busy")
                self.assertEqual(busy.json()["error"]["details"]["active_run_id"], rid)
                # Same key while active still dedups, not busy.
                dup = post_start(client, service, "sat-1")
                self.assertEqual(dup.status_code, 202)
                self.assertEqual(dup.json()["run_id"], rid)
                # Cancel twice from active state, then late cancel from terminal.
                r = client.post(
                    base + f"/runs/{rid}/cancel",
                    headers=service.headers(**{"Content-Type": "application/json"}),
                    content=b'{"request_id":"cancel-1"}',
                )
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["state"], "cancelling")
                r = client.post(
                    base + f"/runs/{rid}/cancel",
                    headers=service.headers(**{"Content-Type": "application/json"}),
                    content=b'{"request_id":"cancel-2"}',
                )
                self.assertEqual(r.status_code, 200)
                self.assertIn(r.json()["state"], ("cancelling", "cancelled"))
                snap = wait_for_terminal(client, service, rid)
                self.assertEqual(snap["state"], "cancelled")
                self.assertEqual(snap["terminal_reason"], "cancelled")
                r = client.post(
                    base + f"/runs/{rid}/cancel",
                    headers=service.headers(**{"Content-Type": "application/json"}),
                    content=b'{"request_id":"cancel-late"}',
                )
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["state"], "cancelled")
                self.assertEqual(r.json()["terminal_event_seq"], snap["terminal_event_seq"])
                events = client.get(base + f"/runs/{rid}/events", headers=service.headers()).json()
                self.assertTrue(events["complete"])
                self.assertEqual(sum(1 for e in events["items"] if e["kind"] == "state" and e["payload"]["state"] == "cancelled"), 1)
                self.assertEqual(sum(1 for e in events["items"] if e["kind"] == "state" and e["payload"]["state"] == "cancelling"), 1)
                self.assertFalse(any(e["kind"] == "token" and e["payload"]["position"] == 3 for e in events["items"]))
                result = client.get(base + f"/runs/{rid}/result", headers=service.headers()).json()
                self.assertEqual(result["status"], "ready")
                self.assertEqual(result["result"]["state"], "cancelled")
                self.assertEqual(result["result"]["output_ids"], [201])
                # Timeout with small absolute deadline and held barrier (file removed).
                service.barrier_file.unlink(missing_ok=True)
                r = post_start(client, service, "timeout-1", deadline_ms=200)
                self.assertEqual(r.status_code, 202)
                rid_to = r.json()["run_id"]
                snap_to = wait_for_terminal(client, service, rid_to, timeout=5.0)
                self.assertEqual(snap_to["state"], "timed_out")
                self.assertEqual(snap_to["terminal_reason"], "deadline_exceeded")
                to_events = client.get(base + f"/runs/{rid_to}/events", headers=service.headers()).json()
                self.assertEqual(to_events["items"][-1]["kind"], "state")
                self.assertEqual(to_events["items"][-1]["payload"]["state"], "timed_out")
                self.assertTrue(any(e["kind"] == "token" and e["payload"]["position"] == 2 for e in to_events["items"]))
                result_to = client.get(base + f"/runs/{rid_to}/result", headers=service.headers()).json()
                self.assertEqual(result_to["result"]["state"], "timed_out")
                self.assertEqual(result_to["result"]["output_ids"], [201])
                late_to = client.post(
                    base + f"/runs/{rid_to}/cancel",
                    headers=service.headers(**{"Content-Type": "application/json"}),
                    content=b'{"request_id":"cancel-after-timeout"}',
                )
                self.assertEqual(late_to.status_code, 200)
                self.assertEqual(late_to.json()["state"], "timed_out")

                async def mcp_cancel_late() -> None:
                    async with stdio_client(mcp_params(service)) as (read_stream, write_stream):
                        async with ClientSession(read_stream, write_stream) as session:
                            await session.initialize()
                            res = await session.call_tool("diag_v1_run_cancel", {"run_id": rid, "request_id": "mcp-cancel-late"})
                            self.assertFalse(res.isError)
                            self.assertEqual(res.structuredContent["state"], "cancelled")
                            self.assertEqual(res.structuredContent["terminal_event_seq"], snap["terminal_event_seq"])

                anyio.run(mcp_cancel_late)
            finally:
                client.close()

    def test_retention_stale_cursor_http_mcp_cli_and_producer_overflow(self) -> None:
        with temp_workdir("q4sm156-ret-") as td:
            (td / "release").write_text("release\n", encoding="utf-8")
            with start_service(td) as service:
                client = http_client()
                try:
                    base = service.base_url
                    r = post_start(client, service, "ret-1", journal_event_limit=10)
                    rid = r.json()["run_id"]
                    wait_for_terminal(client, service, rid)
                    stale = client.get(base + f"/runs/{rid}/events", headers=service.headers(), params={"after": "0"})
                    self.assertEqual(stale.status_code, 410)
                    err = stale.json()["error"]
                    self.assertEqual(err["code"], "stale_cursor")
                    self.assertEqual(err["details"]["recovery_cursor"], "5")
                    self.assertEqual(err["details"]["low_seq"], "6")
                    self.assertEqual(err["details"]["high_seq"], "15")
                    recovered = client.get(base + f"/runs/{rid}/events", headers=service.headers(), params={"after": "5"}).json()
                    self.assertEqual([e["seq"] for e in recovered["items"]], [str(x) for x in range(6, 16)])
                    self.assertTrue(recovered["complete"])
                    self.assertEqual(recovered["dropped"]["journal_retention_dropped"], 5)
                    result = client.get(base + f"/runs/{rid}/result", headers=service.headers()).json()
                    self.assertEqual(result["result"]["output_ids"], [201, 202])
                    self.assertEqual(result["result"]["event_count"], 15)
                    cli_stale = run_cli(service, "events", rid, "--after", "0")
                    self.assertEqual(cli_stale.returncode, 1)
                    self.assertEqual(json.loads(cli_stale.stderr)["error"]["code"], "stale_cursor")
                    self.assertEqual(json.loads(cli_stale.stderr)["error"]["details"]["recovery_cursor"], "5")

                    async def mcp_stale() -> None:
                        async with stdio_client(mcp_params(service)) as (read_stream, write_stream):
                            async with ClientSession(read_stream, write_stream) as session:
                                await session.initialize()
                                res = await session.call_tool("diag_v1_events_read", {"run_id": rid, "after": "0", "limit": 64, "wait_ms": 0})
                                self.assertTrue(res.isError)
                                self.assertEqual(res.structuredContent["error"]["code"], "stale_cursor")
                                self.assertEqual(res.structuredContent["error"]["details"]["recovery_cursor"], "5")
                                ok = await session.call_tool("diag_v1_events_read", {"run_id": rid, "after": "5", "limit": 64, "wait_ms": 0})
                                self.assertFalse(ok.isError)
                                self.assertEqual(canonical_digest(ok.structuredContent), canonical_digest(recovered))

                    anyio.run(mcp_stale)
                finally:
                    client.close()
            # Producer queue overflow with deliberately small queue and test-only writer delay.
            overflow_dir = td / "overflow-service"
            overflow_dir.mkdir()
            (overflow_dir / "release").write_text("release\n", encoding="utf-8")
            with start_service(overflow_dir, writer_delay_ms=30) as overflow_service:
                oc = http_client()
                try:
                    obase = overflow_service.base_url
                    r = post_start(oc, overflow_service, "overflow-1", producer_queue_capacity=1)
                    self.assertEqual(r.status_code, 202)
                    orid = r.json()["run_id"]
                    osnap = wait_for_terminal(oc, overflow_service, orid, timeout=8.0)
                    self.assertEqual(osnap["state"], "succeeded")
                    self.assertGreater(osnap["stats"]["producer_queue_dropped"], 0)
                    self.assertEqual(osnap["stats"]["producer_queue_dropped"], osnap["stats"]["optional_detail_dropped"])
                    self.assertEqual(osnap["stats"]["control_dropped"], 0)
                    self.assertEqual(osnap["stats"]["producer_queue_capacity"], 1)
                    self.assertGreaterEqual(osnap["stats"]["peak_producer_queue_depth"], 1)
                    self.assertGreater(osnap["stats"]["memory_high_water_bytes"], 0)
                    self.assertGreaterEqual(len(osnap["loss"]["gaps"]), 1)
                    opage = oc.get(obase + f"/runs/{orid}/events", headers=overflow_service.headers()).json()
                    self.assertTrue(opage["complete"])
                    self.assertTrue(any(e["kind"] == "gap" for e in opage["items"]))
                    self.assertEqual([e["payload"]["token_id"] for e in opage["items"] if e["kind"] == "token"], [201, 202])
                    self.assertEqual(opage["items"][-1]["payload"]["state"], "succeeded")
                    oresult = oc.get(obase + f"/runs/{orid}/result", headers=overflow_service.headers()).json()
                    self.assertEqual(oresult["result"]["output_ids"], [201, 202])
                    self.assertEqual(oresult["result"]["loss"]["producer_queue_dropped"], osnap["stats"]["producer_queue_dropped"])
                    self.assertGreater(osnap["stats"]["journal_bytes"], 0)
                finally:
                    oc.close()


class RestartAuthAndStaticTests(unittest.TestCase):
    def test_restart_interrupts_unfinished_run_and_lock_prevents_second_writer(self) -> None:
        with temp_workdir("q4sm156-restart-") as td:
            runtime = td / "runtime"
            barrier = td / "release"
            cm1 = start_service(td, runtime_dir=runtime, barrier_file=barrier)
            service1 = cm1.__enter__()
            try:
                client = http_client()
                r = post_start(client, service1, "restart-1")
                rid = r.json()["run_id"]
                wait_for_token1(client, service1, rid)
                count_before = len(client.get(service1.base_url + f"/runs/{rid}/events", headers=service1.headers()).json()["items"])
                self.assertGreaterEqual(count_before, 8)
                # Second writer on same runtime dir must refuse before binding/serving.
                second = subprocess.run(
                    [
                        PYTHON,
                        "-B",
                        "-m",
                        "diagnostics.server",
                        "--runtime-dir",
                        str(runtime),
                        "--port",
                        "0",
                        "--lab-dist",
                        str(REPO_ROOT / "web" / "dist"),
                    ],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(second.returncode, 2)
                self.assertIn("already owned", second.stderr)
                old_cap = service1.capability
                rc, _stderr = stop_process(service1)
                self.assertIsNotNone(rc)
                self.assertFalse((runtime / "endpoint.json").exists())
                self.assertFalse((runtime / "operator-capability").exists())
                db = runtime / "journal.sqlite3"
                self.assertTrue(db.is_file())
                self.assertEqual(stat.S_IMODE(db.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(runtime.stat().st_mode), 0o700)
                client.close()
            finally:
                cm1.__exit__(None, None, None)

            with start_service(td, runtime_dir=runtime, barrier_file=barrier) as service2:
                client = http_client()
                try:
                    base = service2.base_url
                    old = client.get(base + "/capabilities", headers={"X-Q4SM-Diag-Capability": old_cap})
                    self.assertEqual(old.status_code, 401)
                    snap = client.get(base + f"/runs/{rid}", headers=service2.headers()).json()
                    self.assertEqual(snap["state"], "interrupted")
                    self.assertTrue(snap["terminal"])
                    self.assertEqual(snap["terminal_reason"], "service_restart")
                    events = client.get(base + f"/runs/{rid}/events", headers=service2.headers()).json()
                    self.assertTrue(events["complete"])
                    self.assertEqual(events["items"][-1]["kind"], "state")
                    self.assertEqual(events["items"][-1]["payload"]["state"], "interrupted")
                    self.assertEqual(events["items"][-1]["payload"]["reason"], "service_restart")
                    self.assertFalse(any(e["kind"] == "token" and e["payload"]["position"] == 3 for e in events["items"]))
                    result = client.get(base + f"/runs/{rid}/result", headers=service2.headers()).json()
                    self.assertEqual(result["status"], "ready")
                    self.assertEqual(result["result"]["state"], "interrupted")
                    self.assertEqual(result["result"]["output_ids"], [201])
                    # Process did not replay execution: new run gets next ID and normal fixture after new start.
                    r = post_start(client, service2, "restart-2")
                    self.assertEqual(r.status_code, 202)
                    self.assertNotEqual(r.json()["run_id"], rid)
                    barrier.write_text("release\n", encoding="utf-8")
                    snap2 = wait_for_terminal(client, service2, r.json()["run_id"])
                    self.assertEqual(snap2["state"], "succeeded")
                finally:
                    client.close()

    def test_lab_static_bootstrap_session_csrf_origin_and_csp(self) -> None:
        dist = REPO_ROOT / "web" / "dist"
        self.assertTrue((dist / "lab.html").is_file(), "run web build before backend tests")
        with temp_workdir("q4sm156-lab-") as td, start_service(td) as service:
            client = http_client()
            try:
                # Root redirects to separate lab entry.
                r = client.get(service.origin + "/")
                self.assertEqual(r.status_code, 307)
                self.assertEqual(r.headers["location"], "/lab")
                r = client.get(service.lab_url)
                self.assertEqual(r.status_code, 200)
                self.assertTrue(r.headers["content-type"].startswith("text/html"))
                csp = r.headers.get("content-security-policy", "")
                self.assertIn("connect-src 'self'", csp)
                self.assertIn("frame-ancestors 'none'", csp)
                self.assertEqual(r.headers.get("x-frame-options"), "DENY")
                self.assertNotIn("fonts.googleapis", r.text)
                self.assertNotIn("https://", r.text)
                cookies = r.headers.get_list("set-cookie")
                self.assertEqual(len(cookies), 1)
                self.assertIn("q4sm_diag_bootstrap=", cookies[0])
                self.assertIn("HttpOnly", cookies[0])
                self.assertIn("SameSite=Strict", cookies[0])
                self.assertIn("Path=/diag/v1/session", cookies[0])
                self.assertNotIn("Domain=", cookies[0])
                bootstrap = client.cookies.get("q4sm_diag_bootstrap")
                self.assertTrue(bootstrap)
                # Lab assets are served from built dist assets only.
                script_match = __import__("re").search(r'src="(/assets/[^"]+)"', r.text)
                self.assertIsNotNone(script_match)
                asset_path = script_match.group(1)
                asset = client.get(service.origin + asset_path)
                self.assertEqual(asset.status_code, 200)
                self.assertEqual(asset.headers["content-type"], "text/javascript")
                self.assertIn("content-security-policy", asset.headers)
                self.assertEqual(client.get(service.origin + "/assets/").status_code, 404)
                self.assertEqual(client.get(service.origin + "/assets/lab.js.map").status_code, 404)
                self.assertEqual(client.get(service.origin + "/assets/../lab.html").status_code, 404)
                # Foreign origin on static/API rejected, no CORS.
                for origin in ("http://evil.example", "null"):
                    rr = client.get(service.lab_url, headers={"Origin": origin})
                    self.assertEqual(rr.status_code, 403)
                    self.assertEqual(rr.json()["error"]["code"], "forbidden_origin")
                    self.assertNotIn("access-control-allow-origin", rr.headers)
                # Exchange one-use bootstrap for host-only HttpOnly session + in-memory CSRF token.
                r = client.post(
                    service.origin + "/diag/v1/session",
                    headers={"Content-Type": "application/json", "Origin": service.origin},
                    content=b"{}",
                )
                self.assertEqual(r.status_code, 200)
                session_data = r.json()
                self.assertEqual(session_data["schema_version"], "diag.v1")
                self.assertGreaterEqual(len(session_data["csrf_token"]), 24)
                self.assertEqual(session_data["expires_in_ms"], 3600000)
                set_cookies = r.headers.get_list("set-cookie")
                self.assertTrue(any("q4sm_diag_session=" in c and "HttpOnly" in c and "SameSite=Strict" in c and "Path=/diag/v1" in c and "Domain=" not in c for c in set_cookies))
                self.assertTrue(any("q4sm_diag_bootstrap=;" in c and "Max-Age=0" in c for c in set_cookies))
                self.assertIsNone(client.cookies.get("q4sm_diag_bootstrap"))
                self.assertTrue(client.cookies.get("q4sm_diag_session"))
                # Bootstrap cannot replay.
                replay = http_client()
                try:
                    replay.cookies.set("q4sm_diag_bootstrap", bootstrap)
                    rr = replay.post(service.origin + "/diag/v1/session", headers={"Content-Type": "application/json"}, content=b"{}")
                    self.assertEqual(rr.status_code, 401)
                    self.assertEqual(rr.json()["error"]["code"], "bootstrap_invalid")
                finally:
                    replay.close()
                # Session reads work; writes require CSRF header; foreign/null origin rejected even with session.
                caps = client.get(service.base_url + "/capabilities")
                self.assertEqual(caps.status_code, 200)
                body = canonical_json_bytes(
                    {
                        "request_id": "lab-session-1",
                        "source": {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"},
                        "preset": "sim_two_token_v1",
                    }
                )
                no_csrf = client.post(
                    service.base_url + "/runs",
                    headers={"Content-Type": "application/json", "Origin": service.origin},
                    content=body,
                )
                self.assertEqual(no_csrf.status_code, 403)
                self.assertEqual(no_csrf.json()["error"]["code"], "csrf_invalid")
                wrong_csrf = client.post(
                    service.base_url + "/runs",
                    headers={"Content-Type": "application/json", "Origin": service.origin, "X-Q4SM-CSRF": "wrong"},
                    content=body,
                )
                self.assertEqual(wrong_csrf.status_code, 403)
                for origin in ("http://evil.example", "null"):
                    rr = client.get(service.base_url + "/capabilities", headers={"Origin": origin})
                    self.assertEqual(rr.status_code, 403)
                    self.assertEqual(rr.json()["error"]["code"], "forbidden_origin")
                with_csrf = client.post(
                    service.base_url + "/runs",
                    headers={"Content-Type": "application/json", "Origin": service.origin, "X-Q4SM-CSRF": session_data["csrf_token"]},
                    content=body,
                )
                self.assertEqual(with_csrf.status_code, 202)
                self.assertEqual(with_csrf.json()["request_id"], "lab-session-1")
            finally:
                client.close()

    def test_mcp_invalid_arguments_and_no_process_launch_source_scan(self) -> None:
        with temp_workdir("q4sm156-mcp-neg-") as td, start_service(td) as service:
            async def scenario() -> None:
                async with stdio_client(mcp_params(service)) as (read_stream, write_stream):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        bad_extra = await session.call_tool(
                            "diag_v1_run_start",
                            {
                                "request_id": "mcp-extra",
                                "source": {"kind": "simulated"},
                                "preset": "sim_two_token_v1",
                                "extra": 1,
                            },
                        )
                        self.assertTrue(bad_extra.isError)
                        self.assertEqual(bad_extra.structuredContent["error"]["code"], "invalid_arguments")
                        self.assertEqual(bad_extra.structuredContent["error"]["request_id"], "mcp-extra")
                        bad_type = await session.call_tool(
                            "diag_v1_events_read",
                            {"run_id": "run_000000000001", "after": "0", "limit": "64"},
                        )
                        self.assertTrue(bad_type.isError)
                        self.assertEqual(bad_type.structuredContent["error"]["code"], "invalid_arguments")
                        missing = await session.call_tool("diag_v1_run_status", {})
                        self.assertTrue(missing.isError)
                        self.assertEqual(missing.structuredContent["error"]["code"], "invalid_arguments")
                        unknown = await session.call_tool("diag_v1_not_a_tool", {})
                        self.assertTrue(unknown.isError)
                        self.assertEqual(unknown.structuredContent["error"]["code"], "unknown_tool")
                        not_found = await session.call_tool("diag_v1_run_status", {"run_id": "run_0000000000ff"})
                        self.assertTrue(not_found.isError)
                        self.assertEqual(not_found.structuredContent["error"]["code"], "run_not_found")

            anyio.run(scenario)
        # Static safety scan: no process launch/GPU/model discovery in the slice service modules.
        scanned = [
            "diagnostics/app.py",
            "diagnostics/store.py",
            "diagnostics/simulator.py",
            "diagnostics/client.py",
            "diagnostics/mcp_server.py",
            "diagnostics/cli.py",
            "diagnostics/auth.py",
            "diagnostics/queues.py",
            "diagnostics/registry.py",
        ]
        import re as _re

        forbidden_patterns = [
            r"^\s*(?:import|from)\s+subprocess\b",
            r"\bsubprocess\.",
            r"\bPopen\(",
            r"\bos\.system\(",
            r"^\s*(?:import|from)\s+ctypes\b",
            r"^\s*(?:import|from)\s+torch\b",
            r"\bcreate_connection\(",
        ]
        for rel in scanned:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            for pattern in forbidden_patterns:
                self.assertIsNone(_re.search(pattern, text, flags=_re.MULTILINE), f"{rel} matches {pattern}")
        server_text = (REPO_ROOT / "diagnostics/server.py").read_text(encoding="utf-8")
        self.assertIn('"127.0.0.1"', server_text)
        self.assertNotIn("0.0.0.0", server_text)
        self.assertNotIn('"::"', server_text)
        self.assertNotRegex(server_text, r"^\s*(?:import|from)\s+subprocess\b")
        self.assertNotIn("Popen", server_text)


if __name__ == "__main__":
    unittest.main()
