"""Collect real HTTP/MCP-SDK/CLI/SSE transcripts and parity evidence for Q4SM-156.

Run with the recorded interpreter from the repository root:
  python -B -m diagnostics.tests.slice.collect_evidence --evidence-dir <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import anyio
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from diagnostics import models as m
from diagnostics import registry
from diagnostics.jsonutil import canonical_json_bytes, canonical_json_dumps
from diagnostics.queues import BoundedSubscriber
from diagnostics.tests.slice.support import (
    PYTHON,
    REPO_ROOT,
    RunningService,
    canonical_digest,
    canonical_event_digest,
    http_client,
    mcp_params,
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


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def process_rss(pid: int) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith(("VmRSS:", "VmHWM:", "RssAnon:", "RssFile:")):
                key, val = line.split(":", 1)
                out[key] = int(val.strip().split()[0]) * 1024
    except Exception:
        pass
    return out


def parse_sse(raw: bytes) -> list[dict[str, str]]:
    text = raw.decode("utf-8")
    blocks = [b for b in text.split("\n\n") if b.strip() and not b.startswith(":")]
    items: list[dict[str, str]] = []
    for block in blocks:
        item: dict[str, str] = {}
        for line in block.split("\n"):
            if ": " in line:
                k, v = line.split(": ", 1)
                item[k] = v
        items.append(item)
    return items


def call_record(name: str, arguments: dict[str, Any], result: Any) -> dict[str, Any]:
    structured = result.structuredContent
    return {
        "tool": name,
        "arguments": arguments,
        "isError": result.isError,
        "structuredContent": structured,
        "content": [getattr(c, "text", None) for c in result.content],
    }


def collect_mcp(service: RunningService, http_client_obj: Any) -> tuple[dict[str, Any], str, dict[str, Any]]:
    transcript: dict[str, Any] = {
        "protocol": "Model Context Protocol",
        "transport": "stdio",
        "sdk": "mcp 1.30.0",
        "server_module": "diagnostics.mcp_server",
        "calls": [],
    }
    out: dict[str, Any] = {}

    async def scenario() -> None:
        async with stdio_client(mcp_params(service)) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                init = await session.initialize()
                transcript["initialize"] = init.model_dump(mode="json", by_alias=True)
                listed = await session.list_tools()
                transcript["tools_list"] = [t.model_dump(mode="json", by_alias=True, exclude_none=False) for t in listed.tools]
                cap_args: dict[str, Any] = {}
                cap = await session.call_tool("diag_v1_capabilities", cap_args)
                transcript["calls"].append(call_record("diag_v1_capabilities", cap_args, cap))
                assert not cap.isError and cap.structuredContent is not None
                out["capabilities"] = cap.structuredContent

                start_args = {
                    "request_id": "ev-mcp-start",
                    "source": {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"},
                    "preset": "sim_two_token_v1",
                }
                started = await session.call_tool("diag_v1_run_start", start_args)
                transcript["calls"].append(call_record("diag_v1_run_start", start_args, started))
                assert not started.isError and started.structuredContent is not None
                rid = started.structuredContent["run_id"]
                out["run_id"] = rid

                ev_args = {"run_id": rid, "after": "0", "limit": 64, "wait_ms": 100}
                ev_before = await session.call_tool("diag_v1_events_read", ev_args)
                transcript["calls"].append(call_record("diag_v1_events_read", ev_args, ev_before))
                assert ev_before.structuredContent is not None
                before_page = ev_before.structuredContent
                assert not before_page["complete"]
                assert any(e["kind"] == "token" and e["payload"]["position"] == 2 for e in before_page["items"])
                out["events_before"] = before_page

                res_args = {"run_id": rid}
                res_before = await session.call_tool("diag_v1_result_read", res_args)
                transcript["calls"].append(call_record("diag_v1_result_read", res_args, res_before))
                assert res_before.structuredContent is not None and res_before.structuredContent["status"] == "not_ready"
                out["result_before"] = res_before.structuredContent

                status_before = await session.call_tool("diag_v1_run_status", res_args)
                transcript["calls"].append(call_record("diag_v1_run_status", res_args, status_before))
                assert status_before.structuredContent is not None and not status_before.structuredContent["terminal"]
                out["status_before"] = status_before.structuredContent
                # Real HTTP client also sees token 1 and non-terminal state while the barrier holds.
                http_before = http_client_obj.get(
                    service.base_url + f"/runs/{rid}/events",
                    headers=service.headers(),
                    params={"after": "0", "limit": "64", "wait_ms": "0"},
                )
                assert http_before.status_code == 200
                out["events_before_http"] = http_before.json()
                assert not out["events_before_http"]["complete"]
                assert any(e["kind"] == "token" and e["payload"]["position"] == 2 for e in out["events_before_http"]["items"])
                out["capabilities_http"] = http_client_obj.get(
                    service.base_url + "/capabilities", headers=service.headers()
                ).json()

                # Release test-only barrier while the real SDK session is blocked.
                service.barrier_file.write_text("release\n", encoding="utf-8")
                polls = 0
                final_snap: dict[str, Any] | None = None
                while polls < 120:
                    polls += 1
                    st = await session.call_tool("diag_v1_run_status", res_args)
                    if st.structuredContent and st.structuredContent.get("terminal"):
                        final_snap = st.structuredContent
                        break
                    await anyio.sleep(0.05)
                assert final_snap is not None and final_snap["state"] == "succeeded"
                transcript["calls"].append(
                    {"tool": "diag_v1_run_status", "arguments": res_args, "polls_until_terminal": polls, "isError": False, "structuredContent": final_snap}
                )
                out["snapshot_final"] = final_snap

                ev3_args = {"run_id": rid, "after": "3", "limit": 64, "wait_ms": 0}
                ev3 = await session.call_tool("diag_v1_events_read", ev3_args)
                transcript["calls"].append(call_record("diag_v1_events_read", ev3_args, ev3))
                assert ev3.structuredContent is not None
                out["events_after3"] = ev3.structuredContent

                evfull_args = {"run_id": rid, "after": "0", "limit": 64, "wait_ms": 0}
                evfull = await session.call_tool("diag_v1_events_read", evfull_args)
                transcript["calls"].append(call_record("diag_v1_events_read", evfull_args, evfull))
                assert evfull.structuredContent is not None and len(evfull.structuredContent["items"]) == 15
                out["events_full"] = evfull.structuredContent

                res_final = await session.call_tool("diag_v1_result_read", res_args)
                transcript["calls"].append(call_record("diag_v1_result_read", res_args, res_final))
                assert res_final.structuredContent is not None and res_final.structuredContent["status"] == "ready"
                out["result_final"] = res_final.structuredContent

                cancel_args = {"run_id": rid, "request_id": "ev-mcp-late-cancel"}
                cancel_res = await session.call_tool("diag_v1_run_cancel", cancel_args)
                transcript["calls"].append(call_record("diag_v1_run_cancel", cancel_args, cancel_res))
                assert cancel_res.structuredContent is not None and cancel_res.structuredContent["state"] == "succeeded"
                out["late_cancel"] = cancel_res.structuredContent

                engine_args = {
                    "request_id": "ev-mcp-engine",
                    "source": {"kind": "engine", "engine": "iq_stdio"},
                    "preset": "sim_two_token_v1",
                }
                engine = await session.call_tool("diag_v1_run_start", engine_args)
                transcript["calls"].append(call_record("diag_v1_run_start", engine_args, engine))
                assert engine.isError and engine.structuredContent is not None
                out["engine_denied"] = engine.structuredContent

                bad_args = {"run_id": rid, "after": "0", "limit": "64", "extra": True}
                bad = await session.call_tool("diag_v1_events_read", bad_args)
                transcript["calls"].append(call_record("diag_v1_events_read", bad_args, bad))
                assert bad.isError and bad.structuredContent is not None
                out["invalid_arguments"] = bad.structuredContent

                unknown = await session.call_tool("diag_v1_not_a_tool", {})
                transcript["calls"].append(call_record("diag_v1_not_a_tool", {}, unknown))
                assert unknown.isError and unknown.structuredContent is not None
                out["unknown_tool"] = unknown.structuredContent

    anyio.run(scenario)
    return transcript, out["run_id"], out


def collect(evidence_dir: Path) -> None:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    with temp_workdir("q4sm156-evidence-") as td:
        with start_service(td) as service:
            client = http_client()
            try:
                # 1. Real MCP SDK run with barrier: observe token1 before terminal, then complete.
                transcript, rid, mcp_out = collect_mcp(service, client)
                write_json(evidence_dir / "mcp-transcript.json", transcript)

                caps_http = mcp_out["capabilities_http"]
                snapshot_http = wait_for_terminal(client, service, rid)
                events_full_http = client.get(
                    service.base_url + f"/runs/{rid}/events",
                    headers=service.headers(),
                    params={"after": "0", "limit": "64", "wait_ms": "0"},
                ).json()
                events3_http = client.get(
                    service.base_url + f"/runs/{rid}/events",
                    headers=service.headers(),
                    params={"after": "3", "limit": "64", "wait_ms": "0"},
                ).json()
                result_http = client.get(service.base_url + f"/runs/{rid}/result", headers=service.headers()).json()

                # CLI on the same run and same service.
                cli_outputs: dict[str, Any] = {}
                for key, args in {
                    "capabilities": ["capabilities"],
                    "events_after3": ["events", rid, "--after", "3"],
                    "events_full": ["events", rid, "--after", "0"],
                    "events_watch": ["events", rid, "--after", "0", "--watch", "--wait-ms", "100"],
                    "result": ["result", rid],
                    "status": ["status", rid],
                }.items():
                    proc = run_cli(service, *args)
                    assert proc.returncode == 0, (key, proc.stderr)
                    parsed = json.loads(proc.stdout.strip().splitlines()[0])
                    cli_outputs[key] = {"args": args, "returncode": proc.returncode, "stdout_sha256": hashlib.sha256(proc.stdout.encode()).hexdigest(), "parsed": parsed}
                write_json(evidence_dir / "cli-transcript.json", cli_outputs)

                # SSE raw bytes from cursor 3 and Last-Event-ID:3 reconnect.
                with client.stream(
                    "GET",
                    service.base_url + f"/runs/{rid}/stream",
                    headers=service.headers(),
                    params={"after": "3"},
                ) as resp:
                    assert resp.status_code == 200
                    sse_headers = {k: v for k, v in resp.headers.items() if k.lower() in ("content-type", "cache-control", "x-accel-buffering", "connection")}
                    sse_bytes = b"".join(resp.iter_bytes())
                sse_events = parse_sse(sse_bytes)
                (evidence_dir / "sse-bytes.txt").write_bytes(sse_bytes)
                with client.stream(
                    "GET",
                    service.base_url + f"/runs/{rid}/stream",
                    headers=service.headers(**{"Last-Event-ID": "3"}),
                    params={"after": "0"},
                ) as reconnect:
                    assert reconnect.status_code == 200
                    reconnect_bytes = b"".join(reconnect.iter_bytes())
                (evidence_dir / "sse-reconnect-bytes.txt").write_bytes(reconnect_bytes)
                assert reconnect_bytes == sse_bytes
                sse_event_digest = canonical_digest([json.loads(e["data"]) for e in sse_events])

                parity = {
                    "schema_version": "diag.v1",
                    "schema_digest": caps_http["schema_digest"],
                    "fixture_sha256": caps_http["fixture"]["fixture_sha256"],
                    "run_id": rid,
                    "canonical_json_policy": "sorted keys, compact separators, UTF-8, no NaN",
                    "capabilities": {
                        "http": canonical_digest(caps_http),
                        "mcp": canonical_digest(mcp_out["capabilities"]),
                        "cli": canonical_digest(cli_outputs["capabilities"]["parsed"]),
                        "equal": canonical_digest(caps_http) == canonical_digest(mcp_out["capabilities"]) == canonical_digest(cli_outputs["capabilities"]["parsed"]),
                    },
                    "events_before_terminal": {
                        "http": canonical_digest(mcp_out["events_before_http"]),
                        "mcp": canonical_digest(mcp_out["events_before"]),
                        "equal": canonical_digest(mcp_out["events_before_http"]) == canonical_digest(mcp_out["events_before"]),
                        "token1_visible": True,
                        "http_complete": mcp_out["events_before_http"]["complete"],
                        "mcp_complete": mcp_out["events_before"]["complete"],
                    },
                    "events_after3": {
                        "http": canonical_digest(events3_http),
                        "mcp": canonical_digest(mcp_out["events_after3"]),
                        "cli": canonical_digest(cli_outputs["events_after3"]["parsed"]),
                        "equal": canonical_digest(events3_http) == canonical_digest(mcp_out["events_after3"]) == canonical_digest(cli_outputs["events_after3"]["parsed"]),
                        "ids": [e["seq"] for e in events3_http["items"]],
                    },
                    "events_full": {
                        "http": canonical_digest(events_full_http),
                        "mcp": canonical_digest(mcp_out["events_full"]),
                        "cli": canonical_digest(cli_outputs["events_full"]["parsed"]),
                        "cli_watch": canonical_digest(cli_outputs["events_watch"]["parsed"]),
                        "equal": canonical_digest(events_full_http) == canonical_digest(mcp_out["events_full"]) == canonical_digest(cli_outputs["events_full"]["parsed"]) == canonical_digest(cli_outputs["events_watch"]["parsed"]),
                        "count": len(events_full_http["items"]),
                    },
                    "event_bytes_digest": {
                        "http": canonical_event_digest(events_full_http["items"]),
                        "mcp": canonical_event_digest(mcp_out["events_full"]["items"]),
                        "cli": canonical_event_digest(cli_outputs["events_full"]["parsed"]["items"]),
                        "equal": canonical_event_digest(events_full_http["items"]) == canonical_event_digest(mcp_out["events_full"]["items"]) == canonical_event_digest(cli_outputs["events_full"]["parsed"]["items"]),
                    },
                    "result": {
                        "http": canonical_digest(result_http),
                        "mcp": canonical_digest(mcp_out["result_final"]),
                        "cli": canonical_digest(cli_outputs["result"]["parsed"]),
                        "equal": canonical_digest(result_http) == canonical_digest(mcp_out["result_final"]) == canonical_digest(cli_outputs["result"]["parsed"]),
                        "output_ids": result_http["result"]["output_ids"],
                    },
                    "status": {
                        "http_state": snapshot_http["state"],
                        "mcp_state": mcp_out["snapshot_final"]["state"],
                        "cli_state": cli_outputs["status"]["parsed"]["state"],
                    },
                    "late_cancel": {
                        "state": mcp_out["late_cancel"]["state"],
                        "terminal_event_seq": mcp_out["late_cancel"]["terminal_event_seq"],
                    },
                    "sse": {
                        "after": 3,
                        "headers": sse_headers,
                        "bytes_length": len(sse_bytes),
                        "bytes_sha256": hashlib.sha256(sse_bytes).hexdigest(),
                        "event_ids": [e.get("id") for e in sse_events],
                        "event_kinds": [e.get("event") for e in sse_events],
                        "event_data_digest": sse_event_digest,
                        "matches_http_events_after3": sse_event_digest == canonical_digest(events3_http["items"]),
                        "last_event_id_reconnect_3_equal": reconnect_bytes == sse_bytes,
                    },
                    "ui": {
                        "entry": "/lab",
                        "verified_by": "diagnostics/tests/slice/collect_browser_evidence.py + web/tests/diagnostics/lab_cdp.mjs",
                        "screenshot_files": ["ui-desktop.png", "ui-mobile.png"],
                    },
                }
                write_json(evidence_dir / "parity-matrix.json", parity)

                # Negative cases through real HTTP/MCP/CLI/stale/busy/cancel/timeout.
                negative: list[dict[str, Any]] = []
                neg_cases: list[tuple[str, str, int, str]] = []
                base = service.base_url
                neg_cases.append(("missing_auth", "GET", (client.get(base + "/capabilities")).status_code, "unauthenticated"))
                neg_cases.append(("invalid_capability", "GET", (client.get(base + "/capabilities", headers={"X-Q4SM-Diag-Capability": "wrong"})).status_code, "invalid_capability"))
                neg_cases.append(("invalid_host", "GET", (client.get(base + "/capabilities", headers=service.headers(**{"Host": "evil.example"}))).status_code, "invalid_host"))
                for origin in ("http://evil.example", "null"):
                    r = client.get(base + "/capabilities", headers=service.headers(Origin=origin))
                    neg_cases.append((f"origin_{origin}", "GET", r.status_code, "forbidden_origin"))
                body = canonical_json_bytes({"request_id": "ev-neg", "source": {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"}, "preset": "sim_two_token_v1"})
                r = client.post(base + "/runs", headers=service.headers(**{"Content-Type": "text/plain"}), content=body)
                neg_cases.append(("wrong_content_type", "POST", r.status_code, "unsupported_media_type"))
                r = client.post(base + "/runs", headers=service.headers(**{"Content-Type": "application/json"}), content=b'{"request_id":"a","request_id":"b","source":{"kind":"simulated"},"preset":"sim_two_token_v1"}')
                neg_cases.append(("duplicate_json_key", "POST", r.status_code, "invalid_json"))
                r = client.post(base + "/runs", headers=service.headers(**{"Content-Type": "application/json"}), content=b'{"request_id":"nf","source":{"kind":"simulated"},"preset":"sim_two_token_v1","limits":{"deadline_ms":NaN}}')
                neg_cases.append(("nonfinite_json", "POST", r.status_code, "invalid_json"))
                r = client.post(base + "/runs", headers=service.headers(**{"Content-Type": "application/json"}), content=b'{"request_id":"x","source":{"kind":"simulated"},"preset":"sim_two_token_v1","extra":1}')
                neg_cases.append(("extra_field", "POST", r.status_code, "invalid_request"))
                r = client.post(base + "/runs", headers=service.headers(**{"Content-Type": "application/json"}), content=b'{"request_id":"x","source":{"kind":"simulated"},"preset":"sim_two_token_v1","limits":{"deadline_ms":"100"}}')
                neg_cases.append(("coercion_rejected", "POST", r.status_code, "invalid_request"))
                r = client.post(base + "/runs", headers=service.headers(**{"Content-Type": "application/json"}), content=b" " * 20000)
                neg_cases.append(("oversized_body", "POST", r.status_code, "payload_too_large"))
                time.sleep(0.15)
                r = client.post(
                    base + "/runs",
                    headers=service.headers(**{"Content-Type": "application/json"}),
                    content=canonical_json_bytes({"request_id": "ev-neg-engine", "source": {"kind": "engine", "engine": "iq_stdio"}, "preset": "sim_two_token_v1"}),
                )
                neg_cases.append(("engine_start_http", "POST", r.status_code, "engine_start_denied"))
                cli_engine = run_cli(service, "start", "--request-id", "ev-cli-engine", "--source-kind", "engine", "--engine", "iq_stdio")
                negative.append(
                    {
                        "case": "engine_start_cli",
                        "transport": "cli",
                        "expected": "exit 1 engine_start_denied",
                        "exit_code": cli_engine.returncode,
                        "error": json.loads(cli_engine.stderr),
                    }
                )
                negative.append({"case": "engine_start_mcp", "transport": "mcp", "expected": "isError engine_start_denied", "result": mcp_out["engine_denied"]})
                negative.append({"case": "invalid_mcp_arguments", "transport": "mcp", "expected": "isError invalid_arguments", "result": mcp_out["invalid_arguments"]})
                negative.append({"case": "unknown_mcp_tool", "transport": "mcp", "expected": "isError unknown_tool", "result": mcp_out["unknown_tool"]})
                for name, method, status, expected_code in neg_cases:
                    if name == "engine_start_http":
                        # already have response above; capture body
                        actual_code = r.json()["error"]["code"]
                    else:
                        # Re-run or use captured? We didn't keep response bodies; run again for exact case.
                        if name == "missing_auth":
                            rr = client.get(base + "/capabilities")
                        elif name == "invalid_capability":
                            rr = client.get(base + "/capabilities", headers={"X-Q4SM-Diag-Capability": "wrong"})
                        elif name == "invalid_host":
                            rr = client.get(base + "/capabilities", headers=service.headers(**{"Host": "evil.example"}))
                        elif name.startswith("origin_"):
                            origin_val = name[len("origin_"):]
                            rr = client.get(base + "/capabilities", headers=service.headers(Origin=origin_val))
                        elif name == "wrong_content_type":
                            rr = client.post(base + "/runs", headers=service.headers(**{"Content-Type": "text/plain"}), content=body)
                        elif name == "duplicate_json_key":
                            rr = client.post(base + "/runs", headers=service.headers(**{"Content-Type": "application/json"}), content=b'{"request_id":"a","request_id":"b","source":{"kind":"simulated"},"preset":"sim_two_token_v1"}')
                        elif name == "nonfinite_json":
                            rr = client.post(base + "/runs", headers=service.headers(**{"Content-Type": "application/json"}), content=b'{"request_id":"nf","source":{"kind":"simulated"},"preset":"sim_two_token_v1","limits":{"deadline_ms":NaN}}')
                        elif name == "extra_field":
                            rr = client.post(base + "/runs", headers=service.headers(**{"Content-Type": "application/json"}), content=b'{"request_id":"x","source":{"kind":"simulated"},"preset":"sim_two_token_v1","extra":1}')
                        elif name == "coercion_rejected":
                            rr = client.post(base + "/runs", headers=service.headers(**{"Content-Type": "application/json"}), content=b'{"request_id":"x","source":{"kind":"simulated"},"preset":"sim_two_token_v1","limits":{"deadline_ms":"100"}}')
                        elif name == "oversized_body":
                            rr = client.post(base + "/runs", headers=service.headers(**{"Content-Type": "application/json"}), content=b" " * 20000)
                        else:
                            raise AssertionError(name)
                        actual_code = rr.json()["error"]["code"]
                    assert status == (403 if name == "engine_start_http" else status) and actual_code == expected_code, (name, status, actual_code)
                    negative.append({"case": name, "transport": "http", "status": status, "expected_code": expected_code, "actual_code": actual_code})

                # Retention/stale cursor run on the same service (barrier file exists now).
                ret_start = post_start(client, service, "ev-retention-1", journal_event_limit=10)
                assert ret_start.status_code == 202
                ret_id = ret_start.json()["run_id"]
                wait_for_terminal(client, service, ret_id)
                stale = client.get(base + f"/runs/{ret_id}/events", headers=service.headers(), params={"after": "0"})
                assert stale.status_code == 410 and stale.json()["error"]["code"] == "stale_cursor"
                negative.append(
                    {
                        "case": "stale_cursor_http",
                        "transport": "http",
                        "status": stale.status_code,
                        "expected_code": "stale_cursor",
                        "actual_code": stale.json()["error"]["code"],
                        "details": stale.json()["error"]["details"],
                    }
                )
                stale_cli = run_cli(service, "events", ret_id, "--after", "0")
                negative.append(
                    {
                        "case": "stale_cursor_cli",
                        "transport": "cli",
                        "exit_code": stale_cli.returncode,
                        "stderr": json.loads(stale_cli.stderr),
                    }
                )
                # Idempotency conflict run: barrier file exists so run completes quickly.
                dup1 = post_start(client, service, "ev-idem-1")
                dup2 = post_start(client, service, "ev-idem-1")
                conflict = post_start(client, service, "ev-idem-1", deadline_ms=20_000)
                assert dup1.json()["run_id"] == dup2.json()["run_id"]
                assert conflict.status_code == 409 and conflict.json()["error"]["code"] == "idempotency_conflict"
                negative.append(
                    {
                        "case": "idempotency_duplicate_and_conflict",
                        "transport": "http",
                        "duplicate_run_id": dup1.json()["run_id"],
                        "duplicate_same_run": dup1.json()["run_id"] == dup2.json()["run_id"],
                        "conflict_status": conflict.status_code,
                        "conflict_code": conflict.json()["error"]["code"],
                    }
                )
                # Saturation + cancel twice + timeout using held barrier.
                service.barrier_file.unlink(missing_ok=True)
                busy1 = post_start(client, service, "ev-busy-1")
                wait_for_token1(client, service, busy1.json()["run_id"])
                busy2 = post_start(client, service, "ev-busy-2")
                assert busy2.status_code == 409 and busy2.json()["error"]["code"] == "busy"
                c1 = client.post(base + f"/runs/{busy1.json()['run_id']}/cancel", headers=service.headers(**{"Content-Type": "application/json"}), content=b'{"request_id":"ev-cancel-1"}')
                c2 = client.post(base + f"/runs/{busy1.json()['run_id']}/cancel", headers=service.headers(**{"Content-Type": "application/json"}), content=b'{"request_id":"ev-cancel-2"}')
                busy_snap = wait_for_terminal(client, service, busy1.json()["run_id"])
                c3 = client.post(base + f"/runs/{busy1.json()['run_id']}/cancel", headers=service.headers(**{"Content-Type": "application/json"}), content=b'{"request_id":"ev-cancel-late"}')
                busy_result = client.get(base + f"/runs/{busy1.json()['run_id']}/result", headers=service.headers()).json()
                negative.append(
                    {
                        "case": "busy_and_cancel_twice",
                        "transport": "http",
                        "busy_status": busy2.status_code,
                        "busy_code": busy2.json()["error"]["code"],
                        "cancel1_state": c1.json()["state"],
                        "cancel2_state": c2.json()["state"],
                        "terminal_state": busy_snap["state"],
                        "late_cancel_state": c3.json()["state"],
                        "terminal_event_seq": busy_snap["terminal_event_seq"],
                        "partial_output_ids": busy_result["result"]["output_ids"],
                    }
                )
                timeout_start = post_start(client, service, "ev-timeout-1", deadline_ms=200)
                timeout_snap = wait_for_terminal(client, service, timeout_start.json()["run_id"])
                timeout_result = client.get(base + f"/runs/{timeout_start.json()['run_id']}/result", headers=service.headers()).json()
                negative.append(
                    {
                        "case": "timeout_absolute_deadline",
                        "transport": "http",
                        "terminal_state": timeout_snap["state"],
                        "terminal_reason": timeout_snap["terminal_reason"],
                        "partial_output_ids": timeout_result["result"]["output_ids"],
                    }
                )
                write_json(evidence_dir / "negative-cases.json", {"cases": negative})

                # Memory/queue/retention/overflow evidence.
                overflow_dir = td / "overflow-evidence"
                overflow_dir.mkdir()
                (overflow_dir / "release").write_text("release\n", encoding="utf-8")
                with start_service(overflow_dir, writer_delay_ms=30) as overflow_service:
                    oc = http_client()
                    try:
                        rss_before = process_rss(overflow_service.process.pid)
                        ov_start = post_start(oc, overflow_service, "ev-overflow-1", producer_queue_capacity=1)
                        assert ov_start.status_code == 202
                        ov_id = ov_start.json()["run_id"]
                        ov_snap = wait_for_terminal(oc, overflow_service, ov_id, timeout=8.0)
                        ov_events = oc.get(overflow_service.base_url + f"/runs/{ov_id}/events", headers=overflow_service.headers()).json()
                        ov_result = oc.get(overflow_service.base_url + f"/runs/{ov_id}/result", headers=overflow_service.headers()).json()
                        ov_rss_after = process_rss(overflow_service.process.pid)
                    finally:
                        oc.close()
                slow = BoundedSubscriber(capacity=1)
                slow_offer1 = slow.offer("event-1")
                slow_offer2 = slow.offer("event-2")
                stalled = BoundedSubscriber(capacity=4)
                stalled.mark_stall_disconnect()
                memory = {
                    "service_pid": service.process.pid,
                    "normal_run": {
                        "run_id": rid,
                        "stats": snapshot_http["stats"],
                        "loss": snapshot_http["loss"],
                        "process_rss_bytes": process_rss(service.process.pid),
                    },
                    "retention_run": {
                        "run_id": ret_id,
                        "snapshot": client.get(base + f"/runs/{ret_id}", headers=service.headers()).json(),
                        "stale_error": stale.json()["error"],
                    },
                    "producer_overflow_run": {
                        "run_id": ov_id,
                        "service_pid": overflow_service.process.pid,
                        "stats": ov_snap["stats"],
                        "loss": ov_snap["loss"],
                        "result_loss": ov_result["result"]["loss"],
                        "gap_events": [e for e in ov_events["items"] if e["kind"] == "gap"],
                        "token_ids": [e["payload"]["token_id"] for e in ov_events["items"] if e["kind"] == "token"],
                        "terminal_state": ov_snap["state"],
                        "process_rss_before": rss_before,
                        "process_rss_after": ov_rss_after,
                    },
                    "slow_subscriber_simulation": {
                        "model": "diagnostics.queues.BoundedSubscriber",
                        "capacity": slow.capacity,
                        "first_offer": slow_offer1,
                        "second_offer": slow_offer2,
                        "peak_depth": slow.peak_depth,
                        "overflow_disconnects": slow.overflow_disconnects,
                        "records_dropped": slow.records_dropped,
                        "stall_capacity": stalled.capacity,
                        "stall_disconnects": stalled.stall_disconnects,
                        "note": "Slow subscriber overflow/stall counters are separate from run journal loss; see diagnostics/tests/slice/test_units.py for snapshot recording.",
                    },
                }
                write_json(evidence_dir / "memory-queues.json", memory)
            finally:
                client.close()

        # Offline service failures (after main service stopped cleanly).
        stop_process(service)
        offline_cli = run_cli_offline(service.runtime_dir, "capabilities")
        offline: dict[str, Any] = {
            "endpoint_removed": not (service.runtime_dir / "endpoint.json").exists(),
            "capability_removed": not (service.runtime_dir / "operator-capability").exists(),
            "cli": {"returncode": offline_cli.returncode, "stderr": json.loads(offline_cli.stderr)},
        }

        async def offline_mcp() -> dict[str, Any]:
            async with stdio_client(mcp_params(service)) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                    cap = await session.call_tool("diag_v1_capabilities", {})
                    return {"tools_count": len(listed.tools), "isError": cap.isError, "error": cap.structuredContent}

        offline["mcp"] = anyio.run(offline_mcp)
        write_json(evidence_dir / "offline-failures.json", offline)

        # Process cleanup check.
        leftover = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
            except Exception:
                continue
            if "diagnostics.server" in cmd and str(td) in cmd:
                leftover.append({"pid": int(entry.name), "cmd": cmd})
        cleanup = {
            "workdir": str(td),
            "service_pid_stopped": service.process.pid,
            "service_endpoint_removed": not (service.runtime_dir / "endpoint.json").exists(),
            "mcp_child_servers_left": leftover,
            "listen_port_after_stop": service.port,
        }
        write_json(evidence_dir / "process-cleanup.json", cleanup)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    args = parser.parse_args()
    collect(Path(args.evidence_dir))
    print("EVIDENCE_COLLECTED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
