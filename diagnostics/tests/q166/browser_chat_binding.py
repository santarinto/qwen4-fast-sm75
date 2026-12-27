"""Q4SM-166 browser + actual SDK MCP live causality orchestration."""
from __future__ import annotations

import anyio
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import stdio_client

from diagnostics.tests.harness.support import (
    PREVIEW_PORTS,
    free_loopback_port,
    node_binary,
    start_chrome,
    stop_chrome,
)
from diagnostics.tests.q166.support import (
    chat_arm_body,
    chat_payload,
    chat_start_body,
    start_chat_fixture,
)
from diagnostics.tests.q166.test_chat_binding import mcp_params
from diagnostics.tests.slice.support import (
    REPO_ROOT,
    canonical_digest,
    fake_iq_processes,
    temp_workdir,
    wait_until,
)

EXPECTED_TOOLS = [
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
]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


async def _wait_json(path: Path, timeout: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                await anyio.sleep(0.02)
                continue
        await anyio.sleep(0.05)
    raise AssertionError(f"timeout waiting for sync file {path.name}")


def _redact_value(value: Any, *, message_content: bool = False) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key == "arm_handle":
                out[key] = "<redacted-arm>"
            elif message_content and key == "content" and isinstance(item, str):
                out[key] = "<redacted-prompt>"
            else:
                out[key] = _redact_value(item, message_content=message_content)
        return out
    if isinstance(value, list):
        return [_redact_value(item, message_content=message_content) for item in value]
    return value


def _redact_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    return _redact_value(arguments, message_content=True)


def _call_record(tool: str, arguments: dict[str, Any], result: Any) -> dict[str, Any]:
    return {
        "tool": tool,
        "arguments": _redact_arguments(arguments),
        "isError": result.isError,
        "structuredContent": _redact_value(result.structuredContent),
    }


def run_chat_binding_browser(evidence_dir: Path | None = None) -> dict[str, Any]:
    debug_port = free_loopback_port(PREVIEW_PORTS)
    with temp_workdir("q166-browser-") as td:
        request_log = td / "requests.jsonl"
        sync_dir = td / "sync"
        profile = td / "chrome-profile"
        desktop = (evidence_dir / "chat-desktop.png") if evidence_dir else (td / "chat-desktop.png")
        mobile = (evidence_dir / "chat-mobile-390.png") if evidence_dir else (td / "chat-mobile-390.png")
        network_out = (evidence_dir / "network-redacted.json") if evidence_dir else (td / "network-redacted.json")
        captures_out = (evidence_dir / "browser-run-bodies.json") if evidence_dir else (td / "browser-run-bodies.json")
        if evidence_dir:
            evidence_dir.mkdir(parents=True, exist_ok=True)
        transcript: dict[str, Any] = {"calls": [], "reverse": {}}
        with start_chat_fixture(
            td,
            iq_fake_mode="barrier",
            request_log=request_log,
        ) as fixture:
            if fixture.port in PREVIEW_PORTS:
                raise AssertionError("chat fixture reused a preview port")
            chrome = start_chrome(profile, debug_port)
            node_proc: subprocess.Popen[str] | None = None
            node_stdout = ""
            node_stderr = ""
            try:
                node_proc = subprocess.Popen(
                    [
                        node_binary(),
                        str(REPO_ROOT / "web/tests/diagnostics/chat_binding_cdp.mjs"),
                        "--cdp-port",
                        str(debug_port),
                        "--url",
                        fixture.origin + "/",
                        "--barrier-file",
                        str(fixture.runtime_dir / "iq-test-barrier"),
                        "--sync-dir",
                        str(sync_dir),
                        "--request-log",
                        str(request_log),
                        "--network-out",
                        str(network_out),
                        "--captures-out",
                        str(captures_out),
                        "--screenshot-desktop",
                        str(desktop),
                        "--screenshot-mobile",
                        str(mobile),
                        "--chat-token",
                        fixture.chat_token,
                    ],
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )

                async def mcp_flow() -> None:
                    async with stdio_client(mcp_params(fixture)) as (read_stream, write_stream):
                        async with ClientSession(read_stream, write_stream) as session:
                            init = await session.initialize()
                            transcript["initialize"] = init.model_dump(mode="json", by_alias=True)
                            listed = await session.list_tools()
                            transcript["tools"] = [t.name for t in listed.tools]
                            assert transcript["tools"] == EXPECTED_TOOLS
                            ui_obs = await _wait_json(sync_dir / "ui_observed.json", 30.0)
                            transcript["ui_observed"] = ui_obs
                            rid = ui_obs["run_id"]
                            chat_id = ui_obs["chat_id"]
                            request_id = ui_obs["request_id"]
                            # Actual SDK MCP observes the same nonterminal run and token 201 at position 3 before DONE.
                            read_args = {"run_id": rid, "after": "0", "limit": 64}
                            read_before = await session.call_tool("diag_v1_chat_read", read_args)
                            transcript["calls"].append(_call_record("diag_v1_chat_read", read_args, read_before))
                            assert not read_before.isError and read_before.structuredContent is not None
                            rb = read_before.structuredContent
                            assert rb["binding"]["run_id"] == rid
                            assert rb["binding"]["chat_completion_id"] == chat_id
                            assert rb["binding"]["request_id"] == request_id
                            assert rb["binding"]["binding_adapter"] == "http_chat"
                            assert [d["token_ids"] for d in rb["deltas"]] == [[201]]
                            assert [d["text"] for d in rb["deltas"]] == ["Hello"]
                            assert rb["terminal"] is False and rb["complete"] is False
                            assert rb["delivery_complete"] is False
                            assert rb["generation_terminal"] is False
                            ev_args = {"run_id": rid, "after": "0", "limit": 64, "wait_ms": 100}
                            ev_before = await session.call_tool("diag_v1_events_read", ev_args)
                            transcript["calls"].append(_call_record("diag_v1_events_read", ev_args, ev_before))
                            assert not ev_before.isError and ev_before.structuredContent is not None
                            evb = ev_before.structuredContent
                            tokens_before = [e for e in evb["items"] if e["kind"] == "token"]
                            assert [t["payload"]["token_id"] for t in tokens_before] == [201]
                            assert tokens_before[0]["payload"]["position"] == 3
                            assert not any(e["kind"] == "state" and e["payload"]["terminal"] for e in evb["items"])
                            assert not evb["complete"]
                            st_args = {"run_id": rid}
                            st_before = await session.call_tool("diag_v1_run_status", st_args)
                            transcript["calls"].append(_call_record("diag_v1_run_status", st_args, st_before))
                            assert not st_before.isError and st_before.structuredContent is not None
                            assert st_before.structuredContent["terminal"] is False
                            assert st_before.structuredContent["state"] == "running"
                            mcp_obs = {
                                "run_id": rid,
                                "chat_id": chat_id,
                                "request_id": request_id,
                                "token_ids_before_done": [201],
                                "positions_before_done": [3],
                                "terminal": False,
                                "complete": False,
                                "delivery_complete": False,
                            }
                            transcript["mcp_before_done"] = mcp_obs
                            _write_json(sync_dir / "mcp_observed.json", mcp_obs)
                            (fixture.runtime_dir / "iq-test-barrier").write_text("release\n", encoding="utf-8")

                            ui_done = await _wait_json(sync_dir / "ui_completed.json", 30.0)
                            transcript["ui_completed"] = ui_done
                            read_final = await session.call_tool("diag_v1_chat_read", read_args)
                            transcript["calls"].append(_call_record("diag_v1_chat_read", read_args, read_final))
                            assert not read_final.isError and read_final.structuredContent is not None
                            rf = read_final.structuredContent
                            assert rf["state"] == "succeeded" and rf["generation_state"] == "succeeded"
                            assert rf["delivery_status"] == "complete" and rf["delivery_complete"] is True
                            assert rf["complete"] is True
                            assert [d["text"] for d in rf["deltas"]] == ["Hello", " world"]
                            assert [d["token_ids"] for d in rf["deltas"]] == [[201], [202]]
                            assert all(d["observed_ns"] for d in rf["deltas"])
                            ev_final = await session.call_tool(
                                "diag_v1_events_read",
                                {"run_id": rid, "after": "0", "limit": 64, "wait_ms": 0},
                            )
                            transcript["calls"].append(_call_record("diag_v1_events_read", {"run_id": rid, "after": "0", "limit": 64, "wait_ms": 0}, ev_final))
                            assert not ev_final.isError and ev_final.structuredContent is not None
                            evf = ev_final.structuredContent
                            assert [e["kind"] for e in evf["items"]] == ["state", "state", "token", "token", "state"]
                            assert [e["payload"]["token_id"] for e in evf["items"] if e["kind"] == "token"] == [201, 202]
                            assert [e["payload"]["position"] for e in evf["items"] if e["kind"] == "token"] == [3, 4]
                            assert all(e["kind"] not in {"layer_begin", "layer_end", "cpu", "copy", "kernel", "wait"} for e in evf["items"])
                            res_final = await session.call_tool("diag_v1_result_read", {"run_id": rid})
                            transcript["calls"].append(_call_record("diag_v1_result_read", {"run_id": rid}, res_final))
                            assert not res_final.isError and res_final.structuredContent is not None
                            assert res_final.structuredContent["result"]["state"] == "succeeded"
                            assert res_final.structuredContent["result"]["output_ids"] == [201, 202]
                            transcript["mcp_final"] = {
                                "chat_read": rf,
                                "events": evf,
                                "result": res_final.structuredContent,
                            }
                            # Browser Inspector DOM observed the same live and final states.
                            assert ui_done["inspector"]["run_id"] == rid
                            assert ui_done["inspector"]["binding_chat_id"] == chat_id
                            assert ui_done["inspector"]["result_state"] == "succeeded"
                            assert "201, 202" in ui_done["inspector"]["result_output_ids"]
                            assert "complete=true" in ui_done["inspector"]["delivery_status"]
                            assert len(ui_done["inspector"]["deltas"]) == 2
                            assert "Hello world" in ui_done["message_text"]

                            # Reverse direction: authorized MCP starts, browser observes and cancels via UI.
                            (fixture.runtime_dir / "iq-test-barrier").unlink(missing_ok=True)
                            payload2 = chat_payload("Reverse MCP prompt", max_tokens=2)
                            arm2_args = chat_arm_body("mcp-reverse-1", payload2)
                            arm2 = await session.call_tool("diag_v1_chat_arm", arm2_args)
                            transcript["calls"].append(_call_record("diag_v1_chat_arm", arm2_args, arm2))
                            assert not arm2.isError and arm2.structuredContent is not None
                            start2_args = chat_start_body("mcp-reverse-1", arm2.structuredContent["arm_handle"], payload2)
                            start2 = await session.call_tool("diag_v1_chat_start", start2_args)
                            transcript["calls"].append(_call_record("diag_v1_chat_start", start2_args, start2))
                            assert not start2.isError and start2.structuredContent is not None
                            rid2 = start2.structuredContent["binding"]["run_id"]
                            chat2 = start2.structuredContent["binding"]["chat_completion_id"]
                            deadline = time.monotonic() + 8.0
                            while True:
                                read2 = await session.call_tool(
                                    "diag_v1_chat_read", {"run_id": rid2, "after": "0", "limit": 64}
                                )
                                if not read2.isError and read2.structuredContent and read2.structuredContent["deltas"]:
                                    break
                                if time.monotonic() > deadline:
                                    raise AssertionError("reverse MCP run did not emit held token 201")
                                await anyio.sleep(0.05)
                            assert read2.structuredContent["deltas"][0]["token_ids"] == [201]
                            assert read2.structuredContent["terminal"] is False
                            _write_json(
                                sync_dir / "reverse_started.json",
                                {
                                    "run_id": rid2,
                                    "chat_id": chat2,
                                    "request_id": "mcp-reverse-1",
                                    "deltas": [d["text"] for d in read2.structuredContent["deltas"]],
                                },
                            )
                            rev_ui = await _wait_json(sync_dir / "reverse_ui_observed.json", 30.0)
                            rev_cancel = await _wait_json(sync_dir / "reverse_cancelled.json", 30.0)
                            assert rev_ui["run_id"] == rid2 and rev_cancel["run_id"] == rid2
                            st2_args = {"run_id": rid2}
                            st2 = await session.call_tool("diag_v1_run_status", st2_args)
                            transcript["calls"].append(_call_record("diag_v1_run_status", st2_args, st2))
                            assert not st2.isError and st2.structuredContent is not None
                            assert st2.structuredContent["terminal"] is True
                            assert st2.structuredContent["state"] == "cancelled"
                            res2 = await session.call_tool("diag_v1_result_read", {"run_id": rid2})
                            transcript["calls"].append(_call_record("diag_v1_result_read", {"run_id": rid2}, res2))
                            assert not res2.isError and res2.structuredContent is not None
                            assert res2.structuredContent["result"]["state"] == "cancelled"
                            assert res2.structuredContent["result"]["output_ids"] == [201]
                            ev2 = await session.call_tool(
                                "diag_v1_events_read",
                                {"run_id": rid2, "after": "0", "limit": 64, "wait_ms": 0},
                            )
                            transcript["calls"].append(_call_record("diag_v1_events_read", {"run_id": rid2, "after": "0", "limit": 64, "wait_ms": 0}, ev2))
                            assert not ev2.isError and ev2.structuredContent is not None
                            assert [e["payload"]["token_id"] for e in ev2.structuredContent["items"] if e["kind"] == "token"] == [201]
                            terminal_events = [e for e in ev2.structuredContent["items"] if e["kind"] == "state" and e["payload"]["terminal"]]
                            assert len(terminal_events) == 1 and terminal_events[0]["payload"]["state"] == "cancelled"
                            read2_final = await session.call_tool(
                                "diag_v1_chat_read", {"run_id": rid2, "after": "0", "limit": 64}
                            )
                            transcript["calls"].append(_call_record("diag_v1_chat_read", {"run_id": rid2, "after": "0", "limit": 64}, read2_final))
                            assert not read2_final.isError and read2_final.structuredContent is not None
                            r2f = read2_final.structuredContent
                            assert r2f["state"] == "cancelled" and r2f["generation_state"] == "cancelled"
                            assert r2f["delivery_complete"] is False and r2f["complete"] is False
                            assert [d["token_ids"] for d in r2f["deltas"]] == [[201]]
                            assert [d["text"] for d in r2f["deltas"]] == ["Hello"]
                            assert rev_cancel["inspector"]["state"] == "cancelled"
                            assert rev_cancel["inspector"]["terminal"] == "true"
                            assert "201" in rev_cancel["inspector"]["result_output_ids"]
                            assert "202" not in rev_cancel["inspector"]["result_output_ids"]
                            transcript["reverse"] = {
                                "ui_observed": rev_ui,
                                "ui_cancelled": rev_cancel,
                                "mcp_final": {
                                    "chat_read": r2f,
                                    "events": ev2.structuredContent,
                                    "result": res2.structuredContent,
                                },
                            }

                try:
                    anyio.run(mcp_flow)
                except Exception as exc:
                    if node_proc.poll() is not None:
                        out_tail, err_tail = node_proc.communicate(timeout=5)
                        raise AssertionError(
                            f"chat binding CDP exited before coordination completed rc={node_proc.returncode}: "
                            f"{err_tail[-2500:]} {out_tail[-1800:]}"
                        ) from exc
                    raise
                stdout, stderr = node_proc.communicate(timeout=30)
                node_stdout, node_stderr = stdout, stderr
                if node_proc.returncode != 0:
                    raise AssertionError(f"chat binding CDP failed rc={node_proc.returncode}: {stderr[-2500:]} {stdout[-2500:]}")
                if "ALL_Q166_CHAT_BINDING_BROWSER_CHECKS_PASS" not in stdout:
                    raise AssertionError(f"chat binding CDP missing pass marker: {stdout[-2000:]}")
                captures = (
                    json.loads(captures_out.read_text(encoding="utf-8"))
                    if captures_out.is_file()
                    else []
                )

                def _body_parity(run_id: str, mcp_final: dict[str, Any]) -> dict[str, Any]:
                    event_pages = [
                        c["body"]
                        for c in captures
                        if isinstance(c.get("body"), dict)
                        and c.get("path", "").endswith("/events")
                        and c["body"].get("run_id") == run_id
                    ]
                    # Reopening Inspector re-verifies the saved target and may
                    # legitimately replay the event page from cursor 0. Union
                    # captured items by seq (requiring identical duplicates) so
                    # the comparison still proves every browser event body item
                    # equals the final MCP events page.
                    by_seq: dict[str, dict[str, Any]] = {}
                    raw_item_count = 0
                    for page in event_pages:
                        for item in page.get("items", []):
                            raw_item_count += 1
                            seq = str(item.get("seq"))
                            if seq in by_seq:
                                if by_seq[seq] != item:
                                    raise AssertionError(
                                        f"inconsistent duplicate browser event seq {seq} for {run_id}"
                                    )
                            else:
                                by_seq[seq] = item
                    items = [by_seq[seq] for seq in sorted(by_seq, key=int)]
                    result_pages = [
                        c["body"]
                        for c in captures
                        if isinstance(c.get("body"), dict)
                        and c.get("path", "").endswith("/result")
                        and c["body"].get("status") == "ready"
                        and c["body"].get("result", {}).get("run_id") == run_id
                    ]
                    events_match = items == mcp_final["events"]["items"]
                    results_match = bool(result_pages) and all(
                        page == mcp_final["result"] for page in result_pages
                    )
                    summary = {
                        "run_id": run_id,
                        "browser_event_page_count": len(event_pages),
                        "browser_event_item_count": len(items),
                        "browser_event_raw_item_count": raw_item_count,
                        "browser_events_digest": canonical_digest(items),
                        "mcp_events_digest": canonical_digest(mcp_final["events"]["items"]),
                        "events_match": events_match,
                        "browser_result_page_count": len(result_pages),
                        "browser_result_digest": canonical_digest(result_pages[0]) if result_pages else None,
                        "mcp_result_digest": canonical_digest(mcp_final["result"]),
                        "results_match": results_match,
                    }
                    if not events_match:
                        raise AssertionError(f"browser events mismatch MCP for {run_id}: {summary}")
                    if not results_match:
                        raise AssertionError(f"browser result mismatch MCP for {run_id}: {summary}")
                    return summary

                main_parity = _body_parity(
                    transcript["mcp_final"]["chat_read"]["run_id"], transcript["mcp_final"]
                )
                reverse_parity = _body_parity(
                    transcript["reverse"]["mcp_final"]["chat_read"]["run_id"],
                    transcript["reverse"]["mcp_final"],
                )
                transcript["browser_mcp_body_parity"] = {
                    "main": main_parity,
                    "reverse": reverse_parity,
                }
                if evidence_dir:
                    _write_json(evidence_dir / "browser-mcp-body-parity.json", transcript["browser_mcp_body_parity"])
            finally:
                if node_proc is not None and node_proc.poll() is None:
                    node_proc.kill()
                    try:
                        node_proc.communicate(timeout=5)
                    except Exception:
                        pass
                cleanup = stop_chrome(chrome, profile)
                # fixture context handles its own cleanup after we leave; capture log/ledger bytes first
                network = json.loads(network_out.read_text(encoding="utf-8")) if network_out.is_file() else {}
                ledger = (
                    [
                        json.loads(line)
                        for line in (fixture.runtime_dir / "chat-worker-ledger.jsonl").read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                    if (fixture.runtime_dir / "chat-worker-ledger.jsonl").is_file()
                    else []
                )
                if evidence_dir:
                    _write_json(evidence_dir / "browser-mcp-transcript.json", transcript)
                    _write_json(evidence_dir / "browser-cleanup.json", cleanup)
                    _write_json(evidence_dir / "worker-ledger.json", ledger)
                    if request_log.is_file():
                        (evidence_dir / "fixture-requests.jsonl").write_text(
                            request_log.read_text(encoding="utf-8"), encoding="utf-8"
                        )
                if node_proc is not None and node_proc.returncode not in (0, None):
                    pass
        # context exit cleanup
        cleanup_post = {
            "chrome_leftover_processes": cleanup.get("chrome_leftover_processes", []),
            "fake_iq_child_processes_left": fake_iq_processes(),
        }
        if cleanup_post["chrome_leftover_processes"] or cleanup_post["fake_iq_child_processes_left"]:
            raise AssertionError(f"cleanup leftovers: {cleanup_post}")
        return {
            "returncode": node_proc.returncode if node_proc else None,
            "stdout": node_stdout,
            "stderr": node_stderr,
            "transcript": transcript,
            "cleanup": cleanup_post,
            "screenshot_desktop_bytes": desktop.stat().st_size if desktop.is_file() else 0,
            "screenshot_mobile_bytes": mobile.stat().st_size if mobile.is_file() else 0,
            "network": network,
        }
