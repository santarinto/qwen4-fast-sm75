"""Browser + real stdio MCP orchestration for Q4SM-165 Inspector harness evidence."""
from __future__ import annotations

import anyio
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import stdio_client

from diagnostics.tests.slice.support import (
    REPO_ROOT,
    canonical_digest,
    fake_iq_processes,
    mcp_params,
    temp_workdir,
    wait_until,
)
from diagnostics.tests.harness.support import (
    PREVIEW_PORTS,
    RunningFixture,
    free_loopback_port,
    node_binary,
    read_request_log,
    start_chrome,
    start_fixture,
    stop_chrome,
)

FORBIDDEN_IQ_EVENT_KINDS = {"layer_begin", "layer_end", "cpu", "copy", "kernel", "wait"}
EXPECTED_IQ_KINDS = ["state", "state", "token", "token", "state"]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


async def _wait_json(path: Path, timeout: float = 25.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                await anyio.sleep(0.02)
                continue
        await anyio.sleep(0.05)
    raise AssertionError(f"timeout waiting for handshake file {path.name}")


def _call_record(tool: str, arguments: dict[str, Any], result: Any) -> dict[str, Any]:
    return {
        "tool": tool,
        "arguments": arguments,
        "isError": result.isError,
        "structuredContent": result.structuredContent,
        "content_text": [getattr(c, "text", None) for c in result.content],
    }


def _assert_fixture_log_clean(log_path: Path, *, label: str, allowed_denied_routes: set[str] | None = None) -> list[dict[str, Any]]:
    entries = read_request_log(log_path)
    if not entries:
        raise AssertionError(f"{label}: fixture request log is empty")
    raw = log_path.read_text(encoding="utf-8")
    if "fixture-chat-token" in raw:
        raise AssertionError(f"{label}: fixture log leaked raw chat token")
    allowed = allowed_denied_routes or set()
    for entry in entries:
        if entry.get("route") in ("fixture_rejected", "diag_offline") and entry.get("route") not in allowed:
            raise AssertionError(f"{label}: unexpected denied fixture request {entry}")
        if entry.get("denied_reason") and entry.get("route") not in allowed:
            raise AssertionError(f"{label}: unexpected denied fixture reason {entry}")
        if entry.get("path", "").startswith("/diag/") or entry.get("path") == "/lab":
            if entry.get("authorization_present"):
                raise AssertionError(f"{label}: chat credential crossed into {entry.get('path')}")
        if entry.get("path", "").startswith("/v1/"):
            if not entry.get("authorization_matches_fixture_token"):
                raise AssertionError(f"{label}: expected synthetic chat token missing on {entry.get('path')}")
    return entries


def run_harness_main(evidence_dir: Path | None = None) -> dict[str, Any]:
    debug_port = free_loopback_port(PREVIEW_PORTS)
    with temp_workdir("q4sm165-main-") as td:
        request_log = td / "requests.jsonl"
        sync_dir = td / "sync"
        profile = td / "chrome-profile"
        desktop = (evidence_dir / "inspector-desktop.png") if evidence_dir else (td / "inspector-desktop.png")
        mobile = (evidence_dir / "inspector-mobile.png") if evidence_dir else (td / "inspector-mobile.png")
        network_out = (evidence_dir / "network-redacted.json") if evidence_dir else (td / "network-redacted.json")
        if evidence_dir:
            evidence_dir.mkdir(parents=True, exist_ok=True)
        transcript: dict[str, Any] = {
            "protocol": "Model Context Protocol",
            "transport": "stdio",
            "sdk": "mcp 1.30.0",
            "server_module": "diagnostics.mcp_server",
            "calls": [],
        }
        with start_fixture(
            td,
            barrier_file=td / "iq-release",
            chat_barrier_file=td / "chat-release",
            request_log=request_log,
            iq_fake_worker=True,
            iq_fake_mode="barrier",
        ) as fixture:
            if fixture.port in PREVIEW_PORTS:
                raise AssertionError("fixture reused a preview port")
            chrome = start_chrome(profile, debug_port)
            node_proc: subprocess.Popen[str] | None = None
            node_stdout = ""
            node_stderr = ""
            node_output_read = False
            try:
                node_proc = subprocess.Popen(
                    [
                        node_binary(),
                        str(REPO_ROOT / "web/tests/diagnostics/inspector_main_cdp.mjs"),
                        "--cdp-port",
                        str(debug_port),
                        "--url",
                        fixture.origin + "/",
                        "--barrier-file",
                        str(fixture.iq_barrier_file),
                        "--sim-barrier-file",
                        str(fixture.barrier_file),
                        "--chat-barrier-file",
                        str(fixture.chat_barrier_file),
                        "--sync-dir",
                        str(sync_dir),
                        "--request-log",
                        str(request_log),
                        "--screenshot-desktop",
                        str(desktop),
                        "--screenshot-mobile",
                        str(mobile),
                        "--network-out",
                        str(network_out),
                        "--chat-token",
                        "fixture-chat-token",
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
                            assert len(listed.tools) == 10
                            caps_args: dict[str, Any] = {}
                            caps = await session.call_tool("diag_v1_capabilities", caps_args)
                            transcript["calls"].append(_call_record("diag_v1_capabilities", caps_args, caps))
                            assert not caps.isError and caps.structuredContent is not None
                            runs_args = {"limit": 20}
                            runs = await session.call_tool("diag_v1_runs_list", runs_args)
                            transcript["calls"].append(_call_record("diag_v1_runs_list", runs_args, runs))
                            assert not runs.isError

                            ui_started = await _wait_json(sync_dir / "ui_started.json", 25.0)
                            rid1 = ui_started["run_id"]
                            transcript["ui_started_run"] = ui_started
                            ev_args = {"run_id": rid1, "after": "0", "limit": 64, "wait_ms": 100}
                            ev_before = await session.call_tool("diag_v1_events_read", ev_args)
                            transcript["calls"].append(_call_record("diag_v1_events_read", ev_args, ev_before))
                            assert not ev_before.isError and ev_before.structuredContent is not None
                            assert not ev_before.structuredContent["complete"]
                            items_before = ev_before.structuredContent["items"]
                            assert all(e["kind"] not in FORBIDDEN_IQ_EVENT_KINDS for e in items_before)
                            assert any(
                                e["kind"] == "token" and e["payload"]["token_id"] == 201 and e["payload"]["position"] == 3
                                for e in items_before
                            )
                            assert not any(
                                e["kind"] == "token" and e["payload"]["token_id"] == 202 for e in items_before
                            )
                            st_args = {"run_id": rid1}
                            st_before = await session.call_tool("diag_v1_run_status", st_args)
                            transcript["calls"].append(_call_record("diag_v1_run_status", st_args, st_before))
                            assert not st_before.isError and st_before.structuredContent is not None
                            assert not st_before.structuredContent["terminal"]
                            assert st_before.structuredContent["state"] in ("accepted", "running")
                            observed = {
                                "run_id": rid1,
                                "token_visible_before_done": True,
                                "complete": False,
                                "terminal": False,
                                "event_kinds": [e["kind"] for e in items_before],
                                "token_ids": [e["payload"]["token_id"] for e in items_before if e["kind"] == "token"],
                            }
                            transcript["mcp_before_done"] = observed
                            _write_json(sync_dir / "mcp_observed.json", observed)

                            await _wait_json(sync_dir / "reverse_ready.json", 30.0)
                            ui_completed = json.loads((sync_dir / "ui_completed.json").read_text(encoding="utf-8"))
                            transcript["ui_completed"] = ui_completed
                            ev_full_args = {"run_id": rid1, "after": "0", "limit": 64, "wait_ms": 0}
                            ev_full = await session.call_tool("diag_v1_events_read", ev_full_args)
                            transcript["calls"].append(_call_record("diag_v1_events_read", ev_full_args, ev_full))
                            assert not ev_full.isError and ev_full.structuredContent is not None
                            assert ev_full.structuredContent["complete"]
                            items_full = ev_full.structuredContent["items"]
                            assert [e["kind"] for e in items_full] == EXPECTED_IQ_KINDS
                            assert [e["payload"]["token_id"] for e in items_full if e["kind"] == "token"] == [201, 202]
                            assert [e["payload"]["position"] for e in items_full if e["kind"] == "token"] == [3, 4]
                            assert all(e["kind"] not in FORBIDDEN_IQ_EVENT_KINDS for e in items_full)
                            res_args = {"run_id": rid1}
                            res1 = await session.call_tool("diag_v1_result_read", res_args)
                            transcript["calls"].append(_call_record("diag_v1_result_read", res_args, res1))
                            assert not res1.isError and res1.structuredContent is not None
                            assert res1.structuredContent["status"] == "ready"
                            assert res1.structuredContent["result"]["state"] == "succeeded"
                            assert res1.structuredContent["result"]["output_ids"] == [201, 202]
                            st_final = await session.call_tool("diag_v1_run_status", st_args)
                            transcript["calls"].append(_call_record("diag_v1_run_status", st_args, st_final))
                            assert not st_final.isError and st_final.structuredContent is not None
                            assert st_final.structuredContent["terminal"] and st_final.structuredContent["state"] == "succeeded"
                            transcript["mcp_final"] = {
                                "run_id": rid1,
                                "state": "succeeded",
                                "complete": ev_full.structuredContent["complete"],
                                "event_kinds": [e["kind"] for e in items_full],
                                "token_ids": [e["payload"]["token_id"] for e in items_full if e["kind"] == "token"],
                                "token_positions": [e["payload"]["position"] for e in items_full if e["kind"] == "token"],
                                "input_ids": res1.structuredContent["result"]["input_ids"],
                                "output_ids": res1.structuredContent["result"]["output_ids"],
                                "events": items_full,
                                "result": res1.structuredContent,
                            }

                            # Reverse direction: MCP starts fake IQ run; UI selects and cancels.
                            start_args = {
                                "request_id": f"mcp-reverse-{int(time.time() * 1000)}",
                                "source": {
                                    "kind": "engine",
                                    "engine": "iq_stdio",
                                    "input_ids": [101, 102, 103],
                                    "max_new_tokens": 2,
                                },
                                "preset": "raw_ids_v1",
                            }
                            started = await session.call_tool("diag_v1_run_start", start_args)
                            transcript["calls"].append(_call_record("diag_v1_run_start", start_args, started))
                            assert not started.isError and started.structuredContent is not None
                            rid2 = started.structuredContent["run_id"]
                            ev2_args = {"run_id": rid2, "after": "0", "limit": 64, "wait_ms": 100}
                            ev2: Any = None
                            for _ in range(140):
                                ev2 = await session.call_tool("diag_v1_events_read", ev2_args)
                                if (
                                    not ev2.isError
                                    and ev2.structuredContent is not None
                                    and not ev2.structuredContent["complete"]
                                    and any(
                                        e["kind"] == "token" and e["payload"]["token_id"] == 201
                                        for e in ev2.structuredContent["items"]
                                    )
                                ):
                                    break
                                await anyio.sleep(0.05)
                            transcript["calls"].append(_call_record("diag_v1_events_read", ev2_args, ev2))
                            assert ev2 is not None and not ev2.isError and ev2.structuredContent is not None
                            items2_before = ev2.structuredContent["items"]
                            assert not ev2.structuredContent["complete"]
                            assert any(e["kind"] == "token" and e["payload"]["token_id"] == 201 for e in items2_before)
                            assert not any(e["kind"] == "token" and e["payload"]["token_id"] == 202 for e in items2_before)
                            assert all(e["kind"] not in FORBIDDEN_IQ_EVENT_KINDS for e in items2_before)
                            child_processes_before_cancel = fake_iq_processes()
                            _write_json(
                                sync_dir / "reverse_started.json",
                                {
                                    "run_id": rid2,
                                    "token1_visible": True,
                                    "complete": False,
                                    "child_processes": child_processes_before_cancel,
                                },
                            )
                            cancelled = await _wait_json(sync_dir / "reverse_cancelled.json", 25.0)
                            assert cancelled["run_id"] == rid2 and cancelled["state"] == "cancelled"
                            st2 = await session.call_tool("diag_v1_run_status", {"run_id": rid2})
                            transcript["calls"].append(_call_record("diag_v1_run_status", {"run_id": rid2}, st2))
                            assert not st2.isError and st2.structuredContent is not None
                            assert st2.structuredContent["state"] == "cancelled" and st2.structuredContent["terminal"]
                            ev2_full_args = {"run_id": rid2, "after": "0", "limit": 64, "wait_ms": 0}
                            ev2_full = await session.call_tool("diag_v1_events_read", ev2_full_args)
                            transcript["calls"].append(_call_record("diag_v1_events_read", ev2_full_args, ev2_full))
                            assert not ev2_full.isError and ev2_full.structuredContent is not None
                            assert ev2_full.structuredContent["complete"]
                            items2 = ev2_full.structuredContent["items"]
                            assert all(e["kind"] not in FORBIDDEN_IQ_EVENT_KINDS for e in items2)
                            terminals2 = [
                                e for e in items2 if e["kind"] == "state" and e["payload"].get("terminal")
                            ]
                            assert len(terminals2) == 1 and terminals2[0]["payload"]["state"] == "cancelled"
                            assert any(e["kind"] == "state" and e["payload"]["state"] == "cancelling" for e in items2)
                            assert not any(e["kind"] == "state" and e["payload"]["state"] == "succeeded" for e in items2)
                            assert not any(e["kind"] == "token" and e["payload"]["token_id"] == 202 for e in items2)
                            assert not any(e["kind"] == "token" and e["payload"]["position"] == 4 for e in items2)
                            res2 = await session.call_tool("diag_v1_result_read", {"run_id": rid2})
                            transcript["calls"].append(_call_record("diag_v1_result_read", {"run_id": rid2}, res2))
                            assert not res2.isError and res2.structuredContent is not None
                            assert res2.structuredContent["status"] == "ready"
                            assert res2.structuredContent["result"]["state"] == "cancelled"
                            assert res2.structuredContent["result"]["output_ids"] == [201]
                            late_cancel_args = {"run_id": rid2, "request_id": f"mcp-late-cancel-{int(time.time() * 1000)}"}
                            late = await session.call_tool("diag_v1_run_cancel", late_cancel_args)
                            transcript["calls"].append(_call_record("diag_v1_run_cancel", late_cancel_args, late))
                            assert not late.isError and late.structuredContent is not None
                            assert late.structuredContent["state"] == "cancelled" and late.structuredContent["terminal"]
                            transcript["reverse_started_run"] = {
                                "run_id": rid2,
                                "request_id": start_args["request_id"],
                                "child_processes_before_cancel": child_processes_before_cancel,
                            }
                            transcript["reverse_final"] = {
                                "run_id": rid2,
                                "state": "cancelled",
                                "complete": True,
                                "event_kinds": [e["kind"] for e in items2],
                                "tokens": [e["payload"] for e in items2 if e["kind"] == "token"],
                                "terminal_events": len(terminals2),
                                "result": res2.structuredContent,
                            }
                            wait_until(lambda: not fake_iq_processes(), timeout=3.0, label="reverse fake IQ child reaped")

                try:
                    anyio.run(mcp_flow)
                    assert node_proc is not None
                    node_stdout, node_stderr = node_proc.communicate(timeout=150)
                    node_output_read = True
                except Exception as exc:
                    if node_proc is not None and node_proc.poll() is None:
                        node_proc.terminate()
                        try:
                            out2, err2 = node_proc.communicate(timeout=5)
                        except subprocess.TimeoutExpired:
                            node_proc.kill()
                            out2, err2 = node_proc.communicate(timeout=5)
                    elif node_proc is not None:
                        out2, err2 = node_proc.communicate(timeout=5)
                    else:
                        out2, err2 = "", ""
                    node_output_read = True
                    raise RuntimeError(
                        f"Inspector browser/MCP flow failed: {type(exc).__name__}: {exc}; "
                        f"node_rc={node_proc.returncode if node_proc else None}; "
                        f"node_stdout={out2[-5000:]!r}; node_stderr={err2[-5000:]!r}"
                    ) from exc
            finally:
                if node_proc is not None and node_proc.poll() is None:
                    node_proc.terminate()
                    try:
                        node_proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        node_proc.kill()
                        node_proc.wait(timeout=5)
                if node_proc is not None and not node_output_read:
                    try:
                        out3, err3 = node_proc.communicate(timeout=2)
                    except Exception:
                        out3, err3 = "", ""
                    node_stdout, node_stderr = out3 or "", err3 or ""
                for stream in (getattr(node_proc, "stdout", None), getattr(node_proc, "stderr", None)):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                chrome_cleanup = stop_chrome(chrome, profile)
                service_pid = fixture.process.pid
                service_port = fixture.port
                runtime_dir = fixture.runtime_dir
                log_path = request_log
                # fixture context manager stops the process; read log before temp cleanup.
            node_rc = node_proc.returncode if node_proc is not None else -1
            log = node_stdout
            if node_stderr:
                log += "\n--- stderr ---\n" + node_stderr
            assert node_rc == 0, f"Inspector main CDP failed rc={node_rc}: {node_stderr[-3000:]}"
            assert "ALL_INSPECTOR_MAIN_CDP_CHECKS_PASS" in node_stdout, node_stdout[-2000:]
            main_completed = json.loads((sync_dir / "main_completed.json").read_text(encoding="utf-8"))
            browser_events = main_completed.get("browser_captured_events")
            browser_result = main_completed.get("browser_captured_result")
            mcp_events = transcript["mcp_final"]["events"]
            mcp_result = transcript["mcp_final"]["result"]
            assert isinstance(browser_events, list) and len(browser_events) == 5, browser_events
            assert isinstance(browser_result, dict) and browser_result.get("status") == "ready"
            assert [event.get("seq") for event in browser_events] == ["1", "2", "3", "4", "5"]
            assert browser_events == mcp_events, "browser-captured ordered events differ from MCP stdio response"
            assert browser_result == mcp_result, "browser-captured ready result differs from MCP stdio response"
            assert canonical_digest(browser_events) == canonical_digest(mcp_events)
            assert canonical_digest(browser_result) == canonical_digest(mcp_result)
            transcript["browser_capture"] = {
                "ui_run_id": main_completed["ui_run_id"],
                "browser_events": browser_events,
                "browser_ready_result": browser_result,
                "browser_events_digest": canonical_digest(browser_events),
                "mcp_events_digest": canonical_digest(mcp_events),
                "browser_result_digest": canonical_digest(browser_result),
                "mcp_result_digest": canonical_digest(mcp_result),
                "ordered_events_equal": True,
                "full_ready_result_equal": True,
                "response_capture_summary": main_completed.get("browser_response_capture_summary", {}),
            }
            if evidence_dir:
                (evidence_dir / "browser-cdp.log").write_text(log, encoding="utf-8")
                _write_json(evidence_dir / "browser-mcp-handshake.json", transcript)
                log_entries = _assert_fixture_log_clean(log_path, label="main")
                _write_json(evidence_dir / "fixture-request-log.json", log_entries)
            assert desktop.is_file() and desktop.stat().st_size > 1000
            assert mobile.is_file() and mobile.stat().st_size > 1000
            if chrome_cleanup["chrome_leftover_processes"]:
                raise RuntimeError(f"leftover chrome processes: {chrome_cleanup['chrome_leftover_processes']}")
            fixture_pid = service_pid
            fixture_port = service_port
            fixture_runtime_dir = runtime_dir
            fixture_log_path = log_path
        # fixture process has now exited and cleanup callback removed runtime state
        fixture_cleanup = {
            "fixture_pid": fixture_pid,
            "fixture_port": fixture_port,
            "service_port_reused_preview_port": fixture_port in PREVIEW_PORTS,
            "service_endpoint_removed": not (fixture_runtime_dir / "endpoint.json").exists(),
            "service_capability_removed": not (fixture_runtime_dir / "operator-capability").exists(),
            "fake_iq_child_processes_left": fake_iq_processes(),
        }
        if fixture_cleanup["fake_iq_child_processes_left"]:
            raise RuntimeError(f"leftover fake IQ children: {fixture_cleanup['fake_iq_child_processes_left']}")
        cleanup = {
            **chrome_cleanup,
            "chrome_debug_port": debug_port,
            **fixture_cleanup,
            "screenshots": {
                "desktop": {"path": desktop.name, "bytes": desktop.stat().st_size},
                "mobile": {"path": mobile.name, "bytes": mobile.stat().st_size},
            },
            "cdp_checks_passed": node_stdout.count("PASS "),
            "mcp_handshake_calls": len(transcript["calls"]),
            "request_log_entries": len(read_request_log(fixture_log_path)),
        }
        if evidence_dir:
            _write_json(evidence_dir / "browser-cleanup.json", cleanup)
        return {
            "returncode": node_rc,
            "log": log,
            "transcript": transcript,
            "cleanup": cleanup,
            "screenshot_desktop_bytes": desktop.stat().st_size,
            "screenshot_mobile_bytes": mobile.stat().st_size,
            "network": json.loads(network_out.read_text(encoding="utf-8")),
        }


def run_harness_read_reconcile(evidence_dir: Path | None = None) -> dict[str, Any]:
    debug_port = free_loopback_port(PREVIEW_PORTS)
    with temp_workdir("q4sm165-fixes-read-") as td:
        request_log = td / "requests.jsonl"
        profile = td / "chrome-profile"
        out_file = (evidence_dir / "read-reconcile.json") if evidence_dir else (td / "read-reconcile.json")
        if evidence_dir:
            evidence_dir.mkdir(parents=True, exist_ok=True)
        with start_fixture(
            td,
            request_log=request_log,
            iq_fake_worker=True,
            iq_fake_mode="barrier",
        ) as fixture:
            chrome = start_chrome(profile, debug_port)
            node_proc = None
            try:
                node_proc = subprocess.Popen(
                    [
                        node_binary(),
                        str(REPO_ROOT / "web/tests/diagnostics/inspector_read_reconcile_cdp.mjs"),
                        "--cdp-port",
                        str(debug_port),
                        "--url",
                        fixture.origin + "/",
                        "--iq-barrier-file",
                        str(fixture.iq_barrier_file),
                        "--runtime-dir",
                        str(fixture.runtime_dir),
                        "--out",
                        str(out_file),
                    ],
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                stdout, stderr = node_proc.communicate(timeout=120)
            finally:
                if node_proc is not None and node_proc.poll() is None:
                    node_proc.terminate()
                    try:
                        node_proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        node_proc.kill()
                        node_proc.wait(timeout=5)
                chrome_cleanup = stop_chrome(chrome, profile)
                service_pid = fixture.process.pid
                service_port = fixture.port
                runtime_dir = fixture.runtime_dir
        assert node_proc is not None and node_proc.returncode == 0, (
            f"read reconciliation CDP failed rc={node_proc.returncode if node_proc else None}: "
            f"{stderr[-3000:]} {stdout[-3000:]}"
        )
        assert "ALL_INSPECTOR_READ_RECONCILE_CHECKS_PASS" in stdout, stdout[-2000:]
        wait_until(lambda: not fake_iq_processes(), timeout=3.0, label="read-reconcile fake IQ reaped")
        assert not fake_iq_processes(), fake_iq_processes()
        evidence = json.loads(out_file.read_text(encoding="utf-8"))
        cleanup = {
            **chrome_cleanup,
            "fixture_pid": service_pid,
            "fixture_port": service_port,
            "service_port_reused_preview_port": service_port in PREVIEW_PORTS,
            "service_endpoint_removed": not (runtime_dir / "endpoint.json").exists(),
            "service_capability_removed": not (runtime_dir / "operator-capability").exists(),
            "fake_iq_child_processes_left": fake_iq_processes(),
        }
        if chrome_cleanup["chrome_leftover_processes"]:
            raise RuntimeError(f"read reconciliation leftover chrome: {chrome_cleanup['chrome_leftover_processes']}")
        if evidence_dir:
            log = stdout + ("\n--- stderr ---\n" + stderr if stderr else "")
            (evidence_dir / "read-reconcile-cdp.log").write_text(log, encoding="utf-8")
            _write_json(evidence_dir / "read-reconcile-cleanup.json", cleanup)
        return {
            "returncode": node_proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "evidence": evidence,
            "cleanup": cleanup,
            "checks_passed": stdout.count("PASS "),
        }


def run_harness_refresh_hold(evidence_dir: Path | None = None) -> dict[str, Any]:
    debug_port = free_loopback_port(PREVIEW_PORTS)
    with temp_workdir("q4sm165-fixes-refresh-") as td:
        request_log = td / "requests.jsonl"
        sync_dir = td / "sync"
        sync_dir.mkdir(parents=True, exist_ok=True)
        profile = td / "chrome-profile"
        out_file = (evidence_dir / "refresh-hold.json") if evidence_dir else (td / "refresh-hold.json")
        if evidence_dir:
            evidence_dir.mkdir(parents=True, exist_ok=True)
        transcript: dict[str, Any] = {
            "protocol": "Model Context Protocol",
            "transport": "stdio",
            "sdk": "mcp 1.30.0",
            "server_module": "diagnostics.mcp_server",
            "calls": [],
        }
        with start_fixture(td, request_log=request_log) as fixture:
            chrome = start_chrome(profile, debug_port)
            node_proc: subprocess.Popen[str] | None = None
            node_stdout = ""
            node_stderr = ""
            node_output_read = False
            try:
                node_proc = subprocess.Popen(
                    [
                        node_binary(),
                        str(REPO_ROOT / "web/tests/diagnostics/inspector_refresh_hold_cdp.mjs"),
                        "--cdp-port",
                        str(debug_port),
                        "--url",
                        fixture.origin + "/",
                        "--sync-dir",
                        str(sync_dir),
                        "--out",
                        str(out_file),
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
                            transcript["tools"] = [tool.name for tool in listed.tools]
                            assert len(transcript["tools"]) == 10
                            await _wait_json(sync_dir / "manual_closed.json", 30.0)
                            body1 = {
                                "request_id": f"mcp-manual-{int(time.time() * 1000)}",
                                "source": {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"},
                                "preset": "sim_two_token_v1",
                            }
                            started1 = await session.call_tool("diag_v1_run_start", body1)
                            transcript["calls"].append(_call_record("diag_v1_run_start", body1, started1))
                            assert not started1.isError and started1.structuredContent is not None
                            _write_json(
                                sync_dir / "manual_mcp_started.json",
                                {
                                    "run_id": started1.structuredContent["run_id"],
                                    "request_id": body1["request_id"],
                                },
                            )
                            await _wait_json(sync_dir / "poststart_closed.json", 30.0)
                            body2 = {
                                "request_id": f"mcp-poststart-{int(time.time() * 1000)}",
                                "source": {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"},
                                "preset": "sim_two_token_v1",
                            }
                            started2 = await session.call_tool("diag_v1_run_start", body2)
                            transcript["calls"].append(_call_record("diag_v1_run_start", body2, started2))
                            assert not started2.isError and started2.structuredContent is not None
                            _write_json(
                                sync_dir / "poststart_mcp_started.json",
                                {
                                    "run_id": started2.structuredContent["run_id"],
                                    "request_id": body2["request_id"],
                                },
                            )
                            transcript["manual_mcp_run_id"] = started1.structuredContent["run_id"]
                            transcript["poststart_mcp_run_id"] = started2.structuredContent["run_id"]

                try:
                    anyio.run(mcp_flow)
                    assert node_proc is not None
                    node_stdout, node_stderr = node_proc.communicate(timeout=150)
                    node_output_read = True
                except Exception as exc:
                    if node_proc is not None and node_proc.poll() is None:
                        node_proc.terminate()
                        try:
                            out2, err2 = node_proc.communicate(timeout=5)
                        except subprocess.TimeoutExpired:
                            node_proc.kill()
                            out2, err2 = node_proc.communicate(timeout=5)
                    elif node_proc is not None:
                        out2, err2 = node_proc.communicate(timeout=5)
                    else:
                        out2, err2 = "", ""
                    node_output_read = True
                    raise RuntimeError(
                        f"refresh hold flow failed: {type(exc).__name__}: {exc}; "
                        f"node_rc={node_proc.returncode if node_proc else None}; "
                        f"node_stdout={out2[-5000:]!r}; node_stderr={err2[-5000:]!r}"
                    ) from exc
            finally:
                if node_proc is not None and node_proc.poll() is None:
                    node_proc.terminate()
                    try:
                        node_proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        node_proc.kill()
                        node_proc.wait(timeout=5)
                if node_proc is not None and not node_output_read:
                    try:
                        out3, err3 = node_proc.communicate(timeout=2)
                    except Exception:
                        out3, err3 = "", ""
                    node_stdout, node_stderr = out3 or "", err3 or ""
                for stream in (getattr(node_proc, "stdout", None), getattr(node_proc, "stderr", None)):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                chrome_cleanup = stop_chrome(chrome, profile)
                service_pid = fixture.process.pid
                service_port = fixture.port
                runtime_dir = fixture.runtime_dir
        node_rc = node_proc.returncode if node_proc is not None else -1
        log = node_stdout
        if node_stderr:
            log += "\n--- stderr ---\n" + node_stderr
        assert node_rc == 0, f"refresh hold CDP failed rc={node_rc}: {node_stderr[-3000:]}"
        assert "ALL_INSPECTOR_REFRESH_HOLD_CHECKS_PASS" in node_stdout, node_stdout[-2000:]
        evidence = json.loads(out_file.read_text(encoding="utf-8"))
        checks = evidence["checks"]
        assert checks["manual_abort_on_close"] is True
        assert checks["poststart_abort_on_close"] is True
        assert checks["fresh_list_without_releasing_old"] is True
        assert checks["late_success_ignored"] is True
        assert checks["late_auth_ignored"] is True
        assert checks["zero_hidden_polling"] is True
        assert checks["max_list_outstanding"] <= 1
        assert evidence["manual"]["mcp_run_id"] == transcript["manual_mcp_run_id"]
        assert evidence["poststart"]["mcp_run_id"] == transcript["poststart_mcp_run_id"]
        log_entries = _assert_fixture_log_clean(request_log, label="refresh-hold")
        cleanup = {
            **chrome_cleanup,
            "fixture_pid": service_pid,
            "fixture_port": service_port,
            "service_port_reused_preview_port": service_port in PREVIEW_PORTS,
            "service_endpoint_removed": not (runtime_dir / "endpoint.json").exists(),
            "service_capability_removed": not (runtime_dir / "operator-capability").exists(),
            "fake_iq_child_processes_left": fake_iq_processes(),
            "request_log_entries": len(log_entries),
        }
        if chrome_cleanup["chrome_leftover_processes"]:
            raise RuntimeError(f"refresh hold leftover chrome: {chrome_cleanup['chrome_leftover_processes']}")
        if evidence_dir:
            (evidence_dir / "refresh-hold-cdp.log").write_text(log, encoding="utf-8")
            _write_json(evidence_dir / "refresh-hold-mcp-handshake.json", transcript)
            _write_json(evidence_dir / "refresh-hold-fixture-request-log.json", log_entries)
            _write_json(evidence_dir / "refresh-hold-cleanup.json", cleanup)
        return {
            "returncode": node_rc,
            "stdout": node_stdout,
            "stderr": node_stderr,
            "evidence": evidence,
            "transcript": transcript,
            "cleanup": cleanup,
            "checks_passed": node_stdout.count("PASS "),
        }


def run_harness_negative(scenario: str, evidence_dir: Path | None = None) -> dict[str, Any]:
    if scenario not in ("nosignal", "missingassets", "offline"):
        raise ValueError(f"unknown scenario {scenario}")
    debug_port = free_loopback_port(PREVIEW_PORTS)
    with temp_workdir(f"q4sm165-{scenario}-") as td:
        request_log = td / "requests.jsonl"
        profile = td / "chrome-profile"
        network_out = (evidence_dir / f"{scenario}-network-redacted.json") if evidence_dir else (td / f"{scenario}-network.json")
        shot = (evidence_dir / "offline-recovered.png") if evidence_dir and scenario == "offline" else (td / "scenario.png")
        offline_file = td / "diagnostics-offline"
        if scenario == "offline":
            offline_file.write_text("offline\n", encoding="utf-8")
        if evidence_dir:
            evidence_dir.mkdir(parents=True, exist_ok=True)
        with start_fixture(
            td,
            request_log=request_log,
            inspector_signal=(scenario != "nosignal"),
            missing_inspector_assets=(scenario == "missingassets"),
            diagnostics_offline_file=(offline_file if scenario == "offline" else None),
        ) as fixture:
            chrome = start_chrome(profile, debug_port)
            node_proc = None
            try:
                args = [
                    node_binary(),
                    str(REPO_ROOT / "web/tests/diagnostics/inspector_negative_cdp.mjs"),
                    "--scenario",
                    scenario,
                    "--cdp-port",
                    str(debug_port),
                    "--url",
                    fixture.origin + "/",
                    "--request-log",
                    str(request_log),
                    "--network-out",
                    str(network_out),
                    "--chat-token",
                    "fixture-chat-token",
                ]
                if scenario == "offline":
                    args += ["--offline-file", str(offline_file), "--screenshot", str(shot)]
                node_proc = subprocess.Popen(
                    args,
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                stdout, stderr = node_proc.communicate(timeout=120)
            finally:
                if node_proc is not None and node_proc.poll() is None:
                    node_proc.terminate()
                    try:
                        node_proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        node_proc.kill()
                        node_proc.wait(timeout=5)
                chrome_cleanup = stop_chrome(chrome, profile)
                service_pid = fixture.process.pid
                service_port = fixture.port
                runtime_dir = fixture.runtime_dir
            if evidence_dir:
                log = stdout + ("\n--- stderr ---\n" + stderr if stderr else "")
                (evidence_dir / f"{scenario}-cdp.log").write_text(log, encoding="utf-8")
            assert node_proc is not None and node_proc.returncode == 0, f"{scenario} failed rc={node_proc.returncode if node_proc else None}: {stderr[-3000:]} {stdout[-2000:]}"
            marker = f"ALL_INSPECTOR_{scenario.upper()}_CDP_CHECKS_PASS"
            assert marker in stdout, stdout[-2000:]
            log_entries = _assert_fixture_log_clean(
                request_log,
                label=scenario,
                allowed_denied_routes=({"fixture_rejected"} if scenario == "missingassets" else {"diag_offline"} if scenario == "offline" else set()),
            )
            if evidence_dir:
                _write_json(evidence_dir / f"{scenario}-fixture-request-log.json", log_entries)
            if chrome_cleanup["chrome_leftover_processes"]:
                raise RuntimeError(f"{scenario}: leftover chrome processes {chrome_cleanup['chrome_leftover_processes']}")
            fixture_pid = service_pid
            fixture_port = service_port
            fixture_runtime_dir = runtime_dir
        fixture_cleanup = {
            "fixture_pid": fixture_pid,
            "fixture_port": fixture_port,
            "service_port_reused_preview_port": fixture_port in PREVIEW_PORTS,
            "service_endpoint_removed": not (fixture_runtime_dir / "endpoint.json").exists(),
            "service_capability_removed": not (fixture_runtime_dir / "operator-capability").exists(),
            "fake_iq_child_processes_left": fake_iq_processes(),
        }
        if fixture_cleanup["fake_iq_child_processes_left"]:
            raise RuntimeError(f"{scenario}: leftover fake IQ children")
        result = {
            "scenario": scenario,
            "returncode": node_proc.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "network": json.loads(network_out.read_text(encoding="utf-8")),
            "cleanup": {**chrome_cleanup, **fixture_cleanup, "request_log_entries": len(log_entries)},
            "screenshot_bytes": shot.stat().st_size if shot.is_file() else None,
        }
        if evidence_dir:
            _write_json(evidence_dir / f"{scenario}-cleanup.json", result["cleanup"])
        return result
