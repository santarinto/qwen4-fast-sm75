"""Browser + real stdio MCP same-run handshake for the offline fake IQ child.

Browser starts the fake IQ run with raw IDs, holds at the deterministic fake
barrier after token 201 before DONE; actual MCP stdio observes that same run;
barrier releases; both observe exact final output IDs [201,202] with no
fabricated layer/device timing.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import anyio
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from diagnostics.tests.slice.browser_handshake import (
    PREVIEW_PORTS,
    _call_record,
    _free_loopback_port,
    _kill_owned,
    _proc_matches,
    _wait_json,
    _write_json,
)
from diagnostics.tests.slice.support import (
    REPO_ROOT,
    fake_iq_processes,
    mcp_params,
    start_service,
    stop_process,
    temp_workdir,
)


def run_browser_iq_handshake(evidence_dir: Path | None = None) -> dict[str, Any]:
    chrome_bin = shutil.which("google-chrome-stable") or shutil.which("google-chrome")
    node_bin = shutil.which("node")
    if not chrome_bin or not node_bin:
        raise RuntimeError("google-chrome-stable and node are required for browser IQ evidence")
    debug_port = _free_loopback_port(PREVIEW_PORTS)
    with temp_workdir("q4sm157-iq-browser-") as td:
        sync_dir = td / "sync"
        sync_dir.mkdir()
        profile = td / "chrome-profile"
        desktop = (
            evidence_dir / "iq-ui-desktop.png"
            if evidence_dir
            else td / "iq-ui-desktop.png"
        )
        if evidence_dir:
            evidence_dir.mkdir(parents=True, exist_ok=True)
        with start_service(td, iq_fake_worker=True, iq_fake_mode="barrier") as service:
            barrier_file = service.iq_barrier_file
            barrier_file.unlink(missing_ok=True)
            if service.port in PREVIEW_PORTS:
                raise AssertionError("service reused a preview port")
            chrome = subprocess.Popen(
                [
                    chrome_bin,
                    "--headless=new",
                    "--no-sandbox",
                    "--disable-gpu",
                    "--disable-dev-shm-usage",
                    f"--remote-debugging-port={debug_port}",
                    f"--user-data-dir={profile}",
                    "about:blank",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            node_proc: subprocess.Popen[str] | None = None
            transcript: dict[str, Any] = {
                "protocol": "Model Context Protocol",
                "transport": "stdio",
                "sdk": "mcp 1.30.0",
                "server_module": "diagnostics.mcp_server",
                "adapter": "iq_stdio",
                "fake_profile_mode": "barrier",
                "calls": [],
            }
            node_stdout = ""
            node_stderr = ""
            node_output_read = False
            try:
                time.sleep(0.8)
                node_proc = subprocess.Popen(
                    [
                        node_bin,
                        str(REPO_ROOT / "web/tests/diagnostics/iq_lab_cdp.mjs"),
                        "--cdp-port",
                        str(debug_port),
                        "--url",
                        service.lab_url,
                        "--runtime-dir",
                        str(service.runtime_dir),
                        "--barrier-file",
                        str(barrier_file),
                        "--handshake-dir",
                        str(sync_dir),
                        "--screenshot",
                        str(desktop),
                    ],
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )

                async def mcp_flow() -> None:
                    async with stdio_client(mcp_params(service)) as (read_stream, write_stream):
                        async with ClientSession(read_stream, write_stream) as session:
                            init = await session.initialize()
                            transcript["initialize"] = init.model_dump(mode="json", by_alias=True)
                            listed = await session.list_tools()
                            transcript["tools"] = [tool.name for tool in listed.tools]
                            assert len(transcript["tools"]) == 13
                            caps = await session.call_tool("diag_v1_capabilities", {})
                            transcript["calls"].append(_call_record("diag_v1_capabilities", {}, caps))
                            assert not caps.isError and caps.structuredContent is not None
                            iq_adapter = next(
                                (a for a in caps.structuredContent["adapters"] if a["adapter"].endswith("iq_stdio")),
                                None,
                            )
                            assert iq_adapter is not None and iq_adapter["available"] is True
                            transcript["capabilities_iq_adapter"] = iq_adapter
                            ui_started = await _wait_json(sync_dir / "ui_started.json", 20.0)
                            rid = ui_started["run_id"]
                            transcript["ui_started_run"] = ui_started
                            ev_args = {"run_id": rid, "after": "0", "limit": 64, "wait_ms": 100}
                            ev_before = await session.call_tool("diag_v1_events_read", ev_args)
                            transcript["calls"].append(_call_record("diag_v1_events_read", ev_args, ev_before))
                            assert not ev_before.isError and ev_before.structuredContent is not None
                            page_before = ev_before.structuredContent
                            assert page_before["complete"] is False
                            tokens_before = [
                                event for event in page_before["items"] if event["kind"] == "token"
                            ]
                            assert len(tokens_before) == 1
                            assert tokens_before[0]["payload"]["token_id"] == 201
                            assert tokens_before[0]["payload"]["position"] == 3
                            assert not any(
                                event["kind"] == "state" and event["payload"]["state"] == "succeeded"
                                for event in page_before["items"]
                            )
                            assert not any(
                                event["kind"] in {"layer_begin", "layer_end", "cpu", "copy", "kernel", "wait"}
                                for event in page_before["items"]
                            )
                            st_args = {"run_id": rid}
                            st_before = await session.call_tool("diag_v1_run_status", st_args)
                            transcript["calls"].append(_call_record("diag_v1_run_status", st_args, st_before))
                            assert not st_before.isError and st_before.structuredContent is not None
                            status_before = st_before.structuredContent
                            assert status_before["terminal"] is False
                            assert status_before["state"] in ("accepted", "running")
                            assert status_before["descriptor"]["adapter"] == "iq_stdio"
                            assert status_before["descriptor"]["mode"] == "fake_cpu"
                            assert status_before["descriptor"]["input_ids"] == [101, 102, 103]
                            _write_json(
                                sync_dir / "mcp_observed.json",
                                {
                                    "run_id": rid,
                                    "token_visible_before_done": True,
                                    "token_ids": [201],
                                    "complete": False,
                                    "terminal": False,
                                },
                            )
                            ui_completed = await _wait_json(sync_dir / "ui_completed.json", 25.0)
                            assert ui_completed["run_id"] == rid
                            assert ui_completed["output_ids"] == [201, 202]
                            final_args = {"run_id": rid, "after": "0", "limit": 64, "wait_ms": 0}
                            ev_final = await session.call_tool("diag_v1_events_read", final_args)
                            transcript["calls"].append(_call_record("diag_v1_events_read", final_args, ev_final))
                            assert not ev_final.isError and ev_final.structuredContent is not None
                            final_page = ev_final.structuredContent
                            assert final_page["complete"] is True
                            assert [e["kind"] for e in final_page["items"]] == [
                                "state",
                                "state",
                                "token",
                                "token",
                                "state",
                            ]
                            tokens = [e["payload"] for e in final_page["items"] if e["kind"] == "token"]
                            assert [t["token_id"] for t in tokens] == [201, 202]
                            assert [t["position"] for t in tokens] == [3, 4]
                            assert [t["output_index"] for t in tokens] == [0, 1]
                            assert not any(
                                e["kind"] in {"layer_begin", "layer_end", "cpu", "copy", "kernel", "wait"}
                                for e in final_page["items"]
                            )
                            res_args = {"run_id": rid}
                            res_final = await session.call_tool("diag_v1_result_read", res_args)
                            transcript["calls"].append(_call_record("diag_v1_result_read", res_args, res_final))
                            assert not res_final.isError and res_final.structuredContent is not None
                            result = res_final.structuredContent["result"]
                            assert result["state"] == "succeeded"
                            assert result["input_ids"] == [101, 102, 103]
                            assert result["output_ids"] == [201, 202]
                            assert result["synthetic"] is True
                            assert result["evidence_source"] == "simulated"
                            transcript["mcp_before_done"] = {
                                "run_id": rid,
                                "token_ids": [event["payload"]["token_id"] for event in tokens_before],
                                "complete": page_before["complete"],
                                "terminal": status_before["terminal"],
                                "event_kinds": [event["kind"] for event in page_before["items"]],
                            }
                            transcript["mcp_final"] = {
                                "run_id": rid,
                                "state": result["state"],
                                "input_ids": result["input_ids"],
                                "output_ids": result["output_ids"],
                                "tokens": result["tokens"],
                                "event_kinds": [event["kind"] for event in final_page["items"]],
                            }

                try:
                    anyio.run(mcp_flow)
                    assert node_proc is not None
                    node_stdout, node_stderr = node_proc.communicate(timeout=90)
                    node_output_read = True
                except Exception as exc:
                    if node_proc is not None and node_proc.poll() is None:
                        node_proc.terminate()
                        try:
                            node_out2, node_err2 = node_proc.communicate(timeout=5)
                        except subprocess.TimeoutExpired:
                            node_proc.kill()
                            node_out2, node_err2 = node_proc.communicate(timeout=5)
                    elif node_proc is not None:
                        node_out2, node_err2 = node_proc.communicate(timeout=5)
                    else:
                        node_out2, node_err2 = "", ""
                    node_output_read = True
                    raise RuntimeError(
                        f"IQ browser/MCP handshake failed: {type(exc).__name__}: {exc}; "
                        f"node_rc={node_proc.returncode if node_proc else None}; "
                        f"node_stdout={node_out2[-3000:]!r}; node_stderr={node_err2[-3000:]!r}"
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
                try:
                    chrome.terminate()
                    chrome.wait(timeout=4)
                except Exception:
                    try:
                        chrome.kill()
                        chrome.wait(timeout=4)
                    except Exception:
                        pass
                _kill_owned(str(profile))
                service_pid = service.process.pid
                service_port = service.port
                runtime_dir = service.runtime_dir
                stop_process(service)

            node_rc = node_proc.returncode if node_proc is not None else -1
            log = node_stdout
            if node_stderr:
                log += "\n--- stderr ---\n" + node_stderr
            # Ensure owned child exited before returning cleanup evidence.
            leftover_children = fake_iq_processes()
            deadline = time.monotonic() + 3.0
            while leftover_children and time.monotonic() < deadline:
                time.sleep(0.05)
                leftover_children = fake_iq_processes()
            leftover_chrome = _proc_matches(str(profile))
            cleanup = {
                "chrome_binary": chrome_bin,
                "chrome_debug_port": debug_port,
                "chrome_main_pid": chrome.pid,
                "chrome_exit_code": chrome.returncode,
                "chrome_leftover_processes": leftover_chrome,
                "service_pid": service_pid,
                "service_port": service_port,
                "service_port_reused_preview_port": service_port in PREVIEW_PORTS,
                "service_endpoint_removed": not (runtime_dir / "endpoint.json").exists(),
                "service_capability_removed": not (runtime_dir / "operator-capability").exists(),
                "fake_iq_child_processes_left": leftover_children,
                "mcp_handshake_calls": len(transcript["calls"]),
                "cdp_checks_passed": sum(1 for line in node_stdout.splitlines() if line.startswith("PASS ")),
                "screenshot": {
                    "path": desktop.name if evidence_dir else str(desktop),
                    "bytes": desktop.stat().st_size if desktop.is_file() else 0,
                },
            }
            if evidence_dir:
                (evidence_dir / "iq-browser-cdp.log").write_text(log, encoding="utf-8")
                _write_json(evidence_dir / "iq-browser-mcp-handshake.json", transcript)
                _write_json(evidence_dir / "iq-browser-cleanup.json", cleanup)
            if node_rc != 0:
                raise AssertionError(f"IQ lab CDP handshake failed rc={node_rc}: {node_stderr[-1500:]}")
            if "ALL_IQ_LAB_CDP_CHECKS_PASS" not in node_stdout:
                raise AssertionError("IQ lab CDP script did not report all checks passed")
            if not desktop.is_file() or desktop.stat().st_size <= 1000:
                raise AssertionError("IQ browser screenshot missing or empty")
            if leftover_chrome:
                raise AssertionError(f"leftover Chrome processes: {leftover_chrome}")
            if leftover_children:
                raise AssertionError(f"leftover fake IQ child processes: {leftover_children}")
            if cleanup["service_port_reused_preview_port"]:
                raise AssertionError("service reused preview port")
            if not cleanup["service_endpoint_removed"] or not cleanup["service_capability_removed"]:
                raise AssertionError("service runtime files not removed")
            return {
                "returncode": node_rc,
                "log": log,
                "transcript": transcript,
                "cleanup": cleanup,
                "screenshot_bytes": desktop.stat().st_size,
            }
