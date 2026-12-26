"""Browser + real stdio MCP parity orchestration on the same run.

Flow:
  UI starts a run and holds at the deterministic barrier after token 1.
  Real MCP stdio SDK session observes token 1 / non-terminal on that UI run.
  Barrier releases; UI observes completion; MCP reads the completed events/result.
  Reverse direction: real MCP starts a run held at token 1; UI selects and cancels it.
  MCP verifies the cancelled partial result.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import anyio
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from diagnostics.tests.slice.support import (
    REPO_ROOT,
    mcp_params,
    RunningService,
    start_service,
    stop_process,
    temp_workdir,
)

PREVIEW_PORTS = {4317, 4318, 8431}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _free_loopback_port(exclude: set[int]) -> int:
    for _ in range(100):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
        finally:
            s.close()
        if port not in exclude:
            return port
    raise RuntimeError("could not allocate unused loopback port")


def _proc_matches(needle: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
        except Exception:
            continue
        if needle in cmd:
            found.append({"pid": int(entry.name), "cmd": cmd})
    return found


def _kill_owned(needle: str, timeout: float = 3.0) -> None:
    for item in _proc_matches(needle):
        try:
            os.kill(int(item["pid"]), signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _proc_matches(needle):
            return
        time.sleep(0.05)
    for item in _proc_matches(needle):
        try:
            os.kill(int(item["pid"]), signal.SIGKILL)
        except OSError:
            pass


async def _wait_json(path: Path, timeout: float = 20.0) -> dict[str, Any]:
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


def run_browser_mcp_handshake(evidence_dir: Path | None = None) -> dict[str, Any]:
    chrome_bin = shutil.which("google-chrome-stable") or shutil.which("google-chrome")
    node_bin = shutil.which("node")
    if not chrome_bin or not node_bin:
        raise RuntimeError("google-chrome-stable and node are required for browser handshake evidence")
    debug_port = _free_loopback_port(PREVIEW_PORTS)
    with temp_workdir("q4sm156-ui-mcp-") as td:
        sync_dir = td / "sync"
        sync_dir.mkdir()
        profile = td / "chrome-profile"
        desktop = (evidence_dir / "ui-desktop.png") if evidence_dir else (td / "ui-desktop.png")
        mobile = (evidence_dir / "ui-mobile.png") if evidence_dir else (td / "ui-mobile.png")
        if evidence_dir:
            evidence_dir.mkdir(parents=True, exist_ok=True)
        with start_service(td) as service:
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
                        str(REPO_ROOT / "web/tests/diagnostics/lab_cdp.mjs"),
                        "--cdp-port",
                        str(debug_port),
                        "--url",
                        service.lab_url,
                        "--runtime-dir",
                        str(service.runtime_dir),
                        "--barrier-file",
                        str(service.barrier_file),
                        "--handshake-dir",
                        str(sync_dir),
                        "--screenshot-desktop",
                        str(desktop),
                        "--screenshot-mobile",
                        str(mobile),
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
                            transcript["tools"] = [t.name for t in listed.tools]
                            ui_started = await _wait_json(sync_dir / "ui_started.json", 20.0)
                            rid1 = ui_started["run_id"]
                            transcript["ui_started_run"] = ui_started
                            ev_args = {"run_id": rid1, "after": "0", "limit": 64, "wait_ms": 100}
                            ev_before = await session.call_tool("diag_v1_events_read", ev_args)
                            transcript["calls"].append(_call_record("diag_v1_events_read", ev_args, ev_before))
                            assert not ev_before.isError and ev_before.structuredContent is not None
                            assert not ev_before.structuredContent["complete"]
                            assert any(
                                e["kind"] == "token" and e["payload"]["position"] == 2
                                for e in ev_before.structuredContent["items"]
                            )
                            st_args = {"run_id": rid1}
                            st_before = await session.call_tool("diag_v1_run_status", st_args)
                            transcript["calls"].append(_call_record("diag_v1_run_status", st_args, st_before))
                            assert not st_before.isError and st_before.structuredContent is not None
                            assert not st_before.structuredContent["terminal"]
                            assert st_before.structuredContent["state"] in ("accepted", "running")
                            _write_json(
                                sync_dir / "mcp_observed.json",
                                {"run_id": rid1, "token1_visible": True, "complete": False, "terminal": False},
                            )

                            # UI completes after observing this file; then requests reverse MCP start.
                            await _wait_json(sync_dir / "reverse_ready.json", 25.0)
                            ev_full_args = {"run_id": rid1, "after": "0", "limit": 64, "wait_ms": 0}
                            ev_full = await session.call_tool("diag_v1_events_read", ev_full_args)
                            transcript["calls"].append(_call_record("diag_v1_events_read", ev_full_args, ev_full))
                            assert not ev_full.isError and ev_full.structuredContent is not None
                            assert ev_full.structuredContent["complete"] and len(ev_full.structuredContent["items"]) == 15
                            res_args = {"run_id": rid1}
                            res1 = await session.call_tool("diag_v1_result_read", res_args)
                            transcript["calls"].append(_call_record("diag_v1_result_read", res_args, res1))
                            assert not res1.isError and res1.structuredContent is not None
                            assert res1.structuredContent["status"] == "ready"
                            assert res1.structuredContent["result"]["output_ids"] == [201, 202]

                            # Reverse direction: MCP starts the run; UI selects and cancels it.
                            start_args = {
                                "request_id": f"mcp-reverse-{int(time.time() * 1000)}",
                                "source": {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"},
                                "preset": "sim_two_token_v1",
                            }
                            started = await session.call_tool("diag_v1_run_start", start_args)
                            transcript["calls"].append(_call_record("diag_v1_run_start", start_args, started))
                            assert not started.isError and started.structuredContent is not None
                            rid2 = started.structuredContent["run_id"]
                            transcript["reverse_started_run"] = {"run_id": rid2, "request_id": start_args["request_id"]}
                            ev2_args = {"run_id": rid2, "after": "0", "limit": 64, "wait_ms": 100}
                            ev2: Any = None
                            for _ in range(120):
                                ev2 = await session.call_tool("diag_v1_events_read", ev2_args)
                                if (
                                    not ev2.isError
                                    and ev2.structuredContent is not None
                                    and not ev2.structuredContent["complete"]
                                    and any(
                                        e["kind"] == "token" and e["payload"]["position"] == 2
                                        for e in ev2.structuredContent["items"]
                                    )
                                ):
                                    break
                                await anyio.sleep(0.05)
                            transcript["calls"].append(_call_record("diag_v1_events_read", ev2_args, ev2))
                            assert ev2 is not None and not ev2.isError and ev2.structuredContent is not None
                            assert not ev2.structuredContent["complete"]
                            assert any(e["kind"] == "token" and e["payload"]["position"] == 2 for e in ev2.structuredContent["items"])
                            _write_json(
                                sync_dir / "reverse_started.json",
                                {"run_id": rid2, "token1_visible": True, "complete": False},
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
                            items2 = ev2_full.structuredContent["items"]
                            assert ev2_full.structuredContent["complete"]
                            assert any(e["kind"] == "state" and e["payload"]["state"] == "cancelling" for e in items2)
                            assert any(e["kind"] == "state" and e["payload"]["state"] == "cancelled" for e in items2)
                            assert not any(e["kind"] == "token" and e["payload"]["position"] == 3 for e in items2)
                            res2 = await session.call_tool("diag_v1_result_read", {"run_id": rid2})
                            transcript["calls"].append(_call_record("diag_v1_result_read", {"run_id": rid2}, res2))
                            assert not res2.isError and res2.structuredContent is not None
                            assert res2.structuredContent["status"] == "ready"
                            assert res2.structuredContent["result"]["state"] == "cancelled"
                            assert res2.structuredContent["result"]["output_ids"] == [201]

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
                        f"browser/MCP handshake flow failed: {type(exc).__name__}: {exc}; "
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
            if evidence_dir:
                (evidence_dir / "browser-cdp.log").write_text(log, encoding="utf-8")
                _write_json(evidence_dir / "browser-mcp-handshake.json", transcript)
            assert node_rc == 0, f"lab CDP handshake failed rc={node_rc}: {node_stderr[-1000:]}"
            assert "ALL_LAB_CDP_CHECKS_PASS" in node_stdout
            assert desktop.is_file() and desktop.stat().st_size > 1000
            assert mobile.is_file() and mobile.stat().st_size > 1000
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
                "screenshots": {
                    "desktop": {"path": desktop.name, "bytes": desktop.stat().st_size},
                    "mobile": {"path": mobile.name, "bytes": mobile.stat().st_size},
                },
                "cdp_checks_passed": node_stdout.count("PASS "),
                "mcp_handshake_calls": len(transcript["calls"]),
            }
            if evidence_dir:
                _write_json(evidence_dir / "browser-cleanup.json", cleanup)
            if leftover_chrome:
                raise RuntimeError(f"leftover chrome processes: {leftover_chrome}")
            return {
                "returncode": node_rc,
                "log": log,
                "transcript": transcript,
                "cleanup": cleanup,
                "screenshot_desktop_bytes": desktop.stat().st_size,
                "screenshot_mobile_bytes": mobile.stat().st_size,
            }
