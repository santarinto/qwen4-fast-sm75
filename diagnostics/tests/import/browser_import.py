"""Q4SM-158 real offline browser + SDK MCP import orchestration."""
from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path
from typing import Any

import anyio
import httpx
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from diagnostics.tests.harness.support import (
    PREVIEW_PORTS,
    free_loopback_port,
    node_binary,
    start_chrome,
    stop_chrome,
)
try:
    from .support import (
        manifest,
        part,
        pinned_bytes,
        public_log_bytes,
        sha256,
        tiny_q4lg_bytes,
    )
except ImportError:
    from support import (
        manifest,
        part,
        pinned_bytes,
        public_log_bytes,
        sha256,
        tiny_q4lg_bytes,
    )
from diagnostics.tests.q166.support import (
    start_chat_fixture,
    wait_chat_read,
)
from diagnostics.tests.q166.test_chat_binding import mcp_params
from diagnostics.tests.slice.support import (
    REPO_ROOT,
    fake_iq_processes,
    temp_workdir,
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


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


async def _wait_json(path: Path, timeout: float = 30.0) -> dict[str, Any]:
    deadline = __import__("time").monotonic() + timeout
    while __import__("time").monotonic() < deadline:
        if path.is_file():
            try:
                return _read_json(path)
            except json.JSONDecodeError:
                await anyio.sleep(0.02)
                continue
        await anyio.sleep(0.05)
    raise AssertionError(f"timeout waiting for sync file {path.name}")


def run_import_browser(evidence_dir: Path | None = None) -> dict[str, Any]:
    debug_port = free_loopback_port(PREVIEW_PORTS)
    with temp_workdir("q158-browser-") as td:
        sandbox = td / "sandbox"
        sandbox.mkdir()
        sync_dir = td / "sync"
        sync_dir.mkdir()
        raw_files = {
            "records.json": pinned_bytes("records"),
            "fixtures.json": pinned_bytes("sidecar"),
            "attn_norm-0": pinned_bytes("attn_norm"),
            "tiny.q4lg": tiny_q4lg_bytes(),
            "replay.json": pinned_bytes("replay"),
            "public-log.json": public_log_bytes(),
        }
        for name, data in raw_files.items():
            (sandbox / name).write_bytes(data)
        desktop_shot = (evidence_dir / "import-desktop.png") if evidence_dir else (td / "import-desktop.png")
        desktop_range_shot = (
            (evidence_dir / "import-desktop-range.png")
            if evidence_dir
            else (td / "import-desktop-range.png")
        )
        mobile_shot = (evidence_dir / "import-mobile-390.png") if evidence_dir else (td / "import-mobile-390.png")
        mobile_range_shot = (
            (evidence_dir / "import-mobile-390-range.png")
            if evidence_dir
            else (td / "import-mobile-390-range.png")
        )
        if evidence_dir:
            evidence_dir.mkdir(parents=True, exist_ok=True)
        transcript: dict[str, Any] = {"calls": []}
        with start_chat_fixture(td / "svc", iq_fake_mode="barrier") as fixture:
            chrome = start_chrome(td / "chrome-profile", debug_port)
            node_proc: subprocess.Popen[str] | None = None
            node_stdout = ""
            node_stderr = ""
            try:
                node_proc = subprocess.Popen(
                    [
                        node_binary(),
                        str(REPO_ROOT / "web/tests/diagnostics/import_cdp.mjs"),
                        "--cdp-port",
                        str(debug_port),
                        "--url",
                        fixture.origin,
                        "--sync-dir",
                        str(sync_dir),
                        "--sandbox-dir",
                        str(sandbox),
                        "--barrier-file",
                        str(fixture.runtime_dir / "iq-test-barrier"),
                        "--screenshot-desktop",
                        str(desktop_shot),
                        "--screenshot-desktop-range",
                        str(desktop_range_shot),
                        "--screenshot-mobile",
                        str(mobile_shot),
                        "--screenshot-mobile-range",
                        str(mobile_range_shot),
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
                            await session.initialize()
                            listed = await session.list_tools()
                            transcript["tools"] = [tool.name for tool in listed.tools]
                            assert transcript["tools"] == EXPECTED_TOOLS
                            tiny = await _wait_json(sync_dir / "ui_tiny.json", 35.0)
                            meta = await session.call_tool(
                                "diag_v1_artifact_read",
                                {"artifact_id": tiny["record"]["artifact_id"]},
                            )
                            assert not meta.isError, meta.structuredContent
                            ranged = await session.call_tool(
                                "diag_v1_artifact_read",
                                {
                                    "artifact_id": tiny["record"]["artifact_id"],
                                    "part": "q4lg",
                                    "offset": "0",
                                    "length": 28,
                                },
                            )
                            assert not ranged.isError
                            transcript["tiny_meta"] = meta.structuredContent
                            transcript["tiny_range"] = ranged.structuredContent
                            records = await _wait_json(sync_dir / "ui_records.json", 35.0)
                            rec_meta = await session.call_tool(
                                "diag_v1_artifact_read",
                                {"artifact_id": records["record"]["artifact_id"]},
                            )
                            assert not rec_meta.isError, rec_meta.structuredContent
                            rec_range = await session.call_tool(
                                "diag_v1_artifact_read",
                                {
                                    "artifact_id": records["record"]["artifact_id"],
                                    "part": "records",
                                    "offset": "0",
                                    "length": 16,
                                },
                            )
                            assert not rec_range.isError
                            transcript["records_meta"] = rec_meta.structuredContent
                            transcript["records_range"] = rec_range.structuredContent
                            mobile = await _wait_json(sync_dir / "ui_mobile.json", 35.0)
                            mobile_meta = await session.call_tool(
                                "diag_v1_artifact_read",
                                {"artifact_id": mobile["record"]["artifact_id"]},
                            )
                            assert not mobile_meta.isError, mobile_meta.structuredContent
                            mobile_range = await session.call_tool(
                                "diag_v1_artifact_read",
                                {
                                    "artifact_id": mobile["record"]["artifact_id"],
                                    "part": "q4lg",
                                    "offset": "0",
                                    "length": 28,
                                },
                            )
                            assert not mobile_range.isError
                            transcript["mobile_meta"] = mobile_meta.structuredContent
                            transcript["mobile_range"] = mobile_range.structuredContent
                            # Reverse direction: actual SDK MCP imports raw FP32, replay and public log.
                            raw_bytes = raw_files["attn_norm-0"]
                            raw_mapping = {
                                "semantic": "attn_norm",
                                "mode": "cpu_serial",
                                "layer": 0,
                                "row_count": 11,
                                "positions": list(range(11)),
                                "includes_last_layer_gather": False,
                            }
                            raw_body = manifest(
                                "q92.fp32_rows.v1",
                                [
                                    part(
                                        "raw_fp32",
                                        "q92.fp32_rows.bin.v1",
                                        raw_bytes,
                                        shape=[11, 6656],
                                        dtype="float32",
                                        endian="little",
                                        mapping=raw_mapping,
                                    )
                                ],
                                request_id="mcp-reverse-raw",
                                source_kind="measured",
                                source_label="attn_norm-0",
                            )
                            raw_res = await session.call_tool("diag_v1_artifact_import", raw_body)
                            assert not raw_res.isError, raw_res.structuredContent
                            raw_id = raw_res.structuredContent["artifact_id"]
                            replay_bytes = raw_files["replay.json"]
                            replay_body = manifest(
                                "replay.v1",
                                [part("replay", "q4sm.replay.json.v1", replay_bytes)],
                                request_id="mcp-reverse-replay",
                                source_kind="replay",
                                source_label="replay.json",
                            )
                            replay_res = await session.call_tool("diag_v1_artifact_import", replay_body)
                            assert not replay_res.isError, replay_res.structuredContent
                            replay_id = replay_res.structuredContent["artifact_id"]
                            log_bytes = raw_files["public-log.json"]
                            log_body = manifest(
                                "public_log.v1",
                                [part("public_log", "qwen4_fast.log_excerpt.v1", log_bytes)],
                                request_id="mcp-reverse-log",
                                source_kind="public_fixture",
                                source_label="public-log.json",
                            )
                            log_res = await session.call_tool("diag_v1_artifact_import", log_body)
                            assert not log_res.isError, log_res.structuredContent
                            log_id = log_res.structuredContent["artifact_id"]
                            raw_range = await session.call_tool(
                                "diag_v1_artifact_read",
                                {
                                    "artifact_id": raw_id,
                                    "part": "raw_fp32",
                                    "offset": "212992",
                                    "length": 26624,
                                },
                            )
                            raw_first = await session.call_tool(
                                "diag_v1_artifact_read",
                                {
                                    "artifact_id": raw_id,
                                    "part": "raw_fp32",
                                    "offset": "212992",
                                    "length": 16,
                                },
                            )
                            raw_last = await session.call_tool(
                                "diag_v1_artifact_read",
                                {
                                    "artifact_id": raw_id,
                                    "part": "raw_fp32",
                                    "offset": str(212992 + 26624 - 16),
                                    "length": 16,
                                },
                            )
                            for response in (raw_range, raw_first, raw_last):
                                assert not response.isError, response.structuredContent
                            replay_meta = await session.call_tool(
                                "diag_v1_artifact_read", {"artifact_id": replay_id}
                            )
                            log_meta = await session.call_tool(
                                "diag_v1_artifact_read", {"artifact_id": log_id}
                            )
                            assert not replay_meta.isError and not log_meta.isError
                            transcript["raw_import"] = raw_res.structuredContent
                            transcript["raw_range"] = raw_range.structuredContent
                            transcript["raw_first"] = raw_first.structuredContent
                            transcript["raw_last"] = raw_last.structuredContent
                            transcript["replay_import"] = replay_res.structuredContent
                            transcript["replay_meta"] = replay_meta.structuredContent
                            transcript["log_import"] = log_res.structuredContent
                            transcript["log_meta"] = log_meta.structuredContent
                            log_view = log_res.structuredContent["metadata"]["public_log"]
                            _write_json(
                                sync_dir / "mcp_reverse_imports.json",
                                {
                                    "raw_id": raw_id,
                                    "replay_id": replay_id,
                                    "log_id": log_id,
                                    "log_parent_sha256": log_view["parent_log_sha256"],
                                    "log_excerpt_sha256": log_view["excerpt_sha256"],
                                },
                            )
                            transcript["calls"] = [
                                "diag_v1_artifact_read",
                                "diag_v1_artifact_import",
                                "diag_v1_artifact_read",
                            ]

                try:
                    anyio.run(mcp_flow)
                except Exception as exc:
                    if node_proc.poll() is not None:
                        out_tail, err_tail = node_proc.communicate(timeout=5)
                        raise AssertionError(
                            f"import CDP exited before coordination completed rc={node_proc.returncode}: "
                            f"{err_tail[-2500:]} {out_tail[-2000:]}"
                        ) from exc
                    raise
                stdout, stderr = node_proc.communicate(timeout=45)
                node_stdout, node_stderr = stdout, stderr
                if node_proc.returncode != 0:
                    raise AssertionError(f"import CDP failed rc={node_proc.returncode}: {stderr[-2500:]} {stdout[-2500:]}")
                if "ALL_Q158_IMPORT_BROWSER_CHECKS_PASS" not in stdout:
                    raise AssertionError(f"import CDP missing pass marker: {stdout[-2000:]}")
            finally:
                if node_proc is not None and node_proc.poll() is None:
                    node_proc.kill()
                    try:
                        node_proc.communicate(timeout=5)
                    except Exception:
                        pass
                cleanup = stop_chrome(chrome, td / "chrome-profile")
                ledger = []
                ledger_path = fixture.ledger_path
                if ledger_path.is_file():
                    ledger = [
                        json.loads(line)
                        for line in ledger_path.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                if evidence_dir:
                    _write_json(evidence_dir / "browser-mcp-transcript.json", transcript)
                    _write_json(evidence_dir / "browser-cleanup.json", cleanup)
                    _write_json(evidence_dir / "worker-ledger.json", ledger)
                    (evidence_dir / "browser-cdp.log").write_text(
                        node_stdout + ("\n--- stderr ---\n" + node_stderr if node_stderr else ""),
                        encoding="utf-8",
                    )

            ui_tiny = _read_json(sync_dir / "ui_tiny.json")
            ui_mobile = _read_json(sync_dir / "ui_mobile.json")
            ui_records = _read_json(sync_dir / "ui_records.json")
            ui_reverse = _read_json(sync_dir / "ui_reverse.json")
            ui_final = _read_json(sync_dir / "ui_final.json")
            network = {
                "counts": ui_final["counts"],
                "requests": ui_final["network"],
                "exceptions": ui_final["exceptions"],
                "console_errors": ui_final["console_errors"],
                "screenshots": ui_final["screenshots"],
            }
            if evidence_dir:
                _write_json(evidence_dir / "network-redacted.json", network)

            # UI -> MCP parity for tiny synthetic Q4LG.
            tiny_meta = transcript["tiny_meta"]["artifact"]
            assert ui_tiny["record"]["artifact_id"] == tiny_meta["artifact_id"]
            assert ui_tiny["record"]["original_sha256"] == sha256(tiny_q4lg_bytes())
            assert ui_tiny["record"]["format"] == "q4lg.v1"
            assert ui_tiny["range"]["range_sha256"] == transcript["tiny_range"]["range"]["range_sha256"]
            assert ui_tiny["range"]["total_bytes"] == "28"
            assert [v["bits_hex"] for v in tiny_meta["metadata"]["q4lg"]["values"]] == [
                "3c00",
                "8000",
                "3400",
                "bc00",
                "4000",
                "4200",
            ]
            assert tiny_meta["metadata"]["q4lg"]["values"][1]["signed_zero"] is True
            mobile_meta = transcript["mobile_meta"]["artifact"]
            assert ui_mobile["record"]["artifact_id"] == mobile_meta["artifact_id"]
            assert ui_mobile["record"]["original_sha256"] == sha256(tiny_q4lg_bytes())
            assert ui_mobile["range"]["range_sha256"] == transcript["mobile_range"]["range"]["range_sha256"]
            assert ui_mobile["range"]["total_bytes"] == "28"
            assert mobile_meta["metadata"]["q4lg"]["values"][1]["bits_hex"] == "8000"

            # UI -> MCP parity for the measured 9-diag recording + sidecar.
            rec_meta = transcript["records_meta"]["artifact"]
            assert ui_records["record"]["artifact_id"] == rec_meta["artifact_id"]
            assert ui_records["record"]["original_sha256"] == sha256(raw_files["records.json"])
            assert rec_meta["metadata"]["q92_records"]["sidecar_bound"] is True
            row4 = rec_meta["metadata"]["q92_records"]["rows"][4]
            row5 = rec_meta["metadata"]["q92_records"]["rows"][5]
            assert row4["input_count"] == 9 and row4["output_count"] == 3
            assert row4["output_ids"] == [24, 220, 825]
            assert row4["ttft_ns"] == "1264417936"
            assert row4["decode_ns"] == "290732058"
            assert row4["wall_ns"] == "1555149994"
            assert row4["input_ids"] == [200000, 24309, 220, 837, 34, 13, 49542, 24, 49652]
            assert row5["output_ids"][0] == 26
            assert ui_records["range"]["total_bytes"] == "8819"
            assert ui_records["range"]["original_sha256"] == sha256(raw_files["records.json"])
            assert ui_records["range"]["range_sha256"] == transcript["records_range"]["range"]["range_sha256"]
            assert "1264417936" in ui_records["row4"] and "24, 220, 825" in ui_records["row4"]
            assert "host_ns" in ui_records["row4_detail"] and "device_overlay_ns" in ui_records["row4_detail"]
            assert "391048197" in ui_records["row4_detail"] and "339706112" in ui_records["row4_detail"]
            assert ui_records["draft"] == "Q158 draft preserved"
            assert ui_records["cancel_disabled"] is False

            # MCP -> UI parity for raw FP32 row range, replay and public log.
            raw_meta = transcript["raw_import"]
            raw_range = transcript["raw_range"]["range"]
            assert ui_reverse["raw_id"] == raw_meta["artifact_id"]
            assert ui_reverse["raw_row8"]["offset"] == "212992"
            assert ui_reverse["raw_row8"]["length"] == "26624"
            assert ui_reverse["raw_row8"]["total_bytes"] == "292864"
            assert ui_reverse["raw_row8"]["range_sha256"] == raw_range["range_sha256"]
            assert ui_reverse["raw_row8"]["original_sha256"] == raw_meta["original_sha256"]
            assert base64.b64decode(transcript["raw_first"]["range"]["data_base64"]).hex() == "b5984abfa8f5b03e3ad786bfeee959bf"
            assert base64.b64decode(transcript["raw_last"]["range"]["data_base64"]).hex() == "e3ae7b3fb11780befea3a1be07c852bc"
            assert "b5 98 4a bf a8 f5 b0 3e 3a d7 86 bf ee e9 59 bf" in ui_reverse["raw_first"]["hex"]
            assert "e3 ae 7b 3f b1 17 80 be fe a3 a1 be 07 c8 52 bc" in ui_reverse["raw_last"]["hex"]
            assert len(ui_reverse["replay_rows"]) == 5
            assert ui_reverse["replay_rows"][2].find("201") >= 0 and ui_reverse["replay_rows"][3].find("202") >= 0
            assert transcript["replay_import"]["metadata"]["replay"]["synthetic"] is True
            log_view = transcript["log_import"]["metadata"]["public_log"]
            assert ui_reverse["log"]["format"] == "public_log.v1"
            assert ui_reverse["log"]["parent"] == log_view["parent_log_sha256"]
            assert ui_reverse["log"]["excerpt"] == log_view["excerpt_sha256"]
            assert len(ui_reverse["log"]["rows"]) == 4
            assert "token_timeline" in ui_reverse["log"]["missing"]
            assert ui_final["draft"] == "Q158 draft preserved"
            assert ui_final["counts"]["arm"] == 1 and ui_final["counts"]["chat"] == 1
            assert ui_final["counts"]["cancel"] == 0
            assert ui_final["counts"]["artifactImport"] == 3
            assert ui_final["exceptions"] == 0 and ui_final["console_errors"] == 0
            assert desktop_shot.is_file() and desktop_shot.stat().st_size > 1000
            assert desktop_range_shot.is_file() and desktop_range_shot.stat().st_size > 1000
            assert mobile_shot.is_file() and mobile_shot.stat().st_size > 1000
            assert mobile_range_shot.is_file() and mobile_range_shot.stat().st_size > 1000
            # The held run completed successfully after release; imports never cancelled it.
            with httpx.Client(base_url=fixture.origin, trust_env=False, timeout=10) as client:
                final = wait_chat_read(
                    client,
                    fixture,
                    ui_final["live"]["run_id"],
                    lambda v: v["complete"],
                    timeout=8.0,
                )
                assert final["state"] == "succeeded"
                assert final["delivery_status"] == "complete"
            assert len(ledger) == 1 and ledger[0]["gen_count"] == 1 and ledger[0]["reaped"] is True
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
            "ui_tiny": ui_tiny,
            "ui_mobile": ui_mobile,
            "ui_records": ui_records,
            "ui_reverse": ui_reverse,
            "ui_final": ui_final,
            "cleanup": cleanup_post,
            "ledger": ledger,
            "network": network,
            "screenshot_desktop_bytes": desktop_shot.stat().st_size if desktop_shot.is_file() else 0,
            "screenshot_desktop_range_bytes": desktop_range_shot.stat().st_size
            if desktop_range_shot.is_file()
            else 0,
            "screenshot_mobile_bytes": mobile_shot.stat().st_size if mobile_shot.is_file() else 0,
            "screenshot_mobile_range_bytes": mobile_range_shot.stat().st_size
            if mobile_range_shot.is_file()
            else 0,
        }
