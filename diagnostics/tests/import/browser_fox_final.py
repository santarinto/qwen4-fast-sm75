"""Q4SM-158 final Fox findings browser harness: prompt provenance and 19-diag label."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx

from diagnostics.tests.harness.support import (
    PREVIEW_PORTS,
    free_loopback_port,
    node_binary,
    start_chrome,
    stop_chrome,
)
try:
    from .support import RESEARCH_ROOT, pinned_bytes
except ImportError:  # unittest discover -s diagnostics/tests/import
    from support import RESEARCH_ROOT, pinned_bytes
from diagnostics.tests.q166.support import start_chat_fixture
from diagnostics.tests.slice.support import (
    REPO_ROOT,
    fake_iq_processes,
    temp_workdir,
)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_fox_final_browser(evidence_dir: Path | None = None) -> dict[str, Any]:
    debug_port = free_loopback_port(PREVIEW_PORTS)
    with temp_workdir("q158-fox-final-ui-") as td:
        sandbox = td / "sandbox"
        sandbox.mkdir()
        sync_dir = td / "sync"
        sync_dir.mkdir()
        records9 = pinned_bytes("records")
        sidecar_bytes = pinned_bytes("sidecar")
        sidecar = json.loads(sidecar_bytes)
        changed = json.loads(sidecar_bytes)
        changed["batch9"]["prompt"] = "333," + changed["batch9"]["prompt"].split(",", 1)[1]
        records19_path = (
            RESEARCH_ROOT
            / "muse-glimmer-92-bottlenecks/control/raw/root/run/19-diag/records.json"
        )
        if not records19_path.is_file():
            raise AssertionError(f"pinned 19-diag records missing at {records19_path}")
        records19 = records19_path.read_bytes()
        (sandbox / "records9.json").write_bytes(records9)
        (sandbox / "records19.json").write_bytes(records19)
        (sandbox / "changed-sidecar.json").write_text(
            json.dumps(changed, separators=(",", ":")), encoding="utf-8"
        )
        (sandbox / "sidecar19.json").write_bytes(sidecar_bytes)
        desktop_shot = (evidence_dir / "fox-final-desktop.png") if evidence_dir else (td / "fox-final-desktop.png")
        mobile_shot = (evidence_dir / "fox-final-mobile-390.png") if evidence_dir else (td / "fox-final-mobile-390.png")
        if evidence_dir:
            evidence_dir.mkdir(parents=True, exist_ok=True)
        with start_chat_fixture(td / "svc") as fixture:
            chrome = start_chrome(td / "chrome-profile", debug_port)
            node_proc: subprocess.Popen[str] | None = None
            node_stdout = ""
            node_stderr = ""
            try:
                node_proc = subprocess.Popen(
                    [
                        node_binary(),
                        str(REPO_ROOT / "web/tests/diagnostics/import_fox_final_cdp.mjs"),
                        "--cdp-port",
                        str(debug_port),
                        "--url",
                        fixture.origin,
                        "--sync-dir",
                        str(sync_dir),
                        "--sandbox-dir",
                        str(sandbox),
                        "--chat-token",
                        fixture.chat_token,
                        "--screenshot-desktop",
                        str(desktop_shot),
                        "--screenshot-mobile",
                        str(mobile_shot),
                    ],
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                stdout, stderr = node_proc.communicate(timeout=45)
                node_stdout, node_stderr = stdout, stderr
                if node_proc.returncode != 0:
                    raise AssertionError(
                        f"fox final CDP failed rc={node_proc.returncode}: "
                        f"{stderr[-3000:]} {stdout[-3000:]}"
                    )
                if "ALL_Q158_FOX_FINAL_UI_CHECKS_PASS" not in stdout:
                    raise AssertionError(f"fox final CDP missing pass marker: {stdout[-2000:]}")
            finally:
                if node_proc is not None and node_proc.poll() is None:
                    node_proc.kill()
                    try:
                        node_proc.communicate(timeout=5)
                    except Exception:
                        pass
                cleanup = stop_chrome(chrome, td / "chrome-profile")
                if evidence_dir:
                    (evidence_dir / "fox-final-cdp.log").write_text(
                        node_stdout + ("\n--- stderr ---\n" + node_stderr if node_stderr else ""),
                        encoding="utf-8",
                    )
                    _write_json(evidence_dir / "fox-final-cleanup.json", cleanup)
            ui_final = json.loads((sync_dir / "ui_fox_final.json").read_text(encoding="utf-8"))
            with httpx.Client(base_url=fixture.origin, trust_env=False, timeout=10) as client:
                listed = client.get(
                    fixture.base_url + "/artifacts",
                    headers=fixture.headers(),
                    params={"limit": "100"},
                )
                assert listed.status_code == 200, listed.text
                artifacts = listed.json()["items"]
            assert len(artifacts) == 2, len(artifacts)
            by_n = {
                item["metadata"]["q92_records"]["n"]: item
                for item in artifacts
                if item["format"] == "q92.records.v1"
            }
            assert set(by_n) == {"9", "19"}, set(by_n)
            item9 = by_n["9"]
            item19 = by_n["19"]
            assert "declared by sidecar" in item9["coverage"]["summary"]
            assert "identity unverified" in item9["coverage"]["summary"]
            assert "declared_prompt_ids_identity_unverified" in item9["coverage"]["fields"]
            assert item9["metadata"]["q92_records"]["prompt_input_ids_provenance"] == "declared by sidecar, identity unverified"
            assert item9["metadata"]["q92_records"]["rows"][4]["input_ids"][0] == 200000
            assert item9["metadata"]["q92_records"]["rows"][5]["input_ids"][0] == 333
            assert item9["metadata"]["q92_records"]["rows"][5]["output_ids"] == [26, 10255, 2721]
            assert "Q92 19-diag recording" in item19["coverage"]["summary"]
            assert "Q92 9-diag recording" not in item19["coverage"]["summary"]
            assert item19["metadata"]["q92_records"]["n"] == "19"
            assert {row["input_count"] for row in item19["metadata"]["q92_records"]["rows"]} == {19}
            assert item19["metadata"]["q92_records"]["prompt_input_ids_provenance"] == "declared by sidecar, identity unverified"
            assert ui_final["import_posts"] == 2
            assert ui_final["draft"] == "Q158 final draft preserved"
            assert ui_final["exceptions"] == 0 and ui_final["console_errors"] == 0
            assert desktop_shot.is_file() and desktop_shot.stat().st_size > 1000
            assert mobile_shot.is_file() and mobile_shot.stat().st_size > 1000
        cleanup_post = {
            "chrome_leftover_processes": cleanup.get("chrome_leftover_processes", []),
            "fake_iq_child_processes_left": fake_iq_processes(),
        }
        if cleanup_post["chrome_leftover_processes"] or cleanup_post["fake_iq_child_processes_left"]:
            raise AssertionError(f"cleanup leftovers: {cleanup_post}")
        summary = {
            "returncode": node_proc.returncode if node_proc else None,
            "stdout": node_stdout,
            "stderr": node_stderr,
            "ui_final": ui_final,
            "artifacts": [
                {
                    "artifact_id": item["artifact_id"],
                    "format": item["format"],
                    "n": item["metadata"]["q92_records"]["n"],
                    "coverage_summary": item["coverage"]["summary"],
                    "coverage_fields": item["coverage"]["fields"],
                    "prompt_input_ids_provenance": item["metadata"]["q92_records"]["prompt_input_ids_provenance"],
                    "row5_input_ids": item["metadata"]["q92_records"]["rows"][5]["input_ids"],
                    "row5_output_ids": item["metadata"]["q92_records"]["rows"][5]["output_ids"],
                }
                for item in artifacts
            ],
            "cleanup": cleanup_post,
            "screenshot_desktop_bytes": desktop_shot.stat().st_size,
            "screenshot_mobile_bytes": mobile_shot.stat().st_size,
        }
        if evidence_dir:
            _write_json(evidence_dir / "fox-final-summary.json", summary)
        return summary
