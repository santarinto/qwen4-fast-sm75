"""Q4SM-158 Fox repair browser harness: explicit FP32 layer and range selection races."""
from __future__ import annotations

import json
import struct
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
    from .support import pinned_bytes, tiny_q4lg_bytes
except ImportError:  # unittest discover -s diagnostics/tests/import
    from support import pinned_bytes, tiny_q4lg_bytes
from diagnostics.tests.q166.support import start_chat_fixture
from diagnostics.tests.slice.support import (
    REPO_ROOT,
    fake_iq_processes,
    temp_workdir,
)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_fox_fixes_browser(evidence_dir: Path | None = None) -> dict[str, Any]:
    debug_port = free_loopback_port(PREVIEW_PORTS)
    with temp_workdir("q158-fox-ui-") as td:
        sandbox = td / "sandbox"
        sandbox.mkdir()
        sync_dir = td / "sync"
        sync_dir.mkdir()
        (sandbox / "synthetic.bin").write_bytes(struct.pack("<ff", 3.0, -1.0))
        (sandbox / "tiny.q4lg").write_bytes(tiny_q4lg_bytes())
        # Verify pinned tiny q4lg still matches the published digest through support.
        self_tiny = tiny_q4lg_bytes()
        assert len(self_tiny) == 28 and self_tiny == pinned_bytes("tiny_q4lg")
        desktop_shot = (evidence_dir / "fox-ui-desktop.png") if evidence_dir else (td / "fox-ui-desktop.png")
        mobile_shot = (evidence_dir / "fox-ui-mobile-390.png") if evidence_dir else (td / "fox-ui-mobile-390.png")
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
                        str(REPO_ROOT / "web/tests/diagnostics/import_fox_fixes_cdp.mjs"),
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
                        f"fox fixes CDP failed rc={node_proc.returncode}: "
                        f"{stderr[-3000:]} {stdout[-3000:]}"
                    )
                if "ALL_Q158_FOX_FIX_UI_CHECKS_PASS" not in stdout:
                    raise AssertionError(f"fox fixes CDP missing pass marker: {stdout[-2000:]}")
            finally:
                if node_proc is not None and node_proc.poll() is None:
                    node_proc.kill()
                    try:
                        node_proc.communicate(timeout=5)
                    except Exception:
                        pass
                cleanup = stop_chrome(chrome, td / "chrome-profile")
                if evidence_dir:
                    (evidence_dir / "fox-ui-cdp.log").write_text(
                        node_stdout + ("\n--- stderr ---\n" + node_stderr if node_stderr else ""),
                        encoding="utf-8",
                    )
                    _write_json(evidence_dir / "fox-ui-cleanup.json", cleanup)
            ui_fox = json.loads((sync_dir / "ui_fox.json").read_text(encoding="utf-8"))
            with httpx.Client(base_url=fixture.origin, trust_env=False, timeout=10) as client:
                listed = client.get(fixture.base_url + "/artifacts", headers=fixture.headers(), params={"limit": "100"})
                assert listed.status_code == 200, listed.text
                artifacts = listed.json()["items"]
            fp32_layers = [
                item["parts"][0]["mapping"]["layer"]
                for item in artifacts
                if item["format"] == "q92.fp32_rows.v1"
            ]
            q4lg_count = sum(1 for item in artifacts if item["format"] == "q4lg.v1")
            assert sorted(fp32_layers) == [0, 7, 7], fp32_layers
            assert q4lg_count == 1, q4lg_count
            assert len(artifacts) == 4, len(artifacts)
            assert ui_fox["draft"] == "Q158 fixes draft preserved"
            assert ui_fox["failures"] == [], ui_fox["failures"]
            assert ui_fox["exceptions"] == 0 and ui_fox["console_errors"] == 0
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
            "ui_fox": ui_fox,
            "artifacts": [
                {
                    "artifact_id": item["artifact_id"],
                    "format": item["format"],
                    "mapping": item["parts"][0].get("mapping"),
                    "source": item["source"],
                }
                for item in artifacts
            ],
            "fp32_layers": sorted(fp32_layers),
            "q4lg_count": q4lg_count,
            "cleanup": cleanup_post,
            "screenshot_desktop_bytes": desktop_shot.stat().st_size,
            "screenshot_mobile_bytes": mobile_shot.stat().st_size,
        }
        if evidence_dir:
            _write_json(evidence_dir / "fox-ui-summary.json", summary)
        return summary
