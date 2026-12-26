"""Offline actual-shell identity/placeholder checks.

Covers backend-confirmed model display and outgoing request model, stale health
responses, delayed success/error ordering, explicit unload/degraded/unavailable,
cold 503/offline, 401, transport failures, optional telemetry absence, and the
explicit fixture-only Inspector gate through the real shell entry.
"""
from __future__ import annotations

import json
import os
import subprocess
import unittest
from pathlib import Path

from diagnostics.tests.harness.support import (
    PREVIEW_PORTS,
    free_loopback_port,
    node_binary,
    start_chrome,
    start_fixture,
    stop_chrome,
)
from diagnostics.tests.slice.support import REPO_ROOT, temp_workdir


class WorkbenchPlaceholderTests(unittest.TestCase):
    def test_identity_freshness_and_generic_fallback_through_actual_shell(self) -> None:
        debug_port = free_loopback_port(PREVIEW_PORTS)
        with temp_workdir("q4sm-workbench-placeholder-") as td:
            out_file = td / "placeholder.json"
            profile = td / "chrome-profile"
            with start_fixture(td, inspector_signal=False) as fixture:
                chrome = start_chrome(profile, debug_port)
                node_proc = None
                try:
                    node_proc = subprocess.Popen(
                        [
                            node_binary(),
                            str(REPO_ROOT / "web/tests/diagnostics/workbench_placeholder_cdp.mjs"),
                            "--cdp-port",
                            str(debug_port),
                            "--url",
                            fixture.origin + "/",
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
            log = stdout + ("\n--- stderr ---\n" + stderr if stderr else "")
            self.assertEqual(node_proc.returncode, 0, log[-6000:])
            self.assertIn("ALL_WORKBENCH_PLACEHOLDER_CHECKS_PASS", stdout)
            for marker in (
                "loaded fixture: placeholder is \"Message qwen4-35b-a3b…\"",
                "loaded fixture: old hardcoded label is gone",
                "loaded fixture: unrelated health metadata maxSeq preserved",
                "loaded fixture: outgoing request model is \"qwen4-35b-a3b\"",
                "cold A: placeholder is \"Message model-alpha…\"",
                "valid switch B: placeholder is \"Message model-beta…\"",
                "valid switch B: outgoing request model is \"model-beta\"",
                "A to unavailable: placeholder is \"Message…\"",
                "A to unavailable: outgoing request model is \"qwen4-35b-a3b\"",
                "recovery B: placeholder is \"Message model-beta…\"",
                "stale health A ignored after B: placeholder is \"Message model-beta…\"",
                "stale health A ignored after B: request model is \"model-beta\"",
                "stale health A ignored after B: outgoing request model is \"model-beta\"",
                "telemetry B completes after health A: placeholder is \"Message model-beta…\"",
                "delayed health A ignored after unload: placeholder is \"Message…\"",
                "delayed health A ignored after unload: request model is \"qwen4-35b-a3b\"",
                "delayed-failure-after-b-http-503: stale failure ignored: placeholder is \"Message model-beta…\"",
                "delayed-failure-after-b-transport: stale failure ignored: placeholder is \"Message model-beta…\"",
                "case-telemetry-status-degraded-with-model-z after: placeholder is \"Message…\"",
                "degraded model Z never reaches outgoing request model",
                "case-telemetry-status-ok-no-model after: placeholder is \"Message…\"",
                "case-telemetry-status-ok-no-model after: online is true",
                "case-telemetry-401 after: badge is \"auth required\"",
                "case-telemetry-transport-failure after: placeholder is \"Message…\"",
                "three 503 unavailable: placeholder is \"Message…\"",
                "three 503 unavailable: online is false",
                "telemetry 404 keeps A online: placeholder is \"Message model-alpha…\"",
                "bare liveness neutral online: placeholder is \"Message…\"",
                "cold-503-both: online is false",
                "cold-503-both: placeholder is \"Message…\"",
                "cold-401: badge is \"auth required\"",
                "cold-transport: placeholder is \"Message…\"",
                "neutral queue placeholder while busy",
                "placeholder test: no uncaught browser exceptions",
            ):
                self.assertIn(marker, stdout, f"missing placeholder marker: {marker}")
            evidence = json.loads(out_file.read_text(encoding="utf-8"))
            evidence_copy = os.environ.get("Q4SM_WORKBENCH_PLACEHOLDER_EVIDENCE")
            if evidence_copy:
                Path(evidence_copy).write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            phases = evidence["phases"]
            self.assertEqual(phases["fixture_loaded"]["placeholder"], "Message qwen4-35b-a3b…")
            self.assertEqual(phases["valid_switch_b"]["placeholder"], "Message model-beta…")
            self.assertEqual(phases["valid_switch_b"]["model"], "model-beta")
            self.assertEqual(phases["stale_health_after_b"]["placeholder"], "Message model-beta…")
            self.assertEqual(phases["stale_health_after_b"]["model"], "model-beta")
            self.assertEqual(phases["delayed_success_after_unload"]["placeholder"], "Message…")
            self.assertEqual(phases["delayed_success_after_unload"]["model"], "qwen4-35b-a3b")
            self.assertEqual(phases["telemetry-status-degraded-with-model-z"]["model"], "qwen4-35b-a3b")
            self.assertEqual(phases["telemetry-status-degraded-with-model-z"]["placeholder"], "Message…")
            self.assertFalse(phases["telemetry-status-degraded-with-model-z"]["online"])
            self.assertEqual(phases["telemetry_404_optional"]["placeholder"], "Message model-alpha…")
            self.assertTrue(phases["telemetry_404_optional"]["online"])
            self.assertEqual(phases["cold-503-both"]["placeholder"], "Message…")
            self.assertEqual(phases["cold-503-both"]["model"], "qwen4-35b-a3b")
            self.assertFalse(phases["cold-503-both"]["online"])
            self.assertEqual(phases["cold-401"]["badge"], "auth required")
            self.assertEqual(phases["cold-transport"]["placeholder"], "Message…")
            self.assertEqual(chrome_cleanup["chrome_leftover_processes"], [])
            self.assertFalse((fixture.runtime_dir / "endpoint.json").exists())


if __name__ == "__main__":
    unittest.main()
