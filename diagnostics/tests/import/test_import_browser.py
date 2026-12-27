"""Q4SM-158 real offline browser/390px import + SDK MCP parity regression."""
from __future__ import annotations

import unittest

try:
    from .browser_import import run_import_browser
except ImportError:
    from browser_import import run_import_browser


class ImportBrowserMcpTests(unittest.TestCase):
    def test_desktop_390_import_viewer_range_and_mcp_parity(self) -> None:
        result = run_import_browser(None)
        self.assertEqual(result["returncode"], 0)
        self.assertIn("ALL_Q158_IMPORT_BROWSER_CHECKS_PASS", result["stdout"])
        for marker in (
            "live selection and cancel binding verified",
            "Import recording panel present",
            "private upload destination visible",
            "no artifact upload before explicit Import",
            "row 4 renders measured inputs, outputs and raw ns values",
            "row 5 renders B history and values",
            "row 4 shows separate host_ns and device_overlay_ns bins",
            "390px preserves draft during import",
            "390px preserves live selection and cancel binding",
            "390px q4lg UI shows 28 bytes",
            "390px q4lg UI shows -0.0 raw bits",
            "390px q4lg UI range digest matches 28-byte source",
            "390px preserves draft after import and range",
            "390px preserves live selection and cancel binding after import and range",
            "390px import screenshot captured",
            "390px import range screenshot captured",
            "desktop import range screenshot captured",
            "reopening import does not request a chat arm",
            "reopening import does not start or replay a chat run",
            "reopening import does not cancel a run",
            "raw row 8 full-row range digest matches",
            "raw row 8 first 16 bytes shown",
            "raw row 8 last 16 bytes shown",
            "replay events/result/synthetic origin shown",
            "public log rows and distinct parent/excerpt digests shown",
            "no cancel requests during import/reopen (0)",
        ):
            self.assertIn(marker, result["stdout"], f"missing import browser evidence marker: {marker}")
        self.assertEqual(len(result["transcript"]["tools"]), 13)
        self.assertEqual(result["cleanup"]["chrome_leftover_processes"], [])
        self.assertEqual(result["cleanup"]["fake_iq_child_processes_left"], [])
        self.assertGreater(result["screenshot_desktop_bytes"], 1000)
        self.assertGreater(result["screenshot_desktop_range_bytes"], 1000)
        self.assertGreater(result["screenshot_mobile_bytes"], 1000)
        self.assertGreater(result["screenshot_mobile_range_bytes"], 1000)
        self.assertEqual(result["ledger"][0]["gen_count"], 1)
        self.assertTrue(result["ledger"][0]["reaped"])


if __name__ == "__main__":
    unittest.main()
