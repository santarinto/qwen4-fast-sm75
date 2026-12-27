"""Q4SM-158 Fox repair real-browser desktop/390 regression."""
from __future__ import annotations

import unittest

try:
    from .browser_fox_fixes import run_fox_fixes_browser
except ImportError:  # unittest discover -s diagnostics/tests/import
    from browser_fox_fixes import run_fox_fixes_browser


class FoxBrowserFixTests(unittest.TestCase):
    def test_desktop_390_explicit_layer_and_delayed_range_selection(self) -> None:
        result = run_fox_fixes_browser(None)
        self.assertEqual(result["returncode"], 0)
        self.assertIn("ALL_Q158_FOX_FIX_UI_CHECKS_PASS", result["stdout"])
        for marker in (
            "desktop blank layer sends zero POST",
            "desktop blank layer shows explicit layer error",
            "desktop whitespace layer sends zero POST",
            "desktop whitespace layer shows explicit layer error",
            "desktop explicit layer 0 sends one POST",
            "desktop explicit layer 0 persisted as 0",
            "desktop explicit layer 7 sends one POST",
            "desktop explicit layer 7 persisted as 7",
            "390px blank layer sends zero POST",
            "390px blank layer shows explicit layer error",
            "390px whitespace layer sends zero POST",
            "390px whitespace layer shows explicit layer error",
            "390px missing mapping sends zero POST",
            "390px missing mapping shows mapping error",
            "390px explicit layer 7 sends one POST",
            "390px explicit layer 7 persisted as 7",
            "delayed old range success keeps newer fp32 selection",
            "delayed old range success shows no range result for newer selection",
            "delayed old range failure keeps newer fp32 selection",
            "delayed old range failure does not show error on newer selection",
            "delayed old range failure does not show stale range result",
            "delayed old range success clears stale busy state",
            "delayed old range failure clears stale busy state",
            "no uncaught browser exceptions",
            "no browser console errors",
        ):
            self.assertIn(marker, result["stdout"], f"missing fox browser marker: {marker}")
        self.assertEqual(result["fp32_layers"], [0, 7, 7])
        self.assertEqual(result["q4lg_count"], 1)
        self.assertEqual(result["cleanup"]["chrome_leftover_processes"], [])
        self.assertEqual(result["cleanup"]["fake_iq_child_processes_left"], [])
        self.assertGreater(result["screenshot_desktop_bytes"], 1000)
        self.assertGreater(result["screenshot_mobile_bytes"], 1000)


if __name__ == "__main__":
    unittest.main()
