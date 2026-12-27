"""Q4SM-158 final Fox findings real-browser desktop/390 regression."""
from __future__ import annotations

import unittest

try:
    from .browser_fox_final import run_fox_final_browser
except ImportError:  # unittest discover -s diagnostics/tests/import
    from browser_fox_final import run_fox_final_browser


class FoxFinalBrowserTests(unittest.TestCase):
    def test_desktop_390_sidecar_provenance_and_19_diag_label(self) -> None:
        result = run_fox_final_browser(None)
        self.assertEqual(result["returncode"], 0)
        self.assertIn("ALL_Q158_FOX_FINAL_UI_CHECKS_PASS", result["stdout"])
        for marker in (
            "desktop coverage labels declared sidecar prompts",
            "desktop coverage labels identity unverified",
            "desktop parsed preview labels declared sidecar prompts",
            "desktop parsed preview labels identity unverified",
            "desktop row 4 labels sidecar prompt provenance",
            "desktop row 5 labels sidecar prompt provenance",
            "desktop row 4 retains declared input and measured output values",
            "desktop row 5 retains changed declared prompt and measured output",
            "desktop measured count and missing evidence remain",
            "desktop row 5 detail labels declared sidecar prompt provenance",
            "desktop row 5 detail keeps measured outputs",
            "390px coverage derives 19-diag label from validated width",
            "390px coverage no longer hardcodes 9-diag",
            "390px coverage labels sidecar provenance",
            "390px parsed preview shows n=19 and sidecar provenance",
            "390px row 5 labels sidecar provenance",
            "390px row 5 keeps measured 19-diag outputs",
            "390px preserves draft",
            "no uncaught browser exceptions",
            "no browser console errors",
        ):
            self.assertIn(marker, result["stdout"], f"missing fox final browser marker: {marker}")
        self.assertEqual(result["cleanup"]["chrome_leftover_processes"], [])
        self.assertEqual(result["cleanup"]["fake_iq_child_processes_left"], [])
        self.assertGreater(result["screenshot_desktop_bytes"], 1000)
        self.assertGreater(result["screenshot_mobile_bytes"], 1000)
        self.assertEqual(len(result["artifacts"]), 2)


if __name__ == "__main__":
    unittest.main()
