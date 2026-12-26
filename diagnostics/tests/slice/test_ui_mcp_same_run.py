"""One-run UI/MCP parity test: UI start -> MCP observe while blocked -> complete -> MCP start -> UI cancel."""
from __future__ import annotations

import unittest

from diagnostics.tests.slice.browser_handshake import run_browser_mcp_handshake


class UIMcpSameRunTests(unittest.TestCase):
    def test_ui_start_mcp_observe_reverse_mcp_start_ui_cancel(self) -> None:
        result = run_browser_mcp_handshake(None)
        self.assertEqual(result["returncode"], 0)
        self.assertIn("ALL_LAB_CDP_CHECKS_PASS", result["log"])
        self.assertIn("PASS real stdio MCP observed same UI run before terminal", result["log"])
        self.assertIn("PASS reverse run started through MCP held at token1 before UI cancel", result["log"])
        self.assertIn("PASS UI displays retention gap and supplied recovery cursor", result["log"])
        self.assertIn("PASS UI gap recovery used recovery_cursor 7", result["log"])
        self.assertIn("PASS UI shows retained events 8..15 without duplicates after gap recovery", result["log"])
        transcript = result["transcript"]
        self.assertTrue(transcript["ui_started_run"]["run_id"].startswith("run_"))
        self.assertTrue(transcript["reverse_started_run"]["run_id"].startswith("run_"))
        self.assertNotEqual(transcript["ui_started_run"]["run_id"], transcript["reverse_started_run"]["run_id"])
        self.assertGreaterEqual(len(transcript["calls"]), 7)
        cleanup = result["cleanup"]
        self.assertEqual(cleanup["chrome_leftover_processes"], [])
        self.assertFalse(cleanup["service_port_reused_preview_port"])
        self.assertTrue(cleanup["service_endpoint_removed"])
        self.assertTrue(cleanup["service_capability_removed"])
        self.assertGreater(result["screenshot_desktop_bytes"], 1000)
        self.assertGreater(result["screenshot_mobile_bytes"], 1000)


if __name__ == "__main__":
    unittest.main()
