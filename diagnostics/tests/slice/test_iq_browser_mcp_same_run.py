"""One-run IQ browser/MCP parity test: browser starts fake IQ run, MCP observes token before DONE, exact final IDs."""
from __future__ import annotations

import unittest

from diagnostics.tests.slice.browser_iq_handshake import run_browser_iq_handshake


class IqUiMcpSameRunTests(unittest.TestCase):
    def test_browser_and_mcp_observe_same_fake_iq_run_before_done_and_exact_final_ids(self) -> None:
        result = run_browser_iq_handshake(None)
        self.assertEqual(result["returncode"], 0)
        self.assertIn("ALL_IQ_LAB_CDP_CHECKS_PASS", result["log"])
        self.assertIn("PASS real stdio MCP observed token before DONE on same IQ run", result["log"])
        self.assertIn("PASS UI result shows exact two final fake IQ output IDs", result["log"])
        transcript = result["transcript"]
        before = transcript["mcp_before_done"]
        final = transcript["mcp_final"]
        self.assertEqual(before["run_id"], final["run_id"])
        self.assertEqual(before["token_ids"], [201])
        self.assertFalse(before["complete"])
        self.assertFalse(before["terminal"])
        self.assertEqual(before["event_kinds"], ["state", "state", "token"])
        self.assertEqual(final["state"], "succeeded")
        self.assertEqual(final["input_ids"], [101, 102, 103])
        self.assertEqual(final["output_ids"], [201, 202])
        self.assertEqual(final["event_kinds"], ["state", "state", "token", "token", "state"])
        self.assertEqual([t["token_id"] for t in final["tokens"]], [201, 202])
        self.assertEqual([t["position"] for t in final["tokens"]], [3, 4])
        cleanup = result["cleanup"]
        self.assertEqual(cleanup["chrome_leftover_processes"], [])
        self.assertEqual(cleanup["fake_iq_child_processes_left"], [])
        self.assertFalse(cleanup["service_port_reused_preview_port"])
        self.assertTrue(cleanup["service_endpoint_removed"])
        self.assertTrue(cleanup["service_capability_removed"])
        self.assertGreater(result["screenshot_bytes"], 1000)
        self.assertGreaterEqual(cleanup["mcp_handshake_calls"], 5)
        self.assertGreaterEqual(cleanup["cdp_checks_passed"], 20)


if __name__ == "__main__":
    unittest.main()
