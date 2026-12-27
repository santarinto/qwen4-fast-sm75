"""Unittest wrapper for Q4SM-166 browser + SDK MCP live causality proof."""
from __future__ import annotations

import unittest

from diagnostics.tests.q166.browser_chat_binding import run_chat_binding_browser


class ChatBindingBrowserMcpTests(unittest.TestCase):
    def test_desktop_390_live_causality_binding_parity_and_reverse_ui_cancel(self) -> None:
        result = run_chat_binding_browser(None)
        self.assertEqual(result["returncode"], 0)
        self.assertIn("ALL_Q166_CHAT_BINDING_BROWSER_CHECKS_PASS", result["stdout"])
        for marker in (
            "Test exposes configured fixture identity, generation, preset and input IDs",
            "boot sends zero diagnostics, lab bootstrap or Inspector asset requests",
            "Models panel shows configured CPU fixture and explicit unavailable Muse without pretend Load",
            "Profile off adds zero diagnostic traffic to Send",
            "390px model bar and Test settings visible",
            "bound assistant message exposes run and chat IDs",
            "browser holds at first token before DONE",
            "one CSRF-protected arm request without chat credential",
            "one armed chat POST carries chat credential and no diagnostic CSRF",
            "Inspector bound live run token 201 before DONE",
            "Inspector displays bounded reply deltas for token 201 and 202",
            "390px Inspector sheet fills viewport",
            "390px sheet close returns focus to the exact Inspect trigger",
            "Inspector observes MCP-started run token 201 before cancel",
            "UI cancel reconciles MCP-started run to cancelled without fabricating 202",
            "two bound sends produced exactly two reaped children with one GEN each",
        ):
            self.assertIn(marker, result["stdout"], f"missing browser evidence marker: {marker}")
        transcript = result["transcript"]
        self.assertEqual(len(transcript["tools"]), 10)
        self.assertFalse(transcript["mcp_before_done"]["terminal"])
        self.assertFalse(transcript["mcp_before_done"]["delivery_complete"])
        self.assertEqual(transcript["mcp_before_done"]["token_ids_before_done"], [201])
        self.assertEqual(transcript["mcp_final"]["chat_read"]["delivery_status"], "complete")
        self.assertEqual(transcript["mcp_final"]["result"]["result"]["output_ids"], [201, 202])
        reverse = transcript["reverse"]
        self.assertEqual(reverse["mcp_final"]["result"]["result"]["state"], "cancelled")
        self.assertEqual(reverse["mcp_final"]["result"]["result"]["output_ids"], [201])
        self.assertFalse(reverse["mcp_final"]["chat_read"]["delivery_complete"])
        checks = result["network"]["checks"]
        self.assertEqual(checks["uncaught_exceptions"], 0)
        self.assertEqual(checks["console_errors"], 0)
        self.assertTrue(checks["profile_off_zero_diagnostics"])
        self.assertTrue(checks["live_causality_browser_before_done"])
        self.assertEqual(result["cleanup"]["chrome_leftover_processes"], [])
        self.assertEqual(result["cleanup"]["fake_iq_child_processes_left"], [])
        self.assertGreater(result["screenshot_desktop_bytes"], 1000)
        self.assertGreater(result["screenshot_mobile_bytes"], 1000)


if __name__ == "__main__":
    unittest.main()
