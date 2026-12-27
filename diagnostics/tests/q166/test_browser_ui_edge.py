"""Q4SM-166 browser edge scenarios: no signal, silent Stop, fault delivery."""
from __future__ import annotations

import unittest

from diagnostics.tests.q166.browser_ui_edge import run_chat_ui_edge


class ChatBindingBrowserEdgeTests(unittest.TestCase):
    def test_nosignal_q166_fixture_keeps_profile_disabled_and_zero_diagnostic_traffic(self) -> None:
        result = run_chat_ui_edge("nosignal")
        self.assertIn("ALL_Q166_NOSIGNAL_CHECKS_PASS", result["stdout"])
        self.assertEqual(result["edge"]["checks"]["diagnostics_traffic"], 0)
        self.assertEqual(result["cleanup"]["chrome_leftover_processes"], [])

    def test_silent_stop_cancels_bounded_marks_incomplete_and_fresh_admission(self) -> None:
        result = run_chat_ui_edge("stop")
        self.assertIn("ALL_Q166_STOP_CHECKS_PASS", result["stdout"])
        self.assertEqual(result["cancelled"]["state"], "cancelled")
        self.assertFalse(result["cancelled"]["delivery_complete"])
        self.assertFalse(result["cancelled"]["complete"])
        self.assertEqual(result["fresh"]["state"], "succeeded")
        self.assertEqual(result["fresh"]["delivery_status"], "complete")
        self.assertEqual([d["text"] for d in result["fresh"]["deltas"]], ["Hello", " world"])
        self.assertEqual(result["cleanup"]["chrome_leftover_processes"], [])

    def test_drop_done_after_compute_keeps_browser_incomplete_and_inspector_compute_success(self) -> None:
        result = run_chat_ui_edge("fault")
        self.assertIn("ALL_Q166_FAULT_CHECKS_PASS", result["stdout"])
        self.assertEqual(result["chat_read"]["state"], "succeeded")
        self.assertEqual(result["chat_read"]["generation_state"], "succeeded")
        self.assertEqual(result["chat_read"]["delivery_status"], "incomplete")
        self.assertFalse(result["chat_read"]["delivery_complete"])
        self.assertFalse(result["chat_read"]["complete"])
        self.assertEqual(result["chat_read"]["delivery_reason"], "edge_delivery_fault:drop_done_after_compute")
        self.assertEqual(result["result"]["result"]["output_ids"], [201, 202])
        self.assertEqual(result["edge"]["inspector"]["result_state"], "succeeded")
        self.assertIn('complete=false', result["edge"]["inspector"]["delivery_status"])
        self.assertEqual(result["cleanup"]["chrome_leftover_processes"], [])


if __name__ == "__main__":
    unittest.main()
