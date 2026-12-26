"""Q4SM-165 review-fix regressions: revision reconciliation and detach-safe refresh lifecycle."""
from __future__ import annotations

import unittest

from diagnostics.tests.harness.browser_harness import (
    run_harness_read_reconcile,
    run_harness_refresh_hold,
)


class Review165FixTests(unittest.TestCase):
    def test_completion_cancellation_and_paused_follow_between_reads_reconcile(self) -> None:
        result = run_harness_read_reconcile(None)
        log = result["stdout"]
        self.assertEqual(result["returncode"], 0)
        self.assertIn("ALL_INSPECTOR_READ_RECONCILE_CHECKS_PASS", log)
        for marker in (
            "completion: old events response held at after=3 before delivery",
            "completion: service finished at cursor 5 while old events response held",
            "completion: retry status response held for intermediate inspection",
            "completion: intermediate render shows explicit catching-up state",
            "completion: Cancel is disabled during catching-up",
            "completion: intermediate view retains previous consistent revision with no ready-success contradiction",
            "completion: terminal snapshot and final event cursor converge",
            "completion: terminal result [201,202] converges with snapshot/final cursor",
            "completion: catching-up clears and Cancel stays disabled once terminal",
            "cancellation: old events response held at after=3 before delivery",
            "cancellation: service reached cancelled while old events response held",
            "cancellation: retry status response held for intermediate inspection",
            "cancellation: intermediate render shows catching-up state",
            "cancellation: acknowledged cancellation does not regress to running",
            "cancellation: old running snapshot/events never regress acknowledged cancellation",
            "cancellation: terminal cancelled snapshot and cursor converge",
            "cancellation: partial result preserves only token 201",
            "cancellation: catching-up clears and Cancel remains disabled",
            "cancellation: final events show cancelling then cancelled",
            "cancellation: exactly one terminal event row",
            "old-result cancellation: old result response held from running revision",
            "old-result cancellation: held old result is not_ready/running",
            "old-result cancellation: Cancel acknowledged while old result held",
            "old-result cancellation: catching-up shown and Cancel disabled",
            "old-result cancellation: acknowledged cancellation never regressed to older running snapshot/result",
            "old-result cancellation: final cancelled events exact with one terminal",
            "result-hold completion: held status body is running cursor 3",
            "result-hold completion: fresh result response held after terminal events",
            "result-hold completion: held result body is ready succeeded [201,202]",
            "result-hold completion: catching-up shown while terminal events and result hold",
            "result-hold completion: Cancel disabled in same render as visible terminal event",
            "result-hold completion: fresh terminal event page is visible with complete cursor 5",
            "result-hold completion: older snapshot/result revision is explicitly marked catching up",
            "result-hold completion: next status held after failed result read",
            "result-hold completion: catching-up and Cancel disabled remain after failed result read",
            "result-hold completion: failed result read preserves terminal evidence without contradiction",
            "result-hold completion: catches-up then converges with Cancel disabled",
            "result-hold second cancel: old running status response held",
            "result-hold second cancel: held status body is running cursor 3",
            "result-hold second cancel: second authenticated fixture client cancellation accepted",
            "result-hold second cancel: ready cancelled result response held after terminal events",
            "result-hold second cancel: held result body is ready cancelled [201]",
            "result-hold second cancel: catching-up shown while terminal events and result hold",
            "result-hold second cancel: Cancel disabled in same render as visible terminal event",
            "result-hold second cancel: visible terminal event page shows cancelled complete cursor 5",
            "result-hold second cancel: older snapshot/result revision is explicitly marked catching up",
            "result-hold second cancel: convergence clears catch-up and keeps Cancel disabled",
            "result-hold second cancel: exactly one terminal cancelled event row",
            "paused follow: terminal snapshot and result reconcile while follow remains paused",
            "paused follow: event cursor/progress deliberately stays paused",
            "paused follow: no events read issued while follow paused",
            "resumed follow: final cursor and result converge consistently",
            "read reconciliation: no uncaught browser exceptions",
            "read reconciliation: no browser console errors",
        ):
            self.assertIn(marker, log, f"missing read reconcile marker: {marker}")
        evidence = result["evidence"]
        self.assertTrue(evidence["checks"]["completion"])
        self.assertTrue(evidence["checks"]["cancellation"])
        self.assertTrue(evidence["checks"]["no_regression"])
        self.assertTrue(evidence["checks"]["result_hold_completion"])
        self.assertTrue(evidence["checks"]["result_hold_second_cancel"])
        self.assertTrue(evidence["completion"]["intermediate"]["catching_up"])
        self.assertTrue(evidence["completion"]["intermediate"]["cancel_disabled"])
        self.assertEqual(evidence["completion"]["intermediate"]["state"], "running")
        self.assertEqual(evidence["completion"]["intermediate"]["cursor_after"], "3")
        self.assertEqual(evidence["completion"]["final"]["state"], "succeeded")
        self.assertEqual(evidence["completion"]["final"]["cursor_after"], "5")
        self.assertTrue(evidence["cancellation"]["intermediate"]["catching_up"])
        self.assertTrue(evidence["cancellation"]["intermediate"]["cancel_disabled"])
        self.assertNotEqual(evidence["cancellation"]["intermediate"]["state"], "running")
        self.assertEqual(evidence["cancellation"]["final"]["state"], "cancelled")
        self.assertEqual(evidence["cancellation"]["final"]["result_output_ids"], "201")
        old_cancel = evidence["cancellation_old_result"]
        self.assertTrue(old_cancel["intermediate"]["catching_up"])
        self.assertTrue(old_cancel["intermediate"]["cancel_disabled"])
        self.assertNotIn(old_cancel["intermediate"]["state"], ("running", "accepted"))
        self.assertEqual(old_cancel["intermediate"]["result_state"], "")
        self.assertEqual(old_cancel["final"]["state"], "cancelled")
        self.assertEqual(old_cancel["final"]["result_output_ids"], "201")
        self.assertEqual(old_cancel["held_old_result"]["body_status"], "not_ready")
        self.assertEqual(old_cancel["held_old_result"]["body_state"], "running")
        hold_complete = evidence["result_hold_completion"]
        self.assertTrue(hold_complete["intermediate"]["catching_up"])
        self.assertTrue(hold_complete["intermediate"]["cancel_disabled"])
        self.assertEqual(hold_complete["intermediate"]["cursor_after"], "5")
        self.assertEqual(hold_complete["intermediate"]["complete"], "true")
        self.assertEqual(hold_complete["intermediate"]["state"], "running")
        self.assertTrue(hold_complete["after_failed_read"]["catching_up"])
        self.assertTrue(hold_complete["after_failed_read"]["cancel_disabled"])
        self.assertEqual(hold_complete["after_failed_read"]["cursor_after"], "5")
        self.assertEqual(hold_complete["final"]["state"], "succeeded")
        self.assertEqual(hold_complete["final"]["result_output_ids"], "201, 202")
        hold_cancel = evidence["result_hold_second_cancel"]
        self.assertTrue(hold_cancel["intermediate"]["catching_up"])
        self.assertTrue(hold_cancel["intermediate"]["cancel_disabled"])
        self.assertEqual(hold_cancel["intermediate"]["cursor_after"], "5")
        self.assertEqual(hold_cancel["intermediate"]["complete"], "true")
        self.assertEqual(hold_cancel["intermediate"]["state"], "running")
        self.assertEqual(hold_cancel["final"]["state"], "cancelled")
        self.assertEqual(hold_cancel["final"]["result_output_ids"], "201")
        self.assertEqual(evidence["follow_paused"]["events_before_release"], evidence["follow_paused"]["events_after_release"])
        self.assertEqual(evidence["follow_paused"]["paused"]["cursor_after"], "3")
        self.assertEqual(evidence["follow_paused"]["resumed"]["cursor_after"], "5")
        self.assertEqual(evidence["follow_paused"]["resumed"]["complete"], "true")
        self.assertGreaterEqual(len(evidence["fetch"]["held"]), 4)
        cleanup = result["cleanup"]
        self.assertEqual(cleanup["chrome_leftover_processes"], [])
        self.assertEqual(cleanup["fake_iq_child_processes_left"], [])
        self.assertTrue(cleanup["service_endpoint_removed"])
        self.assertTrue(cleanup["service_capability_removed"])
        self.assertGreaterEqual(result["checks_passed"], 45)

    def test_manual_and_poststart_refresh_holds_close_reopen_late_auth_success(self) -> None:
        result = run_harness_refresh_hold(None)
        log = result["stdout"]
        self.assertEqual(result["returncode"], 0)
        self.assertIn("ALL_INSPECTOR_REFRESH_HOLD_CHECKS_PASS", log)
        for marker in (
            "manual: Refresh list response held at Response stage",
            "manual: held Refresh fetch is aborted on close",
            "manual: zero hidden diagnostics polling while closed",
            "manual: MCP started a fresh run while Inspector closed",
            "manual: reopen issued fresh list read while old response held",
            "manual: fresh MCP run remains visible while old response stays paused",
            "poststart: post-start list response held after run_start POST",
            "poststart: held list read is aborted on close",
            "poststart: zero hidden diagnostics polling while closed",
            "poststart: reopen issued fresh list read while old response held",
            "poststart: fresh MCP run remains visible while old response stays paused",
            "one outstanding runs_list read across close/reopen holds (max=1)",
            "probe success: stale fetch still pending across reopen",
            "probe success: stale response cannot overwrite fresh list state",
            "probe auth: stale fetch still pending across reopen",
            "probe auth: stale failure cannot invalidate new session",
            "probe auth: stale 401 handler cannot reset session or replace list",
            "stale auth probe: exactly one deliberate Start POST",
            "stale auth probe: deliberate Start carries valid CSRF and no chat credential",
            "stale auth probe: deliberate Start produces no action error",
            "stale auth probe: deliberate Start completes a fresh simulated run",
            "stale auth probe: deliberate Start requires no reconnect and session remains ready",
            "session remains usable for fresh list after stale auth error",
            "final close: zero hidden diagnostics polling",
            "refresh lifecycle: no implicit cancel request sent",
            "refresh lifecycle: exactly baseline, post-start and stale-auth-deliberate run_start mutations, no implicit mutation retry",
            "refresh lifecycle: one outstanding read per diagnostic key",
            "refresh lifecycle: no uncaught browser exceptions",
            "refresh lifecycle: no browser console errors",
        ):
            self.assertIn(marker, log, f"missing refresh hold marker: {marker}")
        evidence = result["evidence"]
        for key in (
            "manual_abort_on_close",
            "poststart_abort_on_close",
            "fresh_list_without_releasing_old",
            "late_success_ignored",
            "late_auth_ignored",
            "stale_auth_deliberate_start",
            "zero_hidden_polling",
        ):
            self.assertTrue(evidence["checks"][key], key)
        self.assertLessEqual(evidence["checks"]["max_list_outstanding"], 1)
        self.assertTrue(evidence["manual"]["old_request_aborted"])
        self.assertTrue(evidence["poststart"]["old_request_aborted"])
        self.assertTrue(evidence["manual"]["visible_after_1250ms_while_old_paused"])
        self.assertTrue(evidence["poststart"]["visible_after_1250ms_while_old_paused"])
        self.assertNotEqual(evidence["manual"]["baseline_run_id"], evidence["manual"]["mcp_run_id"])
        self.assertNotEqual(evidence["poststart"]["ui_run_id"], evidence["poststart"]["mcp_run_id"])
        deliberate = evidence["stale_auth_deliberate_start"]
        self.assertEqual(deliberate["run_start_requests_after"], deliberate["run_start_requests_before"] + 1)
        self.assertEqual(deliberate["request_status"], 202)
        self.assertTrue(deliberate["csrf_present"])
        self.assertFalse(deliberate["authorization_present"])
        self.assertEqual(deliberate["snapshot"]["state"], "succeeded")
        self.assertEqual(deliberate["snapshot"]["result_state"], "succeeded")
        self.assertEqual(deliberate["snapshot"]["boot_error"], "")
        self.assertFalse(deliberate["snapshot"]["reconnect_button"])
        self.assertNotEqual(deliberate["snapshot"]["run_id"], evidence["poststart"]["ui_run_id"])
        transcript = result["transcript"]
        self.assertGreaterEqual(len(transcript["calls"]), 2)
        self.assertEqual(transcript["manual_mcp_run_id"], evidence["manual"]["mcp_run_id"])
        self.assertEqual(transcript["poststart_mcp_run_id"], evidence["poststart"]["mcp_run_id"])
        cleanup = result["cleanup"]
        self.assertEqual(cleanup["chrome_leftover_processes"], [])
        self.assertTrue(cleanup["service_endpoint_removed"])
        self.assertTrue(cleanup["service_capability_removed"])
        self.assertGreaterEqual(result["checks_passed"], 40)


if __name__ == "__main__":
    unittest.main()
