"""Q4SM-157 review 157 protocol boundary regressions using a scripted CPU child over real pipes."""
from __future__ import annotations

import time
import unittest

from diagnostics.tests.slice.scripted_iq_harness import run_scripted_case


class IqProtocolBoundaryTests(unittest.TestCase):
    def test_precommand_coalesced_full_and_partial_rejected_zero_tokens_before_gen(self) -> None:
        for case in ("precommand_full", "precommand_partial"):
            with self.subTest(case=case):
                record = run_scripted_case(case, fresh_clean_start=True)
                self.assertEqual(record["state"], "failed")
                self.assertEqual(record["terminal_reason"], "engine_protocol_error")
                self.assertEqual(record["result_state"], "failed")
                self.assertEqual(record["terminal_count"], 1)
                self.assertEqual(record["error_count"], 1)
                self.assertEqual(record["error_codes"], ["engine_protocol_error"])
                self.assertEqual(record["output_ids"], [])
                self.assertEqual(record["token_ids"], [])
                self.assertEqual(record["wire_emitted_ids"], [])
                self.assertEqual(record["event_kinds"], ["state", "state", "error", "state"])
                self.assertEqual(record["sent_lines"], ["QUIT"])
                self.assertFalse(any(line.startswith("GEN ") for line in record["sent_lines"]))
                self.assertIn("before GEN", record["worker_error_message"])
                if case == "precommand_full":
                    self.assertIn("2 buffered line(s)", record["worker_error_message"])
                else:
                    self.assertIn("buffered partial byte(s)", record["worker_error_message"])
                    self.assertIn("T 20", record["worker_error_message"])
                self.assertTrue(record["reaped"])
                self.assertEqual(record["exit_code"], 0)
                self.assertTrue(record["child_pid_gone"])
                self.assertFalse(record["thread_alive"])
                self.assertTrue(record["complete"])
                fresh = record["fresh_start"]
                self.assertEqual(fresh["state"], "succeeded")
                self.assertEqual(fresh["output_ids"], [201])
                self.assertEqual(fresh["token_ids"], [201])
                self.assertTrue(fresh["child_pid_gone"])

    def test_done_suffixes_and_late_writes_rejected_without_extra_published_tokens(self) -> None:
        cases = {
            "suffix_token": "engine_count_mismatch",
            "suffix_err": "engine_err",
            "suffix_partial": "engine_malformed_line",
            "late_token": "engine_count_mismatch",
            "late_err": "engine_err",
            "done_count2": "engine_count_mismatch",
            "eof_inside_done": "engine_malformed_line",
        }
        for case, expected_reason in cases.items():
            with self.subTest(case=case):
                record = run_scripted_case(case, fresh_clean_start=True)
                self.assertEqual(record["state"], "failed")
                self.assertEqual(record["terminal_reason"], expected_reason)
                self.assertEqual(record["result_state"], "failed")
                self.assertEqual(record["terminal_count"], 1)
                self.assertEqual(record["terminal_states"], ["failed"])
                self.assertEqual(record["error_count"], 1)
                self.assertEqual(record["error_codes"], [expected_reason])
                # Only the requested first token may be committed; no suffix/late token is published.
                self.assertEqual(record["token_ids"], [201])
                self.assertEqual(record["output_ids"], [201])
                self.assertEqual(record["event_kinds"], ["state", "state", "token", "error", "state"])
                self.assertNotIn("succeeded", record["terminal_states"])
                self.assertTrue(record["reaped"])
                self.assertTrue(record["child_pid_gone"])
                self.assertFalse(record["thread_alive"])
                self.assertTrue(record["complete"])
                fresh = record["fresh_start"]
                self.assertEqual(fresh["state"], "succeeded")
                self.assertEqual(fresh["output_ids"], [201])
                self.assertEqual(fresh["token_ids"], [201])
                self.assertTrue(fresh["child_pid_gone"])
                if case == "suffix_partial":
                    self.assertIn("truncated stdout line", record["worker_error_message"])
                elif case == "eof_inside_done":
                    self.assertIn("truncated stdout line", record["worker_error_message"])

    def test_late_stderr_cap_after_quit_join_4096_ok_4097_rejected(self) -> None:
        ok = run_scripted_case("late_stderr_4096")
        self.assertEqual(ok["state"], "succeeded")
        self.assertEqual(ok["terminal_reason"], "child_done")
        self.assertEqual(ok["terminal_count"], 1)
        self.assertEqual(ok["output_ids"], [201])
        self.assertEqual(ok["token_ids"], [201])
        self.assertEqual(ok["stderr_bytes"], 4096)
        self.assertFalse(ok["stderr_overflow"])
        self.assertEqual(ok["exit_code"], 0)
        self.assertTrue(ok["reaped"])
        self.assertTrue(ok["child_pid_gone"])
        self.assertEqual(ok["sent_lines"], ["GEN nospec 1 - 101", "QUIT"])
        self.assertEqual(ok["event_kinds"], ["state", "state", "token", "state"])

        bad = run_scripted_case("late_stderr_4097", fresh_clean_start=True)
        self.assertEqual(bad["state"], "failed")
        self.assertEqual(bad["terminal_reason"], "engine_stderr_pressure")
        self.assertEqual(bad["result_state"], "failed")
        self.assertEqual(bad["terminal_count"], 1)
        self.assertEqual(bad["terminal_states"], ["failed"])
        self.assertEqual(bad["error_count"], 1)
        self.assertEqual(bad["error_codes"], ["engine_stderr_pressure"])
        self.assertEqual(bad["token_ids"], [201])
        self.assertEqual(bad["output_ids"], [201])
        self.assertEqual(bad["stderr_bytes"], 4097)
        self.assertTrue(bad["stderr_overflow"])
        self.assertEqual(bad["exit_code"], 0)
        self.assertTrue(bad["reaped"])
        self.assertTrue(bad["child_pid_gone"])
        self.assertFalse(bad["thread_alive"])
        self.assertIn("after QUIT", bad["worker_error_message"])
        fresh = bad["fresh_start"]
        self.assertEqual(fresh["state"], "succeeded")
        self.assertEqual(fresh["output_ids"], [201])
        self.assertTrue(fresh["child_pid_gone"])

    def test_nonzero_exit_after_quit_fails_success_but_releases_slot(self) -> None:
        record = run_scripted_case("exit7_after_quit", fresh_clean_start=True)
        self.assertEqual(record["state"], "failed")
        self.assertEqual(record["terminal_reason"], "engine_exit_nonzero")
        self.assertEqual(record["result_state"], "failed")
        self.assertEqual(record["terminal_count"], 1)
        self.assertEqual(record["error_count"], 1)
        self.assertEqual(record["error_codes"], ["engine_exit_nonzero"])
        self.assertEqual(record["output_ids"], [201])
        self.assertEqual(record["token_ids"], [201])
        self.assertEqual(record["exit_code"], 7)
        self.assertTrue(record["reaped"])
        self.assertTrue(record["child_pid_gone"])
        self.assertIn("code 7", record["worker_error_message"])
        self.assertNotIn("succeeded", record["terminal_states"])
        fresh = record["fresh_start"]
        self.assertEqual(fresh["state"], "succeeded")
        self.assertEqual(fresh["output_ids"], [201])
        self.assertEqual(fresh["token_ids"], [201])
        self.assertTrue(fresh["child_pid_gone"])

    def test_clean_and_unresponsive_persistent_children_bounded_controls(self) -> None:
        started = time.monotonic()
        clean = run_scripted_case("clean")
        self.assertLess(time.monotonic() - started, 3.0)
        self.assertEqual(clean["state"], "succeeded")
        self.assertEqual(clean["terminal_reason"], "child_done")
        self.assertEqual(clean["output_ids"], [201])
        self.assertEqual(clean["token_ids"], [201])
        self.assertEqual(clean["sent_lines"], ["GEN nospec 1 - 101", "QUIT"])
        self.assertEqual(clean["exit_code"], 0)
        self.assertTrue(clean["reaped"])
        self.assertTrue(clean["child_pid_gone"])
        self.assertEqual(clean["terminal_count"], 1)
        self.assertEqual(clean["error_count"], 0)

        # Cooperative persistent worker exits on QUIT; unresponsive one is killed bounded.
        stalled = run_scripted_case("ignore_quit_after_done", cleanup_grace_ms=100, fresh_clean_start=True)
        self.assertEqual(stalled["state"], "failed")
        self.assertEqual(stalled["terminal_reason"], "engine_cleanup_failed")
        self.assertEqual(stalled["terminal_count"], 1)
        self.assertEqual(stalled["output_ids"], [201])
        self.assertEqual(stalled["token_ids"], [201])
        self.assertTrue(stalled["reaped"])
        self.assertTrue(stalled["child_pid_gone"])
        self.assertIn("sent_sigterm_owned_pgrp", stalled["cleanup_actions"])
        fresh = stalled["fresh_start"]
        self.assertEqual(fresh["state"], "succeeded")
        self.assertEqual(fresh["output_ids"], [201])
        self.assertTrue(fresh["child_pid_gone"])


if __name__ == "__main__":
    unittest.main()
