"""Unittest wrapper for Fox blocker 1 browser entry-point regressions."""
from __future__ import annotations

import unittest

from diagnostics.tests.q166.browser_fox_regression import run_fox_browser_regression


class SavedReplyInspectorGateBrowserRegressionTests(unittest.TestCase):
    def test_delayed_lookup_restored_reply_replacement_and_direct_b_selection(self) -> None:
        result = run_fox_browser_regression(None)
        self.assertIn("FOX_BROWSER_MODE_PASS:delayed", result["delayed_stdout"])
        self.assertIn("FOX_BROWSER_MODE_PASS:replacement", result["replacement_stdout"])
        delayed = result["delayed"]
        self.assertEqual(delayed["pending"]["gate"], "pending")
        self.assertTrue(delayed["pending"]["cancelDisabled"])
        self.assertFalse(delayed["pending"]["hasSnapshot"])
        self.assertEqual(delayed["verified"]["gate"], None)
        self.assertFalse(delayed["verified"]["cancelDisabled"])
        self.assertIn("request=true", delayed["verified"]["match"])
        self.assertIn("profile_digest=true", delayed["verified"]["match"])
        self.assertEqual(delayed["cancel_capture"]["status"], 200)
        self.assertEqual(len(delayed["cancel_capture"]["headers"]), 7)
        self.assertEqual(delayed["final"]["state"], "cancelled")
        self.assertEqual(delayed["result"]["result"]["output_ids"], [201])
        self.assertEqual(delayed["ledger"][0]["gen_count"], 1)
        replacement = result["replacement"]
        self.assertEqual(replacement["missing"]["gate"], "mismatch")
        self.assertTrue(replacement["missing"]["cancelDisabled"])
        self.assertEqual(replacement["stale"]["gate"], "mismatch")
        self.assertTrue(replacement["stale"]["cancelDisabled"])
        self.assertEqual(replacement["stale_recheck"]["gate"], "mismatch")
        self.assertEqual(replacement["direct_before"]["gate"], None)
        self.assertEqual(replacement["direct_before"]["snapshotRunId"], replacement["b_started"]["run_id"])
        self.assertIn("201", replacement["direct_before"]["token3"])
        self.assertFalse(replacement["direct_before"]["cancelDisabled"])
        self.assertEqual(replacement["direct_after"]["state"], "cancelled")
        self.assertEqual(replacement["direct_after"]["resultState"], "cancelled")
        self.assertEqual(replacement["ledger"][0]["gen_count"], 1)
        self.assertEqual(result["cleanup_delayed"]["chrome_leftover_processes"], [])
        self.assertEqual(result["cleanup_replacement"]["chrome_leftover_processes"], [])


if __name__ == "__main__":
    unittest.main()
