"""Browser CDP + real SDK stdio MCP + fixture negative scenario tests for Q4SM-165."""
from __future__ import annotations

import unittest

from diagnostics.tests.harness.browser_harness import run_harness_main, run_harness_negative
from diagnostics.tests.harness.public_build import run_public_build_cdp


class InspectorBrowserHarnessTests(unittest.TestCase):
    def test_main_concurrent_chat_inspector_mcp_and_responsive_cycles(self) -> None:
        result = run_harness_main(None)
        self.assertEqual(result["returncode"], 0)
        log = result["log"]
        self.assertIn("ALL_INSPECTOR_MAIN_CDP_CHECKS_PASS", log)
        for marker in (
            "#token is scrubbed from URL/history",
            "fixture health alone causes zero asset/lab/diagnostics traffic",
            "desktop Inspector is a nonmodal split panel beside chat",
            "first open exchanges one diagnostics session",
            "real stdio MCP observes the same UI-started IQ run and token before DONE",
            "Inspector result shows exact fake IQ final output IDs [201,202]",
            "split chat stays held while IQ run completes",
            "split chat stream completes with reasoning and content after DONE",
            "telemetry refresh after chat completion",
            "MCP-started reverse run held at token 201",
            "reverse cancel shows cancelling->cancelled with no succeeded terminal",
            "explicit cancel targets exactly one diagnostic id with CSRF and no chat credential",
            "Inspector cancel leaves concurrent held chat stream untouched",
            "simulator completes after barrier release",
            "stale selected-run response does not overwrite later selection",
            "close button returns focus to header Inspector trigger",
            "closing Inspector detaches observation: zero diagnostics traffic while closed",
            "Escape close returns focus to header Inspector trigger",
            "palette opens Inspector",
            "three open/close cycles reuse exactly one bootstrap/session",
            "390px Inspector is a fixed full-height sheet",
            "390px focus trap keeps Tab inside sheet",
            "390px sheet close returns focus to header trigger",
            "no chat Authorization on",
            "synthetic chat token only on intended chat path",
            "fixture records independent chat abort/disconnect",
            "no uncaught browser runtime exceptions",
            "no browser console errors (0)",
            "no external-origin network requests (0)",
        ):
            self.assertIn(marker, log, f"missing main CDP evidence marker: {marker}")
        transcript = result["transcript"]
        self.assertEqual(len(transcript["tools"]), 13)
        self.assertEqual(
            transcript["tools"][:7],
            [
                "diag_v1_capabilities",
                "diag_v1_runs_list",
                "diag_v1_run_start",
                "diag_v1_run_status",
                "diag_v1_run_cancel",
                "diag_v1_events_read",
                "diag_v1_result_read",
            ],
        )
        self.assertEqual(
            transcript["tools"][7:10],
            ["diag_v1_chat_arm", "diag_v1_chat_start", "diag_v1_chat_read"],
        )
        self.assertEqual(
            transcript["tools"][10:],
            ["diag_v1_artifact_import", "diag_v1_artifacts_list", "diag_v1_artifact_read"],
        )
        self.assertEqual(transcript["mcp_before_done"]["token_ids"], [201])
        self.assertFalse(transcript["mcp_before_done"]["complete"])
        self.assertFalse(transcript["mcp_before_done"]["terminal"])
        self.assertEqual(transcript["mcp_final"]["output_ids"], [201, 202])
        self.assertEqual(transcript["mcp_final"]["event_kinds"], ["state", "state", "token", "token", "state"])
        self.assertEqual(transcript["reverse_final"]["state"], "cancelled")
        self.assertEqual(transcript["reverse_final"]["terminal_events"], 1)
        self.assertEqual(transcript["reverse_final"]["result"]["result"]["output_ids"], [201])
        self.assertTrue(transcript["reverse_started_run"]["child_processes_before_cancel"])
        capture = transcript["browser_capture"]
        self.assertTrue(capture["ordered_events_equal"])
        self.assertTrue(capture["full_ready_result_equal"])
        self.assertEqual(capture["browser_events"], transcript["mcp_final"]["events"])
        self.assertEqual(capture["browser_ready_result"], transcript["mcp_final"]["result"])
        self.assertEqual(capture["browser_events_digest"], capture["mcp_events_digest"])
        self.assertEqual(capture["browser_result_digest"], capture["mcp_result_digest"])
        self.assertEqual([e["seq"] for e in capture["browser_events"]], ["1", "2", "3", "4", "5"])
        self.assertEqual(capture["browser_ready_result"]["result"]["output_ids"], [201, 202])
        cleanup = result["cleanup"]
        self.assertEqual(cleanup["chrome_leftover_processes"], [])
        self.assertEqual(cleanup["fake_iq_child_processes_left"], [])
        self.assertFalse(cleanup["service_port_reused_preview_port"])
        self.assertTrue(cleanup["service_endpoint_removed"])
        self.assertTrue(cleanup["service_capability_removed"])
        self.assertGreater(result["screenshot_desktop_bytes"], 1000)
        self.assertGreater(result["screenshot_mobile_bytes"], 1000)
        network = result["network"]
        self.assertEqual(network["checks"]["session_exchanges"], 1)
        self.assertEqual(network["checks"]["lab_bootstrap_fetches"], 1)
        self.assertEqual(network["checks"]["inspector_module_requests"], 1)
        self.assertEqual(network["checks"]["console_errors"], 0)
        self.assertEqual(network["checks"]["uncaught_exceptions"], 0)
        self.assertEqual(network["checks"]["external_requests"], 0)
        self.assertGreaterEqual(cleanup["mcp_handshake_calls"], 10)
        self.assertGreaterEqual(cleanup["cdp_checks_passed"], 250)

    def test_negative_nosignal_missing_assets_and_offline_recovery(self) -> None:
        for scenario, marker, expected in (
            ("nosignal", "ALL_INSPECTOR_NOSIGNAL_CDP_CHECKS_PASS", {"inspector_hidden": True, "palette_action_hidden": True, "diagnostics_traffic": 0, "asset_traffic": 0, "chat_usable": True}),
            ("missingassets", "ALL_INSPECTOR_MISSINGASSETS_CDP_CHECKS_PASS", {"toast": True, "panel_hidden": True, "bootstrap_or_diag_requests": 0, "chat_usable": True, "uncaught_exceptions": 0}),
            ("offline", "ALL_INSPECTOR_OFFLINE_CDP_CHECKS_PASS", {"boot_error": True, "no_auto_retry": True, "chat_usable": True, "deliberate_reconnect": True, "recovered_capabilities": 7, "auth_failure_stops_and_reconnect": True, "uncaught_exceptions": 0}),
        ):
            with self.subTest(scenario=scenario):
                result = run_harness_negative(scenario, None)
                self.assertEqual(result["returncode"], 0)
                self.assertIn(marker, result["stdout"])
                for key, value in expected.items():
                    self.assertEqual(result["network"]["checks"][key], value, f"{scenario}:{key}")
                cleanup = result["cleanup"]
                self.assertEqual(cleanup["chrome_leftover_processes"], [])
                self.assertEqual(cleanup["fake_iq_child_processes_left"], [])
                self.assertTrue(cleanup["service_endpoint_removed"])
                self.assertTrue(cleanup["service_capability_removed"])
                if scenario == "offline":
                    self.assertGreater(result["screenshot_bytes"], 1000)

    def test_public_build_cdp_regression_remains_independent(self) -> None:
        result = run_public_build_cdp(None)
        self.assertEqual(result["returncode"], 0)
        self.assertIn("PUBLIC_BUILD_CDP_PASS", result["log"])
        self.assertEqual(result["log"].count("PASS "), 7)
        self.assertEqual(result["cleanup"]["chrome_leftover_processes"], [])


if __name__ == "__main__":
    unittest.main()
