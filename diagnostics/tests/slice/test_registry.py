"""Registry/schema negative tests for Q4SM-156."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from pydantic import ValidationError

from diagnostics import models as m
from diagnostics import registry
from diagnostics.jsonutil import StrictJsonError, canonical_json_dumps, strict_json_loads
from diagnostics.tests.slice.support import REPO_ROOT


class RegistryTests(unittest.TestCase):
    def test_generated_files_are_current_and_checked(self) -> None:
        expected = registry.generated_files(REPO_ROOT)
        for path, content in expected.items():
            self.assertTrue(path.is_file(), f"missing generated file {path}")
            self.assertEqual(path.read_text(encoding="utf-8"), content, f"stale generated file {path}")
        manifest = json.loads((REPO_ROOT / "diagnostics/generated/registry.json").read_text())
        self.assertEqual(manifest["schema_digest"], registry.schema_digest())
        self.assertEqual(len(manifest["operations"]), 13)
        names = [op["name"] for op in manifest["operations"]]
        self.assertEqual(
            names,
            [
                "capabilities",
                "runs_list",
                "run_start",
                "run_status",
                "run_cancel",
                "events_read",
                "result_read",
                "chat_arm",
                "chat_start",
                "chat_read",
                "artifact_import",
                "artifacts_list",
                "artifact_read",
            ],
        )
        mcp = json.loads((REPO_ROOT / "diagnostics/generated/mcp-tools.json").read_text())
        self.assertEqual(mcp["schema_digest"], manifest["schema_digest"])
        self.assertEqual(
            [t["name"] for t in mcp["tools"]],
            [
                "diag_v1_capabilities",
                "diag_v1_runs_list",
                "diag_v1_run_start",
                "diag_v1_run_status",
                "diag_v1_run_cancel",
                "diag_v1_events_read",
                "diag_v1_result_read",
                "diag_v1_chat_arm",
                "diag_v1_chat_start",
                "diag_v1_chat_read",
                "diag_v1_artifact_import",
                "diag_v1_artifacts_list",
                "diag_v1_artifact_read",
            ],
        )
        for tool in mcp["tools"]:
            self.assertIn("inputSchema", tool)
            self.assertIn("outputSchema", tool)
            self.assertEqual(tool["inputSchema"]["type"], "object")
            self.assertFalse(tool["inputSchema"]["additionalProperties"])
            self.assertIn("description", tool)
        openapi = json.loads((REPO_ROOT / "diagnostics/generated/openapi.json").read_text())
        self.assertEqual(openapi["openapi"], "3.1.0")
        self.assertEqual(openapi["info"]["x-schema-digest"], manifest["schema_digest"])
        for op in manifest["operations"]:
            method = op["http_method"].lower()
            self.assertIn(op["http_path"], openapi["paths"])
            self.assertIn(method, openapi["paths"][op["http_path"]])
            entry = openapi["paths"][op["http_path"]][method]
            self.assertEqual(entry["operationId"], op["name"])
        generated_ts = (REPO_ROOT / "web/src/diagnostics/generated.ts").read_text()
        self.assertIn(f'export const SCHEMA_DIGEST = "{manifest["schema_digest"]}" as const;', generated_ts)
        self.assertIn("export type Capabilities =", generated_ts)
        self.assertIn("export type EventPage =", generated_ts)
        self.assertIn("export type ResultResponse =", generated_ts)
        self.assertIn("export type RunSnapshot =", generated_ts)
        self.assertIn("export type ChatArmRequest =", generated_ts)
        self.assertIn("export type ChatStartRequest =", generated_ts)
        self.assertIn("export type ChatRunReadResponse =", generated_ts)
        self.assertIn("export type ArtifactRecord =", generated_ts)
        self.assertIn("export type ArtifactReadResponse =", generated_ts)

    def test_generated_openapi_local_refs_and_discriminators_resolve(self) -> None:
        doc = json.loads((REPO_ROOT / "diagnostics/generated/openapi.json").read_text())
        self.assertFalse("$defs" in json.dumps(doc), "openapi must not retain standalone $defs")

        def resolve(ptr: str) -> bool:
            if not ptr.startswith("#/"):
                return False
            cur: object = doc
            for token in ptr[2:].split("/"):
                token = token.replace("~1", "/").replace("~0", "~")
                if isinstance(cur, dict) and token in cur:
                    cur = cur[token]
                elif isinstance(cur, list) and token.isdigit() and int(token) < len(cur):
                    cur = cur[int(token)]
                else:
                    return False
            return True

        refs: list[str] = []
        mappings: list[str] = []
        bad: list[tuple[str, str]] = []

        def walk(obj: object, path: str = "") -> None:
            if isinstance(obj, dict):
                ref = obj.get("$ref")
                if isinstance(ref, str) and ref.startswith("#"):
                    refs.append(ref)
                    if not resolve(ref):
                        bad.append((path, ref))
                disc = obj.get("discriminator")
                if isinstance(disc, dict):
                    mapping = disc.get("mapping") or {}
                    if isinstance(mapping, dict):
                        for value in mapping.values():
                            if isinstance(value, str) and value.startswith("#"):
                                mappings.append(value)
                                if not resolve(value):
                                    bad.append((path + "/discriminator", value))
                for key, value in obj.items():
                    walk(value, f"{path}/{key}")
            elif isinstance(obj, list):
                for i, value in enumerate(obj):
                    walk(value, f"{path}/{i}")

        walk(doc)
        self.assertEqual(bad, [])
        self.assertGreaterEqual(len(set(refs)), 50)
        self.assertGreaterEqual(len(set(mappings)), 10)
        self.assertIn("#/components/schemas/SimulatedSource", refs)
        self.assertTrue(all(ptr.startswith("#/components/schemas/") for ptr in refs))
        self.assertTrue(all(ptr.startswith("#/components/schemas/") for ptr in mappings))
        for ptr in set(refs) | set(mappings):
            self.assertTrue(resolve(ptr), ptr)

    def test_capabilities_contract_and_operation_matrix(self) -> None:
        caps = registry.capabilities()
        self.assertEqual(caps.schema_version, "diag.v1")
        self.assertEqual(caps.schema_digest, registry.schema_digest())
        self.assertEqual(caps.fixture.input_ids, [101, 102])
        self.assertEqual(caps.fixture.output_ids, [201, 202])
        self.assertEqual(caps.fixture.layers, [0, 1])
        adapters = {a.adapter: a for a in caps.adapters}
        self.assertTrue(adapters["simulator"].available)
        self.assertFalse(adapters["engine_iq_stdio"].available)
        self.assertIn("denies engine starts", adapters["engine_iq_stdio"].reason or "")
        self.assertFalse(adapters["offline_fake_chat_cpu_v1"].available)
        self.assertIn("fixture chat binding disabled by default", adapters["offline_fake_chat_cpu_v1"].reason or "")
        self.assertFalse(adapters["muse_glimmer_1_5"].available)
        self.assertIn("muse_chat", {f.feature for f in caps.unavailable_features})
        ops = {op.name: op for op in caps.operations}
        self.assertEqual(set(ops.keys()), {op.name for op in registry.OPERATIONS})
        self.assertEqual(ops["events_read"].http_path, "/runs/{run_id}/events")
        self.assertTrue(ops["events_read"].stream)
        self.assertEqual(ops["run_start"].http_method, "POST")
        self.assertTrue(all(op.role == "operator" for op in caps.operations))
        self.assertEqual(caps.limits.max_active_runs, 1)
        self.assertEqual(caps.limits.max_queued_runs, 0)
        self.assertEqual(caps.limits.max_retained_runs, 8)
        self.assertEqual(caps.limits.max_event_bytes, 8192)
        self.assertEqual(caps.limits.max_page_events, 64)
        self.assertEqual(caps.limits.max_stream_clients, 4)
        self.assertEqual(caps.limits.subscriber_queue_records, 64)
        self.assertEqual(caps.limits.subscriber_stall_timeout_ms, 2000)
        self.assertEqual(caps.clocks[0].method, "simulated")
        features = {f.feature for f in caps.unavailable_features}
        self.assertTrue({"engine_start", "compare", "profile", "reload"}.issubset(features))
        self.assertNotIn("imports", features)
        self.assertTrue(adapters["recorded_evidence_import"].available)
        self.assertEqual(adapters["recorded_evidence_import"].presets, [
            "q92.records.v1",
            "q92.fp32_rows.v1",
            "q4lg.v1",
            "replay.v1",
            "public_log.v1",
        ])
        self.assertEqual(ops["artifact_import"].http_method, "POST")
        self.assertEqual(ops["artifact_import"].http_path, "/artifacts")
        self.assertEqual(ops["artifact_read"].http_path, "/artifacts/{artifact_id}")

    def test_strict_json_rejects_duplicate_keys_nonfinite_and_overflow(self) -> None:
        bad_values = [
            '{"a":1,"a":2}',
            '{"a":NaN}',
            '{"a":Infinity}',
            '{"a":-Infinity}',
            '{"a":1e999}',
            '{"a":' + "9" * 80 + "}",
            "{bad",
        ]
        for raw in bad_values:
            with self.assertRaises(StrictJsonError, msg=raw):
                strict_json_loads(raw)
        self.assertEqual(strict_json_loads('{"b":2,"a":1}'), {"a": 1, "b": 2})
        self.assertEqual(canonical_json_dumps({"b": 2, "a": 1}), '{"a":1,"b":2}')

    def test_strict_models_reject_extra_fields_coercions_and_negative_counts(self) -> None:
        with self.assertRaises(ValidationError):
            m.RunStartRequest.model_validate(
                {"request_id": "r1", "source": {"kind": "simulated"}, "preset": "sim_two_token_v1", "extra": 1}
            )
        with self.assertRaises(ValidationError):
            m.RunStartRequest.model_validate(
                {"request_id": "r1", "source": {"kind": "simulated"}, "preset": "sim_two_token_v1", "limits": {"deadline_ms": 100.0}}
            )
        with self.assertRaises(ValidationError):
            m.RunStartRequest.model_validate(
                {"request_id": "r1", "source": {"kind": "simulated"}, "preset": "sim_two_token_v1", "limits": {"deadline_ms": True}}
            )
        with self.assertRaises(ValidationError):
            m.RunLimits.model_validate({"deadline_ms": 0})
        with self.assertRaises(ValidationError):
            m.RunLimits.model_validate({"producer_queue_capacity": 0})
        with self.assertRaises(ValidationError):
            m.EventsReadRequest.model_validate({"run_id": "run_000000000001", "limit": "64"})
        with self.assertRaises(ValidationError):
            m.EventsReadRequest.model_validate({"run_id": "run_000000000001", "after": "-1"})
        with self.assertRaises(ValidationError):
            m.EventsReadRequest.model_validate({"run_id": "run_000000000001", "kind": "bogus"})
        with self.assertRaises(ValidationError):
            m.StateEvent.model_validate(
                {
                    "run_id": "run_000000000001",
                    "request_id": "r1",
                    "seq": "1",
                    "kind": "state",
                    "step": 0,
                    "phase": "run",
                    "observed_ns": "0",
                    "payload": {"state": "accepted"},
                    "extra": 1,
                }
            )
        with self.assertRaises(ValidationError):
            m.Timing.model_validate(
                {
                    "clock_id": "sim.logical.v1",
                    "start_ns": "20",
                    "end_ns": "10",
                    "method": "simulated",
                }
            )
        with self.assertRaises(ValidationError):
            m.RunCancelRequest.model_validate({"run_id": "bad", "request_id": "r1"})

    def test_event_schema_has_typed_payloads_and_missing_reason(self) -> None:
        schema = m.EventPage.model_json_schema()
        self.assertEqual(schema["title"], "EventPage")
        event = m.GapEvent.model_validate(
            {
                "run_id": "run_000000000001",
                "request_id": "r1",
                "seq": "1",
                "producer": "simulator",
                "producer_seq": "2",
                "step": 0,
                "phase": "run",
                "observed_ns": "1",
                "kind": "gap",
                "payload": {"scope": "producer_queue", "reason": "producer_queue_overflow", "dropped_count": 1, "dropped_kinds": ["layer_begin"]},
                "missing": [],
            }
        )
        self.assertEqual(event.payload.reason, "producer_queue_overflow")
        with self.assertRaises(ValidationError):
            m.MissingField.model_validate({"field": "x", "reason": "made_up", "scope": "run"})


if __name__ == "__main__":
    unittest.main()
