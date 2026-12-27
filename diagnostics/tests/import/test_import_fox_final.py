"""Q4SM-158 final Fox findings: planned replay coverage, cancellation prefix, sidecar provenance."""
from __future__ import annotations

import copy
import json
import unittest
from typing import Any

import anyio
import httpx
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from diagnostics import models as m
from diagnostics.errors import ServiceError
from diagnostics.importers import prepare_artifact_import

try:
    from .support import (
        RESEARCH_ROOT,
        manifest,
        part,
        pinned_bytes,
        post_import,
        tiny_q4lg_bytes,
    )
except ImportError:  # unittest discover -s diagnostics/tests/import
    from support import (
        RESEARCH_ROOT,
        manifest,
        part,
        pinned_bytes,
        post_import,
        tiny_q4lg_bytes,
    )
from diagnostics.tests.q166.support import open_diag_session, start_chat_fixture
from diagnostics.tests.q166.test_chat_binding import mcp_params
from diagnostics.tests.slice.support import run_cli_offline, temp_workdir

LIMITS = m.ServiceLimits()
ARCHIVED_Q166 = (
    RESEARCH_ROOT
    / "web-debug-ui/architecture/reviews/166-fox-acceptance/evidence/q166/browser-mcp-transcript.json"
)
REVIEW_Q166 = (
    RESEARCH_ROOT
    / "web-debug-ui/architecture/reviews/158-fox-fixes/evidence/q166/browser-mcp-transcript.json"
)


def _prepare(body: dict[str, Any]) -> Any:
    return prepare_artifact_import(m.ArtifactImportRequest.model_validate(body), LIMITS)


def _replay_body(obj: dict[str, Any], *, request_id: str = "fox-final-replay") -> dict[str, Any]:
    return manifest(
        "replay.v1",
        [part("replay", "q4sm.replay.json.v1", json.dumps(obj, separators=(",", ":")).encode())],
        request_id=request_id,
        source_kind="replay",
    )


def _transcript_pairs(path: Any) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    pairs = {}
    for label, obj in (("success", data["mcp_final"]), ("cancelled", data["reverse"]["mcp_final"])):
        pairs[label] = {key: copy.deepcopy(obj[key]) for key in ("events", "result")}
    return pairs


class FoxFinalReplayTests(unittest.TestCase):
    def _expect_invalid(self, body: dict[str, Any]) -> ServiceError:
        with self.assertRaises(ServiceError) as ctx:
            _prepare(body)
        self.assertEqual(ctx.exception.status, 400, ctx.exception.message)
        self.assertEqual(ctx.exception.code, "invalid_artifact", ctx.exception.message)
        return ctx.exception

    def test_planned_coverage_actual_prefix_and_cancellation(self) -> None:
        for path in (ARCHIVED_Q166, REVIEW_Q166):
            pairs = _transcript_pairs(path)
            success = _prepare(_replay_body(pairs["success"]))
            assert success.metadata.replay is not None
            self.assertEqual(success.metadata.replay.state, "succeeded")
            self.assertEqual(success.metadata.replay.output_ids, [201, 202])
            self.assertEqual(success.coverage.positions, [3, 4])
            self.assertEqual(
                success.metadata.replay.result.result.coverage.positions,
                [0, 1, 2, 3, 4],
            )
            cancelled = _prepare(_replay_body(pairs["cancelled"]))
            assert cancelled.metadata.replay is not None
            self.assertEqual(cancelled.metadata.replay.state, "cancelled")
            self.assertEqual(cancelled.metadata.replay.output_ids, [201])
            self.assertEqual(cancelled.metadata.replay.token_ids, [201])
            # Observed token positions remain distinct from planned coverage positions.
            self.assertEqual(cancelled.coverage.positions, [3])
            self.assertEqual(
                cancelled.metadata.replay.result.result.coverage.positions,
                [0, 1, 2, 3, 4],
            )
            self.assertEqual(cancelled.metadata.replay.result.result.coverage.expected_output_count, 2)

    def test_optional_omitted_envelope_position_and_consistent_loss_preserved(self) -> None:
        pairs = _transcript_pairs(ARCHIVED_Q166)
        ok = pairs["success"]
        omitted = copy.deepcopy(ok)
        for event in omitted["events"]["items"][2:4]:
            event["position"] = None
        prepared = _prepare(_replay_body(omitted))
        assert prepared.metadata.replay is not None
        self.assertEqual(prepared.metadata.replay.output_ids, [201, 202])
        self.assertTrue(all(event.position is None for event in prepared.metadata.replay.events[2:4]))

        with_loss = copy.deepcopy(ok)
        with_loss["events"]["dropped"]["subscriber_records_dropped"] = 1
        with_loss["result"]["result"]["loss"]["subscriber_records_dropped"] = 1
        prepared_loss = _prepare(_replay_body(with_loss))
        assert prepared_loss.metadata.replay is not None
        self.assertEqual(
            prepared_loss.metadata.replay.result.result.loss.subscriber_records_dropped, 1
        )

    def test_duplicate_and_impossible_coordinates_rejected(self) -> None:
        pairs = _transcript_pairs(ARCHIVED_Q166)
        ok = pairs["success"]

        duplicate = copy.deepcopy(ok)
        duplicate["events"]["items"][3]["position"] = 3
        for obj in (
            duplicate["events"]["items"][3]["payload"],
            duplicate["result"]["result"]["tokens"][1],
        ):
            obj.update(output_index=0, position=3)
        self._expect_invalid(_replay_body(duplicate))

        outside = copy.deepcopy(ok)
        outside["events"]["items"][3]["position"] = 10
        for obj in (
            outside["events"]["items"][3]["payload"],
            outside["result"]["result"]["tokens"][1],
        ):
            obj.update(output_index=7, position=10)
        self._expect_invalid(_replay_body(outside))

        non_contiguous = copy.deepcopy(ok)
        non_contiguous["events"]["items"][3]["position"] = 5
        for obj in (
            non_contiguous["events"]["items"][3]["payload"],
            non_contiguous["result"]["result"]["tokens"][1],
        ):
            obj.update(output_index=2, position=5)
        self._expect_invalid(_replay_body(non_contiguous))

        over_budget = copy.deepcopy(ok)
        over_budget["events"]["items"].insert(
            -1,
            copy.deepcopy(over_budget["events"]["items"][3]),
        )
        extra_event = over_budget["events"]["items"][-2]
        extra_event["seq"] = "5"
        extra_event["step"] = 2
        extra_event["position"] = 5
        extra_event["payload"] = {"token_id": 203, "output_index": 2, "position": 5}
        extra_event["token_id"] = 203
        over_budget["events"]["items"][-1]["seq"] = "6"
        over_budget["events"]["items"][-1]["producer_seq"] = "6"
        over_budget["events"]["high_seq"] = "6"
        over_budget["events"]["scanned_through"] = "6"
        over_budget["events"]["next_cursor"] = "6"
        over_budget["result"]["result"]["output_ids"] = [201, 202, 203]
        over_budget["result"]["result"]["tokens"].append(
            {"position": 5, "token_id": 203, "output_index": 2, "event_seq": "5"}
        )
        over_budget["result"]["result"]["event_count"] = 6
        over_budget["result"]["result"]["final_cursor"] = "6"
        over_budget["result"]["result"]["terminal_event_seq"] = "6"
        self._expect_invalid(_replay_body(over_budget))

        wrong_planned = copy.deepcopy(ok)
        wrong_planned["result"]["result"]["coverage"]["positions"] = [0, 1, 2, 3, 4, 5]
        self._expect_invalid(_replay_body(wrong_planned))

    def _import_cancel_transports(self, path: Any, label: str) -> None:
        pair = _transcript_pairs(path)["cancelled"]
        body = _replay_body(pair, request_id=f"q166-cancel-{label}")
        with temp_workdir(f"q158-final-{label}-") as td, start_chat_fixture(td / "svc") as fixture:
            client = httpx.Client(base_url=fixture.origin, trust_env=False, timeout=15)
            csrf = open_diag_session(client, fixture)
            try:
                http_resp = post_import(client, fixture, body, csrf=csrf)
                self.assertEqual(http_resp.status_code, 201, http_resp.text[:300])
                self.assertEqual(http_resp.json()["metadata"]["replay"]["state"], "cancelled")
                self.assertEqual(http_resp.json()["coverage"]["positions"], [3])
                self.assertEqual(
                    http_resp.json()["metadata"]["replay"]["result"]["result"]["coverage"]["positions"],
                    [0, 1, 2, 3, 4],
                )

                async def mcp_import() -> Any:
                    async with stdio_client(mcp_params(fixture)) as (read_stream, write_stream):
                        async with ClientSession(read_stream, write_stream) as session:
                            await session.initialize()
                            response = await session.call_tool(
                                "diag_v1_artifact_import", {**body, "request_id": f"q166-mcp-{label}"}
                            )
                            self.assertFalse(response.isError, response.structuredContent)
                            return response.structuredContent

                mcp_record = anyio.run(mcp_import)
                self.assertEqual(mcp_record["metadata"]["replay"]["state"], "cancelled")
                self.assertEqual(mcp_record["coverage"]["positions"], [3])

                manifest_path = td / f"cancel-{label}.json"
                manifest_path.write_text(
                    json.dumps({**body, "request_id": f"q166-cli-{label}"}, separators=(",", ":")),
                    encoding="utf-8",
                )
                cli = run_cli_offline(
                    fixture.runtime_dir, "artifact-import", "--manifest", str(manifest_path)
                )
                self.assertEqual(cli.returncode, 0, cli.stderr[:300])
                cli_record = json.loads(cli.stdout)
                self.assertEqual(cli_record["metadata"]["replay"]["state"], "cancelled")
                self.assertEqual(cli_record["coverage"]["positions"], [3])
                listed = client.get(
                    fixture.base_url + "/artifacts",
                    headers=fixture.headers(),
                    params={"limit": "100"},
                ).json()
                self.assertEqual(listed["total"], 3)
            finally:
                client.close()

    def test_archived_and_review_fresh_q166_cancel_replay_all_transports(self) -> None:
        self._import_cancel_transports(ARCHIVED_Q166, "archived")
        self.assertTrue(REVIEW_Q166.is_file(), "review fresh Q166 transcript missing")
        self._import_cancel_transports(REVIEW_Q166, "review")

    def test_duplicate_and_impossible_replay_rejected_http_mcp_cli_no_quota(self) -> None:
        pairs = _transcript_pairs(ARCHIVED_Q166)
        ok = pairs["success"]
        duplicate = copy.deepcopy(ok)
        duplicate["events"]["items"][3]["position"] = 3
        for obj in (
            duplicate["events"]["items"][3]["payload"],
            duplicate["result"]["result"]["tokens"][1],
        ):
            obj.update(output_index=0, position=3)
        outside = copy.deepcopy(ok)
        outside["events"]["items"][3]["position"] = 10
        for obj in (
            outside["events"]["items"][3]["payload"],
            outside["result"]["result"]["tokens"][1],
        ):
            obj.update(output_index=7, position=10)
        bad_bodies = [
            _replay_body(duplicate, request_id="bad-dup-http"),
            _replay_body(outside, request_id="bad-out-http"),
        ]
        with temp_workdir("q158-final-neg-") as td, start_chat_fixture(td / "svc") as fixture:
            client = httpx.Client(base_url=fixture.origin, trust_env=False, timeout=15)
            csrf = open_diag_session(client, fixture)
            try:
                for body in bad_bodies:
                    response = post_import(client, fixture, body, csrf=csrf)
                    self.assertEqual(response.status_code, 400, response.text[:300])
                    self.assertEqual(response.json()["error"]["code"], "invalid_artifact")
                async def mcp_reject() -> None:
                    async with stdio_client(mcp_params(fixture)) as (read_stream, write_stream):
                        async with ClientSession(read_stream, write_stream) as session:
                            await session.initialize()
                            for body in (
                                _replay_body(duplicate, request_id="bad-dup-mcp"),
                                _replay_body(outside, request_id="bad-out-mcp"),
                            ):
                                response = await session.call_tool("diag_v1_artifact_import", body)
                                self.assertTrue(response.isError)
                                self.assertEqual(
                                    response.structuredContent["error"]["code"], "invalid_artifact"
                                )

                anyio.run(mcp_reject)
                cli_bad = (
                    _replay_body(duplicate, request_id="bad-dup-cli"),
                    _replay_body(outside, request_id="bad-out-cli"),
                )
                for index, body in enumerate(cli_bad):
                    manifest_path = td / f"bad-{index}.json"
                    manifest_path.write_text(json.dumps(body, separators=(",", ":")), encoding="utf-8")
                    cli = run_cli_offline(
                        fixture.runtime_dir, "artifact-import", "--manifest", str(manifest_path)
                    )
                    self.assertNotEqual(cli.returncode, 0)
                listed = client.get(
                    fixture.base_url + "/artifacts", headers=fixture.headers()
                ).json()
                self.assertEqual(listed["total"], 0)
                # All eight slots remain available after typed rejects.
                for index in range(8):
                    created = post_import(
                        client,
                        fixture,
                        manifest(
                            "q4lg.v1",
                            [part("q4lg", "q4lg.bin.v1", tiny_q4lg_bytes())],
                            request_id=f"final-slot-{index}",
                            source_kind="synthetic",
                        ),
                        csrf=csrf,
                    )
                    self.assertEqual(created.status_code, 201, created.text[:300])
                over = post_import(
                    client,
                    fixture,
                    manifest(
                        "q4lg.v1",
                        [part("q4lg", "q4lg.bin.v1", tiny_q4lg_bytes())],
                        request_id="final-slot-over",
                        source_kind="synthetic",
                    ),
                    csrf=csrf,
                )
                self.assertEqual(over.status_code, 409)
                self.assertEqual(over.json()["error"]["code"], "artifact_capacity")
            finally:
                client.close()


class FoxFinalSidecarTests(unittest.TestCase):
    def test_sidecar_prompt_provenance_is_explicit_and_measured_fields_stay_measured(self) -> None:
        records = pinned_bytes("records")
        sidecar = pinned_bytes("sidecar")
        prepared = _prepare(
            manifest(
                "q92.records.v1",
                [
                    part("records", "q92.records.json.v1", records),
                    part("prompt_sidecar", "q92.prompts.json.v1", sidecar),
                ],
                request_id="sidecar-provenance",
                source_kind="measured",
            )
        )
        view = prepared.metadata.q92_records
        assert view is not None
        self.assertTrue(view.sidecar_bound)
        self.assertEqual(
            view.prompt_input_ids_provenance, "declared by sidecar, identity unverified"
        )
        self.assertEqual(view.rows[4].input_count, 9)
        self.assertEqual(view.rows[4].output_ids, [24, 220, 825])
        self.assertEqual(
            view.rows[4].input_ids_provenance, "declared by sidecar, identity unverified"
        )
        self.assertEqual(
            view.rows[5].input_ids_provenance, "declared by sidecar, identity unverified"
        )
        for binding in view.prompts:
            self.assertEqual(binding.provenance, "declared by sidecar, identity unverified")
            self.assertFalse(binding.identity_verified)
        self.assertIn("declared by sidecar", prepared.coverage.summary)
        self.assertIn("identity unverified", prepared.coverage.summary)
        self.assertIn("declared_prompt_ids_identity_unverified", prepared.coverage.fields)

        without = _prepare(
            manifest(
                "q92.records.v1",
                [part("records", "q92.records.json.v1", records)],
                request_id="sidecar-none",
                source_kind="measured",
            )
        )
        view_none = without.metadata.q92_records
        assert view_none is not None
        self.assertFalse(view_none.sidecar_bound)
        self.assertIsNone(view_none.prompt_input_ids_provenance)
        self.assertIsNone(view_none.rows[4].input_ids)
        self.assertIsNone(view_none.rows[4].input_ids_provenance)
        self.assertEqual(view_none.rows[4].input_count, 9)
        self.assertEqual(view_none.rows[4].output_ids, [24, 220, 825])
        self.assertIn("input_ids", [missing.field for missing in without.missing])

    def test_changed_sidecar_prompts_remain_mode_specific_declarations(self) -> None:
        records = json.loads(pinned_bytes("records"))
        sidecar = json.loads(pinned_bytes("sidecar"))
        changed = copy.deepcopy(sidecar)
        for mode in ("batch9",):
            changed[mode]["prompt"] = "333," + changed[mode]["prompt"].split(",", 1)[1]
        prepared = _prepare(
            manifest(
                "q92.records.v1",
                [
                    part("records", "q92.records.json.v1", pinned_bytes("records")),
                    part(
                        "prompt_sidecar",
                        "q92.prompts.json.v1",
                        json.dumps(changed, separators=(",", ":")).encode(),
                    ),
                ],
                request_id="sidecar-changed",
                source_kind="measured",
            )
        )
        view = prepared.metadata.q92_records
        assert view is not None
        self.assertEqual(view.rows[4].input_ids[0], 200000)
        self.assertEqual(view.rows[5].input_ids[0], 333)
        self.assertEqual(
            view.rows[5].input_ids_provenance, "declared by sidecar, identity unverified"
        )
        self.assertEqual(view.rows[4].input_count, records["rows"][4]["inputs"])
        self.assertEqual(view.rows[4].output_ids, records["rows"][4]["ids"])
        self.assertTrue(view.sidecar_bound)
        self.assertEqual(prepared.source.kind, "measured")
        self.assertEqual(prepared.original_sha256, prepared.parts[0].summary.sha256)

        both = copy.deepcopy(sidecar)
        for mode in ("batch9", "serial9"):
            both[mode]["prompt"] = "333," + both[mode]["prompt"].split(",", 1)[1]
        prepared_both = _prepare(
            manifest(
                "q92.records.v1",
                [
                    part("records", "q92.records.json.v1", pinned_bytes("records")),
                    part(
                        "prompt_sidecar",
                        "q92.prompts.json.v1",
                        json.dumps(both, separators=(",", ":")).encode(),
                    ),
                ],
                request_id="sidecar-both",
                source_kind="measured",
            )
        )
        view_both = prepared_both.metadata.q92_records
        assert view_both is not None
        self.assertEqual([row.input_ids[0] for row in view_both.rows[4:6]], [333, 333])
        self.assertEqual(
            [row.input_ids_provenance for row in view_both.rows[4:6]],
            ["declared by sidecar, identity unverified"] * 2,
        )

    def test_19_diag_coverage_label_uses_validated_width_and_phases(self) -> None:
        path19 = RESEARCH_ROOT / "muse-glimmer-92-bottlenecks/control/raw/root/run/19-diag/records.json"
        self.assertTrue(path19.is_file(), f"missing pinned 19-diag records at {path19}")
        records19 = path19.read_bytes()
        sidecar = pinned_bytes("sidecar")
        prepared = _prepare(
            manifest(
                "q92.records.v1",
                [
                    part("records", "q92.records.json.v1", records19),
                    part("prompt_sidecar", "q92.prompts.json.v1", sidecar),
                ],
                request_id="records-19",
                source_kind="measured",
            )
        )
        view = prepared.metadata.q92_records
        assert view is not None
        self.assertEqual(view.n, "19")
        self.assertEqual(len(view.rows), 8)
        self.assertEqual({row.input_count for row in view.rows}, {19})
        self.assertEqual([row.input_ids[0] for row in view.rows[4:6]], [200000, 200000])
        self.assertEqual([row.output_ids for row in view.rows[4:6]], [[198, 27831, 38], [198, 27831, 38]])
        self.assertRegex(prepared.coverage.summary, r"Q92 19-diag recording")
        self.assertNotRegex(prepared.coverage.summary, r"Q92 9-diag")
        self.assertIn("declared by sidecar", prepared.coverage.summary)
        self.assertIn("identity unverified", prepared.coverage.summary)
        prepared9 = _prepare(
            manifest(
                "q92.records.v1",
                [part("records", "q92.records.json.v1", pinned_bytes("records"))],
                request_id="records-9",
                source_kind="measured",
            )
        )
        self.assertRegex(prepared9.coverage.summary, r"Q92 9-diag recording")
        assert prepared9.metadata.q92_records is not None
        self.assertIsNone(prepared9.metadata.q92_records.prompt_input_ids_provenance)


if __name__ == "__main__":
    unittest.main()
