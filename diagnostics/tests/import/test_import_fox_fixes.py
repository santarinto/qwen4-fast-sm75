"""Q4SM-158 Fox repair regressions: manifest contradictions, recording/replay consistency."""
from __future__ import annotations

import copy
import json
import unittest
from typing import Any

import httpx

from diagnostics import models as m
from diagnostics.errors import ServiceError
from diagnostics.importers import prepare_artifact_import

try:
    from .support import (
        manifest,
        part,
        pinned_bytes,
        post_import,
        tiny_q4lg_bytes,
    )
except ImportError:  # unittest discover -s diagnostics/tests/import
    from support import (
        manifest,
        part,
        pinned_bytes,
        post_import,
        tiny_q4lg_bytes,
    )
from diagnostics.tests.q166.support import open_diag_session, start_chat_fixture
from diagnostics.tests.slice.support import temp_workdir

LIMITS = m.ServiceLimits()


def _prepare(body: dict[str, Any]) -> Any:
    req = m.ArtifactImportRequest.model_validate(body)
    return prepare_artifact_import(req, LIMITS)


def _records_with_sidecar(records: dict[str, Any], sidecar: dict[str, Any] | None = None) -> dict[str, Any]:
    parts = [part("records", "q92.records.json.v1", json.dumps(records, separators=(",", ":")).encode())]
    if sidecar is not None:
        parts.append(
            part(
                "prompt_sidecar",
                "q92.prompts.json.v1",
                json.dumps(sidecar, separators=(",", ":")).encode(),
            )
        )
    return manifest("q92.records.v1", parts, request_id="fox-records", source_kind="measured")


def _replay_body(replay: dict[str, Any], *, source_kind: str = "replay", history: list[int] | None = None) -> dict[str, Any]:
    extras: dict[str, Any] = {}
    if history is not None:
        extras["history"] = history
    return manifest(
        "replay.v1",
        [
            part(
                "replay",
                "q4sm.replay.json.v1",
                json.dumps(replay, separators=(",", ":")).encode(),
                **extras,
            )
        ],
        request_id="fox-replay",
        source_kind=source_kind,
    )


class FoxContradictionTests(unittest.TestCase):
    def _expect_invalid(self, body: dict[str, Any]) -> ServiceError:
        with self.assertRaises(ServiceError) as ctx:
            _prepare(body)
        self.assertEqual(ctx.exception.status, 400, ctx.exception.message)
        self.assertEqual(ctx.exception.code, "invalid_artifact", ctx.exception.message)
        return ctx.exception

    def test_q4lg_declarations_must_agree_and_absent_facts_stay_unknown(self) -> None:
        tiny = tiny_q4lg_bytes()
        valid = _prepare(
            manifest(
                "q4lg.v1",
                [
                    part(
                        "q4lg",
                        "q4lg.bin.v1",
                        tiny,
                        shape=[2, 3],
                        dtype="float16",
                        endian="little",
                    )
                ],
                request_id="fox-q4lg-valid",
                source_kind="synthetic",
            )
        )
        self.assertEqual(valid.parts[0].summary.shape, [2, 3])
        self.assertEqual(valid.parts[0].summary.dtype, "float16")
        self.assertEqual(valid.parts[0].summary.endian, "little")
        self.assertEqual(valid.parts[0].summary.history, None)

        unknown = _prepare(
            manifest(
                "q4lg.v1",
                [part("q4lg", "q4lg.bin.v1", tiny)],
                request_id="fox-q4lg-unknown",
                source_kind="synthetic",
            )
        )
        self.assertIsNone(unknown.parts[0].summary.shape)
        self.assertIsNone(unknown.parts[0].summary.dtype)
        self.assertIsNone(unknown.parts[0].summary.endian)
        self.assertIsNone(unknown.parts[0].summary.history)

        mapping = {
            "semantic": "attn_norm",
            "mode": "cpu_serial",
            "layer": 0,
            "row_count": 2,
            "positions": [0, 1],
            "includes_last_layer_gather": False,
        }
        for extra in (
            {"dtype": "float32"},
            {"endian": "big"},
            {"shape": [1, 6]},
            {"history": [1, 2]},
            {"position": 0},
            {"mapping": mapping},
        ):
            body = manifest(
                "q4lg.v1",
                [part("q4lg", "q4lg.bin.v1", tiny, **extra)],
                request_id="fox-q4lg-bad",
                source_kind="synthetic",
            )
            with self.subTest(extra=extra):
                self._expect_invalid(body)

        # Part source cannot contradict the artifact source.
        body = manifest(
            "q4lg.v1",
            [part("q4lg", "q4lg.bin.v1", tiny, source={"kind": "measured"})],
            request_id="fox-q4lg-source",
            source_kind="synthetic",
        )
        self._expect_invalid(body)

    def test_replay_source_history_and_json_declarations(self) -> None:
        replay = json.loads(pinned_bytes("replay"))
        valid = _prepare(_replay_body(replay, source_kind="replay"))
        self.assertIsNone(valid.parts[0].summary.history)
        self.assertEqual(valid.source.kind, "replay")

        with_history = _prepare(_replay_body(replay, source_kind="replay", history=[101, 102, 103]))
        self.assertEqual(with_history.parts[0].summary.history, [101, 102, 103])
        self.assertTrue(_prepare(_replay_body(replay, source_kind="synthetic")).metadata.replay.synthetic)

        self._expect_invalid(_replay_body(replay, source_kind="measured"))
        self._expect_invalid(
            manifest(
                "replay.v1",
                [part("replay", "q4sm.replay.json.v1", pinned_bytes("replay"), source={"kind": "measured"})],
                request_id="fox-replay-source",
                source_kind="replay",
            )
        )
        self._expect_invalid(_replay_body(replay, source_kind="replay", history=[99]))
        for extra in ({"dtype": "float16"}, {"endian": "big"}, {"shape": [1, 2]}):
            body = manifest(
                "replay.v1",
                [part("replay", "q4sm.replay.json.v1", pinned_bytes("replay"), **extra)],
                request_id="fox-replay-extra",
                source_kind="replay",
            )
            with self.subTest(extra=extra):
                self._expect_invalid(body)

    def test_records_width_order_sidecar_selection_and_counters(self) -> None:
        records = json.loads(pinned_bytes("records"))
        sidecar = json.loads(pinned_bytes("sidecar"))
        valid = _prepare(_records_with_sidecar(records, sidecar))
        view = valid.metadata.q92_records
        assert view is not None
        self.assertEqual(view.n, "9")
        self.assertEqual(len(view.rows), 8)
        self.assertTrue(view.sidecar_bound)
        self.assertEqual(view.rows[4].input_ids, [200000, 24309, 220, 837, 34, 13, 49542, 24, 49652])

        mutated = copy.deepcopy(records)
        mutated["n"] = "19"
        self._expect_invalid(_records_with_sidecar(mutated, sidecar))

        mutated = copy.deepcopy(records)
        mutated["order"] = "BAAB"
        self._expect_invalid(_records_with_sidecar(mutated, sidecar))

        # Sidecar selection follows declared width: n=9 needs serial9/batch9.
        sidecar_19 = {k: v for k, v in sidecar.items() if k.endswith("19")}
        self._expect_invalid(_records_with_sidecar(records, sidecar_19))
        # A sidecar prompt must have the declared input width.
        short_sidecar = copy.deepcopy(sidecar)
        short_sidecar["serial9"]["prompt"] = ",".join(short_sidecar["serial9"]["prompt"].split(",")[:-1])
        self._expect_invalid(_records_with_sidecar(records, short_sidecar))

        # Mode-specific histories stay independent: serial and batch prompts may differ.
        mode_specific = copy.deepcopy(sidecar)
        mode_specific["serial9"]["prompt"] = "333," + ",".join(
            mode_specific["serial9"]["prompt"].split(",")[1:]
        )
        prepared_modes = _prepare(_records_with_sidecar(records, mode_specific))
        modes_view = prepared_modes.metadata.q92_records
        assert modes_view is not None
        self.assertEqual(modes_view.rows[4].input_ids[0], 333)
        self.assertEqual(modes_view.rows[5].input_ids[0], 200000)
        bindings = {binding.mode: binding.input_ids for binding in modes_view.prompts}
        self.assertEqual(bindings["A"][0], 333)
        self.assertEqual(bindings["B"][0], 200000)

        # Counters must be a bounded known flat numeric structure.
        nested = copy.deepcopy(records)
        counters: Any = {"nested": 0}
        for _ in range(80):
            counters = {"nested": counters}
        nested["rows"][4]["breakdown"]["prompt"]["steps"][0]["counters"] = counters
        self._expect_invalid(_records_with_sidecar(nested, sidecar))

        url_counter = copy.deepcopy(records)
        url_counter["rows"][4]["breakdown"]["prompt"]["steps"][0]["counters"] = {
            "foo": "https://example.invalid/"
        }
        self._expect_invalid(_records_with_sidecar(url_counter, sidecar))

        bad_type = copy.deepcopy(records)
        bad_type["rows"][4]["breakdown"]["prompt"]["steps"][0]["counters"] = {"kernels": "5617"}
        self._expect_invalid(_records_with_sidecar(bad_type, sidecar))

        bad_groups = copy.deepcopy(records)
        bad_groups["rows"][4]["breakdown"]["prompt"]["steps"][0]["counters"]["groups"] = [1, 2, 3]
        self._expect_invalid(_records_with_sidecar(bad_groups, sidecar))

    def test_replay_token_coordinates_coverage_history_and_loss(self) -> None:
        replay = json.loads(pinned_bytes("replay"))
        valid = _prepare(_replay_body(replay, source_kind="replay"))
        assert valid.metadata.replay is not None
        self.assertEqual(valid.metadata.replay.output_ids, [201, 202])
        self.assertEqual(valid.coverage.positions, [3, 4])

        bad_position = copy.deepcopy(replay)
        bad_position["events"]["items"][2]["position"] = 99
        self._expect_invalid(_replay_body(bad_position, source_kind="replay"))

        bad_payload_position = copy.deepcopy(replay)
        bad_payload_position["events"]["items"][2]["payload"]["position"] = 99
        self._expect_invalid(_replay_body(bad_payload_position, source_kind="replay"))

        cleared_coverage = copy.deepcopy(replay)
        cleared_coverage["result"]["result"]["coverage"]["positions"] = []
        self._expect_invalid(_replay_body(cleared_coverage, source_kind="replay"))

        partial_coverage = copy.deepcopy(replay)
        partial_coverage["result"]["result"]["coverage"]["positions"] = [0, 1, 2, 3]
        self._expect_invalid(_replay_body(partial_coverage, source_kind="replay"))

        bad_expected_count = copy.deepcopy(replay)
        bad_expected_count["result"]["result"]["coverage"]["expected_output_count"] = 1
        self._expect_invalid(_replay_body(bad_expected_count, source_kind="replay"))

        # Preserve explicit nonzero loss when page and result agree, plus explicit missing evidence.
        with_loss = copy.deepcopy(replay)
        with_loss["events"]["dropped"]["producer_queue_dropped"] = 2
        with_loss["result"]["result"]["loss"]["producer_queue_dropped"] = 2
        prepared_loss = _prepare(_replay_body(with_loss, source_kind="replay"))
        replay_view = prepared_loss.metadata.replay
        assert replay_view is not None
        self.assertEqual(replay_view.result.result.loss.producer_queue_dropped, 2)
        self.assertEqual(replay_view.events, m.EventPage.model_validate(with_loss["events"]).items)
        self.assertEqual(
            [missing.field for missing in prepared_loss.missing],
            ["layer_timing", "device_timing", "live_run_control"],
        )

    def test_json_role_declarations_and_format_source_kinds(self) -> None:
        public_log = pinned_bytes("public_log")
        fp32 = b"\x00" * (1 * 2 * 4)
        mapping = {
            "semantic": "attn_norm",
            "mode": "cpu_serial",
            "layer": 0,
            "row_count": 1,
            "positions": [0],
            "includes_last_layer_gather": False,
        }
        for extra in (
            {"dtype": "float32"},
            {"endian": "big"},
            {"shape": [1, 2]},
            {"history": [1]},
        ):
            body = manifest(
                "q92.records.v1",
                [part("records", "q92.records.json.v1", pinned_bytes("records"), **extra)],
                request_id="fox-records-extra",
                source_kind="measured",
            )
            with self.subTest(records_extra=extra):
                self._expect_invalid(body)
            public_body = manifest(
                "public_log.v1",
                [part("public_log", "qwen4_fast.log_excerpt.v1", public_log, **extra)],
                request_id="fox-log-extra",
                source_kind="public_fixture",
            )
            with self.subTest(public_extra=extra):
                self._expect_invalid(public_body)
        self._expect_invalid(
            manifest(
                "public_log.v1",
                [part("public_log", "qwen4_fast.log_excerpt.v1", public_log)],
                request_id="fox-log-measured",
                source_kind="measured",
            )
        )
        self._expect_invalid(
            manifest(
                "q92.records.v1",
                [part("records", "q92.records.json.v1", pinned_bytes("records"))],
                request_id="fox-records-replay",
                source_kind="replay",
            )
        )
        self._expect_invalid(
            manifest(
                "q92.fp32_rows.v1",
                [
                    part(
                        "raw_fp32",
                        "q92.fp32_rows.bin.v1",
                        fp32,
                        shape=[1, 2],
                        dtype="float32",
                        endian="little",
                        mapping=mapping,
                    )
                ],
                request_id="fox-fp32-public",
                source_kind="public_fixture",
            )
        )
        # Valid JSON metadata declarations still store cleanly.
        valid = _prepare(
            manifest(
                "q92.records.v1",
                [part("records", "q92.records.json.v1", pinned_bytes("records"), dtype="json")],
                request_id="fox-records-json",
                source_kind="measured",
            )
        )
        self.assertEqual(valid.parts[0].summary.dtype, "json")

    def test_http_typed_400_contradictions_do_not_persist_or_consume_quota(self) -> None:
        records = json.loads(pinned_bytes("records"))
        sidecar = json.loads(pinned_bytes("sidecar"))
        replay = json.loads(pinned_bytes("replay"))
        tiny = tiny_q4lg_bytes()
        invalid_bodies: list[dict[str, Any]] = []
        for extra in (
            {"dtype": "float32"},
            {"endian": "big"},
            {"shape": [1, 6]},
            {"history": [1]},
        ):
            invalid_bodies.append(
                manifest(
                    "q4lg.v1",
                    [part("q4lg", "q4lg.bin.v1", tiny, **extra)],
                    request_id="fox-neg-q4lg",
                    source_kind="synthetic",
                )
            )
        invalid_bodies.append(_replay_body(replay, source_kind="measured"))
        invalid_bodies.append(_replay_body(replay, source_kind="replay", history=[99]))
        bad_pos = copy.deepcopy(replay)
        bad_pos["events"]["items"][2]["position"] = 99
        invalid_bodies.append(_replay_body(bad_pos, source_kind="replay"))
        bad_cov = copy.deepcopy(replay)
        bad_cov["result"]["result"]["coverage"]["positions"] = []
        invalid_bodies.append(_replay_body(bad_cov, source_kind="replay"))
        bad_n = copy.deepcopy(records)
        bad_n["n"] = "19"
        invalid_bodies.append(_records_with_sidecar(bad_n, sidecar))
        bad_order = copy.deepcopy(records)
        bad_order["order"] = "BAAB"
        invalid_bodies.append(_records_with_sidecar(bad_order, sidecar))
        bad_counter = copy.deepcopy(records)
        bad_counter["rows"][4]["breakdown"]["prompt"]["steps"][0]["counters"] = {
            "foo": "https://example.invalid/"
        }
        invalid_bodies.append(_records_with_sidecar(bad_counter, sidecar))

        with temp_workdir("q158-fox-neg-") as td, start_chat_fixture(td / "svc") as fixture:
            client = httpx.Client(base_url=fixture.origin, trust_env=False, timeout=15)
            csrf = open_diag_session(client, fixture)
            try:
                url = fixture.base_url + "/artifacts"
                for index, body in enumerate(invalid_bodies):
                    response = post_import(client, fixture, body, csrf=csrf)
                    self.assertEqual(response.status_code, 400, (index, response.text[:300]))
                    self.assertEqual(response.json()["error"]["code"], "invalid_artifact", index)
                listed = client.get(url, headers=fixture.headers())
                self.assertEqual(listed.status_code, 200)
                self.assertEqual(listed.json()["items"], [])
                self.assertEqual(listed.json()["total"], 0)
                # All 8 slots remain available after all rejected contradictions.
                for index in range(8):
                    valid_body = manifest(
                        "q4lg.v1",
                        [part("q4lg", "q4lg.bin.v1", tiny)],
                        request_id=f"fox-valid-q4lg-{index}",
                        source_kind="synthetic",
                    )
                    created = post_import(client, fixture, valid_body, csrf=csrf)
                    self.assertEqual(created.status_code, 201, created.text[:300])
                over = post_import(
                    client,
                    fixture,
                    manifest(
                        "q4lg.v1",
                        [part("q4lg", "q4lg.bin.v1", tiny)],
                        request_id="fox-valid-q4lg-over",
                        source_kind="synthetic",
                    ),
                    csrf=csrf,
                )
                self.assertEqual(over.status_code, 409)
                self.assertEqual(over.json()["error"]["code"], "artifact_capacity")
            finally:
                client.close()


if __name__ == "__main__":
    unittest.main()
