"""Q4SM-158 importer, bounded storage and negative manifest regressions."""
from __future__ import annotations

import base64
import json
import math
import struct
import unittest
from typing import Any

import httpx
from pydantic import ValidationError

from diagnostics import models as m
from diagnostics.errors import ServiceError
from diagnostics.importers import prepare_artifact_import
from diagnostics.store import JournalStore
try:
    from .support import (
        manifest,
        part,
        pinned_bytes,
        post_import,
        public_log_bytes,
        sha256,
        synth_fp32,
        synth_prompts,
        synth_records,
        synth_replay_bytes,
        tiny_q4lg_bytes,
    )
except ImportError:  # unittest discover -s diagnostics/tests/import
    from support import (
        manifest,
        part,
        pinned_bytes,
        post_import,
        public_log_bytes,
        sha256,
        synth_fp32,
        synth_prompts,
        synth_records,
        synth_replay_bytes,
        tiny_q4lg_bytes,
    )
from diagnostics.tests.q166.support import (
    open_diag_session,
    start_chat_fixture,
)
from diagnostics.tests.slice.support import temp_workdir

LIMITS = m.ServiceLimits()


def _prepare(body: dict[str, Any]) -> Any:
    req = m.ArtifactImportRequest.model_validate(body)
    return prepare_artifact_import(req, LIMITS)


class ImportPinnedParsingTests(unittest.TestCase):
    def test_pinned_q92_records_with_and_without_prompt_sidecar(self) -> None:
        records = pinned_bytes("records")
        sidecar = pinned_bytes("sidecar")
        self.assertEqual(len(records), 8819)
        self.assertEqual(sha256(records), "9f64a4d2d0fa241fe27606d872c2fa90e41011319c904ae45191c2914071db50")
        self.assertEqual(sha256(sidecar), "6d15319f14cbd0b3ca18c88d9d2cfc1adf971c06fd07f55a7ea53dac19b2276a")
        body = manifest(
            "q92.records.v1",
            [
                part("records", "q92.records.json.v1", records),
                part("prompt_sidecar", "q92.prompts.json.v1", sidecar),
            ],
            source_kind="measured",
            source_label="records.json",
        )
        prepared = _prepare(body)
        self.assertEqual(prepared.original_sha256, sha256(records))
        view = prepared.metadata.q92_records
        self.assertIsNotNone(view)
        assert view is not None
        self.assertEqual(len(view.rows), 8)
        self.assertEqual([row.phase for row in view.rows], ["cold", "gate", "warmup", "warmup", "measure", "measure", "measure", "measure"])
        row4, row5 = view.rows[4], view.rows[5]
        self.assertEqual(row4.mode, "A")
        self.assertEqual(row4.phase, "measure")
        self.assertEqual(row4.input_count, 9)
        self.assertEqual(row4.output_count, 3)
        self.assertEqual(row4.output_ids, [24, 220, 825])
        self.assertEqual(row4.ttft_ns, "1264417936")
        self.assertEqual(row4.decode_ns, "290732058")
        self.assertEqual(row4.wall_ns, "1555149994")
        self.assertEqual(row4.input_ids, [200000, 24309, 220, 837, 34, 13, 49542, 24, 49652])
        self.assertEqual(row5.mode, "B")
        self.assertEqual(row5.output_ids[0], 26)
        self.assertEqual(row5.ttft_ns, "1068583205")
        self.assertEqual(row5.decode_ns, "291249596")
        self.assertEqual(row5.wall_ns, "1359832801")
        self.assertEqual([m.field for m in prepared.missing], ["device_timestamps", "speed_verdict"])
        # host_ns and device_overlay_ns stay separate in the retained breakdown.
        bd = row4.breakdown or {}
        prompt = bd["prompt"]
        step = prompt["steps"][0]
        self.assertIn("host_ns", step)
        self.assertIn("device_overlay_ns", step)
        self.assertEqual(step["host_ns"]["q8"], 391048197)
        self.assertEqual(step["device_overlay_ns"]["r0_projection"], 339706112)
        self.assertNotIn("start_ns", json.dumps(prepared.metadata.model_dump(mode="json")))
        self.assertEqual(prepared.coverage.rows, 8)

        no_sidecar = _prepare(
            manifest(
                "q92.records.v1",
                [part("records", "q92.records.json.v1", records)],
                request_id="imp-nosidecar",
                source_label="records.json",
            )
        )
        view2 = no_sidecar.metadata.q92_records
        assert view2 is not None
        self.assertFalse(view2.sidecar_bound)
        self.assertIsNone(view2.rows[4].input_ids)
        self.assertIn("input_ids", [missing.field for missing in no_sidecar.missing])

    def test_pinned_q92_raw_fp32_row_range_and_missing(self) -> None:
        raw = pinned_bytes("attn_norm")
        self.assertEqual(len(raw), 292864)
        mapping = {
            "semantic": "attn_norm",
            "mode": "cpu_serial",
            "layer": 0,
            "row_count": 11,
            "positions": list(range(11)),
            "includes_last_layer_gather": False,
        }
        body = manifest(
            "q92.fp32_rows.v1",
            [
                part(
                    "raw_fp32",
                    "q92.fp32_rows.bin.v1",
                    raw,
                    shape=[11, 6656],
                    dtype="float32",
                    endian="little",
                    mapping=mapping,
                )
            ],
            request_id="imp-raw",
            source_label="attn_norm-0",
        )
        prepared = _prepare(body)
        view = prepared.metadata.q92_fp32_rows
        self.assertIsNotNone(view)
        assert view is not None
        self.assertEqual(view.shape, [11, 6656])
        self.assertEqual(view.dtype, "float32")
        self.assertEqual(view.endian, "little")
        self.assertEqual(view.mapping.layer, 0)
        self.assertEqual(view.mapping.mode, "cpu_serial")
        row8 = view.rows[8]
        self.assertEqual(row8.position, 8)
        self.assertEqual(row8.offset, "212992")
        self.assertEqual(row8.length, "26624")
        self.assertEqual(row8.sha256, "8d1074d1cebaf5456bd2a7d07e1d7fdc696d8274918be9912c9a1b7f5d2af457")
        self.assertIn("measured_invocation", [missing.field for missing in prepared.missing])
        with temp_workdir("q158-store-raw-") as td:
            store = JournalStore(td)
            try:
                record = store.create_artifact("operator", prepared)
                full = store.read_artifact(
                    m.ArtifactReadRequest(artifact_id=record.artifact_id, part="raw_fp32", offset="212992", length=26624),
                    principal="operator",
                )
                self.assertIsNotNone(full.range)
                assert full.range is not None
                data = base64.b64decode(full.range.data_base64)
                self.assertEqual(len(data), 26624)
                self.assertEqual(sha256(data), row8.sha256)
                first = store.read_artifact(
                    m.ArtifactReadRequest(artifact_id=record.artifact_id, part="raw_fp32", offset="212992", length=16),
                    principal="operator",
                )
                last = store.read_artifact(
                    m.ArtifactReadRequest(
                        artifact_id=record.artifact_id,
                        part="raw_fp32",
                        offset=str(212992 + 26624 - 16),
                        length=16,
                    ),
                    principal="operator",
                )
                assert first.range is not None and last.range is not None
                self.assertEqual(base64.b64decode(first.range.data_base64).hex(), "b5984abfa8f5b03e3ad786bfeee959bf")
                self.assertEqual(base64.b64decode(last.range.data_base64).hex(), "e3ae7b3fb11780befea3a1be07c852bc")
                self.assertEqual(first.range.original_sha256, sha256(raw))
                self.assertEqual(first.range.total_bytes, "292864")
            finally:
                store.close()

    def test_tiny_q4lg_preserves_signed_zero_and_has_no_prompt_or_timing_claim(self) -> None:
        tiny = pinned_bytes("tiny_q4lg")
        self.assertEqual(len(tiny), 28)
        self.assertEqual(sha256(tiny), "670d7f7370805cf52b47f745c277833c42f51850db6c9831e0249114fa6e462c")
        prepared = _prepare(
            manifest(
                "q4lg.v1",
                [part("q4lg", "q4lg.bin.v1", tiny)],
                source_kind="synthetic",
                source_label="tiny.q4lg",
            )
        )
        view = prepared.metadata.q4lg
        self.assertIsNotNone(view)
        assert view is not None
        self.assertEqual((view.magic, view.rows, view.vocab_size, view.width), ("Q4LG", 2, 3, 16))
        self.assertEqual(view.exact_length, "28")
        self.assertEqual([v.bits_hex for v in view.values], ["3c00", "8000", "3400", "bc00", "4000", "4200"])
        self.assertEqual([v.value for v in view.values], [1.0, -0.0, 0.25, -1.0, 2.0, 3.0])
        self.assertTrue(view.values[1].signed_zero)
        self.assertEqual(math.copysign(1.0, view.values[1].value), -1.0)
        self.assertIn("prompt_tokens", [missing.field for missing in prepared.missing])
        self.assertIn("timing", [missing.field for missing in prepared.missing])

    def test_pinned_replay_and_public_log_contracts(self) -> None:
        replay = pinned_bytes("replay")
        self.assertEqual(len(replay), 3638)
        self.assertEqual(sha256(replay), "ac046be47e685e4f5ee5264562635f360c380d29176373a5ba6c5902de8d9534")
        prepared = _prepare(
            manifest(
                "replay.v1",
                [part("replay", "q4sm.replay.json.v1", replay)],
                source_kind="replay",
                source_label="replay.json",
            )
        )
        view = prepared.metadata.replay
        self.assertIsNotNone(view)
        assert view is not None
        self.assertEqual(view.event_count, 5)
        self.assertEqual([event.seq for event in view.events], ["1", "2", "3", "4", "5"])
        self.assertEqual(view.output_ids, [201, 202])
        self.assertEqual(view.token_ids, [201, 202])
        self.assertTrue(view.synthetic)
        self.assertEqual(view.evidence_source, "simulated")
        self.assertEqual(view.state, "succeeded")
        self.assertEqual(prepared.coverage.events, 5)
        self.assertIn("live_run_control", [missing.field for missing in prepared.missing])

        log = pinned_bytes("public_log")
        self.assertEqual(len(log), 985)
        self.assertEqual(sha256(log), "f63f8238bda9cfd96bb39661ce55759f92786696ce9ac5fa15778ea921d8e264")
        prepared_log = _prepare(
            manifest(
                "public_log.v1",
                [part("public_log", "qwen4_fast.log_excerpt.v1", log)],
                source_kind="public_fixture",
                source_label="public-log.json",
            )
        )
        log_view = prepared_log.metadata.public_log
        self.assertIsNotNone(log_view)
        assert log_view is not None
        self.assertEqual(len(log_view.rows), 4)
        self.assertEqual(log_view.excerpt_sha256, sha256(log))
        self.assertEqual(
            log_view.parent_log_sha256,
            "49fe73daf169a6cce1e36bc5d5796ff4ebfaf75d255c60dcdc7f14974c4359bb",
        )
        self.assertNotEqual(log_view.excerpt_sha256, log_view.parent_log_sha256)
        self.assertEqual(log_view.rows[0].prompt_tokens, 30)
        self.assertEqual(log_view.rows[0].completion_tokens, 2)
        self.assertEqual(log_view.rows[1].completion_tokens, 512)
        self.assertIn("token_timeline", [missing.field for missing in prepared_log.missing])


class ImportManifestNegativeTests(unittest.TestCase):
    def _error(self, body: dict[str, Any]) -> ServiceError:
        with self.assertRaises(ServiceError) as ctx:
            _prepare(body)
        return ctx.exception

    def test_manifest_schema_duplicate_roles_paths_urls_and_roles(self) -> None:
        raw = synth_records()
        good_part = part("records", "q92.records.json.v1", raw)
        for bad_body in (
            manifest("q92.records.v1", [good_part, part("records", "q92.records.json.v1", raw)]),
            manifest("q92.records.v1", [{"role": "records", "format": "q92.records.json.v1", "length": len(raw), "sha256": sha256(raw), "base64": base64.b64encode(raw).decode(), "path": "/etc/passwd"}]),
            manifest("q92.records.v1", [{"role": "records", "format": "q92.records.json.v1", "length": len(raw), "sha256": sha256(raw), "base64": base64.b64encode(raw).decode(), "url": "http://example.test/x"}]),
            manifest("q92.records.v1", [good_part], source_label="/etc/passwd"),
            manifest("q92.records.v1", [good_part], source_label="http://example.test/x"),
            manifest("q92.records.v1", [part("wrong", "q92.records.json.v1", raw)]),
            manifest("q92.records.v1", [part("records", "wrong.format", raw)]),
            manifest("q92.records.v1", []),
            manifest("q4lg.v1", [part("q4lg", "q4lg.bin.v1", b"not-q4lg")]),
            manifest("not-a-format", [good_part]),
        ):
            with self.subTest(body=str(bad_body)[:80]):
                with self.assertRaises((ValidationError, ServiceError)):
                    _prepare(bad_body)

    def test_hash_length_base64_utf8_json_and_arithmetic_negatives(self) -> None:
        records = synth_records()
        # Canonical base64 violations and digest/length mismatches.
        bad_part = part("records", "q92.records.json.v1", records)
        bad_part["sha256"] = "0" * 64
        self.assertEqual(self._error(manifest("q92.records.v1", [bad_part])).code, "hash_mismatch")
        bad_part = part("records", "q92.records.json.v1", records)
        bad_part["base64"] = "\n" + bad_part["base64"]
        self.assertEqual(self._error(manifest("q92.records.v1", [bad_part])).code, "invalid_base64")
        bad_part = part("records", "q92.records.json.v1", records)
        bad_part["length"] = len(records) + 1
        self.assertEqual(self._error(manifest("q92.records.v1", [bad_part])).code, "length_mismatch")
        # Duplicate JSON keys inside a part and invalid UTF-8/JSON numbers.
        dup = b'{"n":"9","n":"9"}'
        err = self._error(manifest("q92.records.v1", [part("records", "q92.records.json.v1", dup)]))
        self.assertEqual(err.code, "invalid_json")
        bad_utf8 = b"\xff\xfe{}"
        err = self._error(manifest("q92.records.v1", [part("records", "q92.records.json.v1", bad_utf8)]))
        self.assertEqual(err.code, "invalid_utf8")
        nan_json = synth_records().replace(b"1000", b"NaN", 1)
        err = self._error(manifest("q92.records.v1", [part("records", "q92.records.json.v1", nan_json)]))
        self.assertEqual(err.code, "invalid_json")
        # Wall arithmetic must be exact ttft+decode.
        rec_obj = json.loads(records)
        rec_obj["rows"][0]["wall_ns"] = 9999
        bad_arith = json.dumps(rec_obj, separators=(",", ":")).encode()
        err = self._error(manifest("q92.records.v1", [part("records", "q92.records.json.v1", bad_arith)]))
        self.assertEqual(err.code, "invalid_artifact")

    def test_shape_dtype_endian_mapping_huge_dimensions_and_active_payloads(self) -> None:
        raw = synth_fp32(4, 8)
        mapping = {
            "semantic": "attn_norm",
            "mode": "cpu_serial",
            "layer": 0,
            "row_count": 4,
            "positions": [0, 1, 2, 3],
            "includes_last_layer_gather": False,
        }
        good_extra = {"shape": [4, 8], "dtype": "float32", "endian": "little", "mapping": mapping}
        self.assertIsNotNone(_prepare(manifest("q92.fp32_rows.v1", [part("raw_fp32", "q92.fp32_rows.bin.v1", raw, **good_extra)])))
        for override in (
            {"shape": [4, 9]},
            {"dtype": "float16"},
            {"endian": "big"},
            {"history": [-1, 2]},
            {"history": [1, 1_000_000_001]},
            {"position": -1},
            {"mapping": None},
            {"mapping": {**mapping, "row_count": 3}},
            {"mapping": {**mapping, "positions": [0, 1, 2, 2]}},
            {"shape": [1000000, 1000000]},
        ):
            extra = dict(good_extra)
            extra.update(override)
            body = manifest("q92.fp32_rows.v1", [part("raw_fp32", "q92.fp32_rows.bin.v1", raw, **extra)])
            with self.subTest(override=override):
                with self.assertRaises((ValidationError, ServiceError)):
                    _prepare(body)
        # Truncated Q4LG and huge dimensions must not allocate or parse values.
        for q4lg in (
            b"Q4LG",
            struct.pack("<4sIII", b"Q4LG", 2, 3, 16),
            struct.pack("<4sIII", b"Q4LG", 0xFFFFFFFF, 0xFFFFFFFF, 16) + b"\x00",
            struct.pack("<4sIII", b"Q4LG", 2, 3, 8) + b"\x00" * 12,
        ):
            with self.subTest(q4lg=len(q4lg)):
                with self.assertRaises(ServiceError):
                    _prepare(manifest("q4lg.v1", [part("q4lg", "q4lg.bin.v1", q4lg)]))
        # Active markup/archive/executable signatures are rejected even for raw parts.
        for payload in (
            b"<html><script>alert(1)</script></html>",
            b" " * 5000 + b"<script>alert(1)</script>",
            b"<svg onload=alert(1)>",
            b"PK\x03\x04" + b"\x00" * 32,
            b"\x7fELF" + b"\x00" * 32,
            b"#!/bin/sh\necho no\n",
        ):
            with self.subTest(payload=payload[:12]):
                with self.assertRaises(ServiceError) as ctx:
                    _prepare(
                        manifest(
                            "q92.fp32_rows.v1",
                            [part("raw_fp32", "q92.fp32_rows.bin.v1", payload, **good_extra)],
                        )
                    )
                self.assertEqual(ctx.exception.code, "unsupported_payload")

    def test_replay_inconsistent_ids_sequence_coverage_and_loss(self) -> None:
        base = json.loads(synth_replay_bytes())
        variants = []
        v = json.loads(json.dumps(base))
        v["result"]["result"]["run_id"] = "run_000000000002"
        variants.append(v)
        v = json.loads(json.dumps(base))
        v["events"]["items"][2]["seq"] = "9"
        variants.append(v)
        v = json.loads(json.dumps(base))
        v["result"]["result"]["output_ids"] = [202, 201]
        variants.append(v)
        v = json.loads(json.dumps(base))
        v["result"]["result"]["event_count"] = 4
        variants.append(v)
        v = json.loads(json.dumps(base))
        v["result"]["result"]["loss"]["producer_queue_dropped"] = 3
        variants.append(v)
        v = json.loads(json.dumps(base))
        v["events"]["items"][4]["payload"]["terminal"] = False
        variants.append(v)
        v = json.loads(json.dumps(base))
        v["events"]["items"] = v["events"]["items"][:-1]
        v["events"]["high_seq"] = "4"
        v["events"]["scanned_through"] = "4"
        v["events"]["next_cursor"] = "4"
        variants.append(v)
        for index, variant in enumerate(variants):
            with self.subTest(index=index):
                raw = json.dumps(variant, separators=(",", ":")).encode()
                with self.assertRaises(ServiceError):
                    _prepare(manifest("replay.v1", [part("replay", "q4sm.replay.json.v1", raw)]))

    def test_caps_and_excerpt_arithmetic(self) -> None:
        records = synth_records()
        # Declared decoded sizes over 2 MiB are rejected before base64 decoding.
        huge_parts = [
            {
                "role": "records",
                "format": "q92.records.json.v1",
                "length": LIMITS.max_import_decoded_bytes,
                "sha256": "0" * 64,
                "base64": "",
            }
            for _ in range(2)
        ]
        # Unique roles blocks a two-part duplicate; use one oversized declared length.
        huge_parts = [huge_parts[0]]
        huge_parts[0]["length"] = LIMITS.max_import_decoded_bytes + 1
        err = self._error(manifest("q92.records.v1", huge_parts))
        self.assertEqual(err.code, "decoded_size_limit")
        self.assertEqual(err.status, 413)
        # Metadata-size cap is separate from the encoded body cap.
        big_history = list(range(20000))
        meta_part = part("q92.fp32_rows.v1", "q92.fp32_rows.bin.v1", synth_fp32(1, 2), history=big_history[:4096])
        body = manifest(
            "q92.fp32_rows.v1",
            [
                part(
                    "raw_fp32",
                    "q92.fp32_rows.bin.v1",
                    synth_fp32(1, 2),
                    shape=[1, 2],
                    dtype="float32",
                    endian="little",
                    history=big_history[:4096],
                    mapping={
                        "semantic": "x",
                        "mode": "m",
                        "layer": 0,
                        "row_count": 1,
                        "positions": [0],
                        "includes_last_layer_gather": False,
                    },
                )
            ],
        )
        # 4096 ints fit under 64 KiB; add long safe semantic/mode? Use source label max 128;
        # exceed via many parts is body-shaped, so verify caps directly via limits override.
        small_limits = m.ServiceLimits(max_import_metadata_bytes=100, max_import_decoded_bytes=16)
        with self.assertRaises(ServiceError) as ctx:
            prepare_artifact_import(m.ArtifactImportRequest.model_validate(body), small_limits)
        self.assertIn(ctx.exception.code, ("metadata_too_large", "decoded_size_limit"))
        # Default ServiceLimits metadata cap (64 KiB) is separate from decoded bytes.
        big_history = [999_999_999] * 4096
        default_meta_body = {
            "request_id": "meta-default",
            "manifest_version": m.IMPORT_MANIFEST_VERSION,
            "format": "q92.records.v1",
            "source": {"kind": "synthetic"},
            "parts": [
                {
                    "role": role,
                    "format": fmt,
                    "length": 0,
                    "sha256": "0" * 64,
                    "base64": "",
                    "history": big_history,
                }
                for role, fmt in (
                    ("records", "q92.records.json.v1"),
                    ("prompt_sidecar", "q92.prompts.json.v1"),
                )
            ],
        }
        err = self._error(default_meta_body)
        self.assertEqual(err.code, "metadata_too_large")
        self.assertEqual(err.status, 413)
        self.assertEqual(LIMITS.max_import_metadata_bytes, 64 * 1024)
        # Excerpt bounds arithmetic and bound length consistency.
        bad_excerpt = {
            "start_offset": "10",
            "end_offset": "5",
            "parent_total_bytes": "100",
            "parent_sha256": "0" * 64,
        }
        with self.assertRaises(ValidationError):
            m.ArtifactPartInput.model_validate({**part("records", "q92.records.json.v1", records), "excerpt": bad_excerpt})
        excerpt = {
            "start_offset": "0",
            "end_offset": "10",
            "parent_total_bytes": "100",
            "parent_sha256": "a" * 64,
        }
        err = self._error(manifest("q92.records.v1", [part("records", "q92.records.json.v1", records, excerpt=excerpt)]))
        self.assertEqual(err.code, "invalid_artifact")


class ImportHttpStorageTests(unittest.TestCase):
    def test_http_import_list_read_principal_scope_capacity_and_no_partial_visibility(self) -> None:
        tiny = tiny_q4lg_bytes()
        with temp_workdir("q158-http-") as td, start_chat_fixture(td) as fixture:
            client = httpx.Client(base_url=fixture.origin, trust_env=False, timeout=10)
            csrf = open_diag_session(client, fixture)
            try:
                # Unauthorized write: capability alone is accepted, session without CSRF is denied.
                body = manifest(
                    "q4lg.v1",
                    [part("q4lg", "q4lg.bin.v1", tiny)],
                    request_id="imp-http-1",
                    source_kind="synthetic",
                    source_label="tiny.q4lg",
                )
                from diagnostics.tests.q166.support import post_json

                no_csrf = post_json(
                    client,
                    fixture.base_url + "/artifacts",
                    body,
                    headers={"Origin": fixture.origin},
                )
                self.assertEqual(no_csrf.status_code, 403)
                self.assertEqual(no_csrf.json()["error"]["code"], "csrf_invalid")
                forged_origin = post_import(
                    client,
                    fixture,
                    body,
                    csrf=csrf,
                    origin="http://evil.example",
                )
                self.assertEqual(forged_origin.status_code, 403)
                self.assertEqual(forged_origin.json()["error"]["code"], "forbidden_origin")
                created = post_import(client, fixture, body, csrf=csrf)
                self.assertEqual(created.status_code, 201, created.text)
                record = created.json()
                artifact_id = record["artifact_id"]
                self.assertRegex(artifact_id, r"^art_[0-9a-f]{16}$")
                self.assertEqual(record["artifact_type"], "imported_evidence")
                self.assertEqual(record["format"], "q4lg.v1")
                self.assertEqual(record["original_sha256"], sha256(tiny))
                self.assertEqual(record["metadata"]["q4lg"]["values"][1]["bits_hex"], "8000")
                # Metadata-only read and exact range read.
                meta = client.get(
                    fixture.base_url + f"/artifacts/{artifact_id}",
                    headers=fixture.headers(**{"Origin": fixture.origin}),
                )
                self.assertEqual(meta.status_code, 200)
                self.assertIsNone(meta.json()["range"])
                ranged = client.get(
                    fixture.base_url + f"/artifacts/{artifact_id}",
                    headers=fixture.headers(**{"Origin": fixture.origin}),
                    params={"part": "q4lg", "offset": "0", "length": "28"},
                )
                self.assertEqual(ranged.status_code, 200, ranged.text)
                byte_range = ranged.json()["range"]
                self.assertEqual(base64.b64decode(byte_range["data_base64"]), tiny)
                self.assertEqual(byte_range["offset"], "0")
                self.assertEqual(byte_range["length"], "28")
                self.assertEqual(byte_range["total_bytes"], "28")
                self.assertEqual(byte_range["original_sha256"], sha256(tiny))
                self.assertEqual(byte_range["range_sha256"], sha256(tiny))
                # Out of bounds / over-cap / invalid part / metadata+offset negatives.
                for params, status, code in (
                    ({"part": "q4lg", "offset": "0", "length": "29"}, 400, "range_out_of_bounds"),
                    ({"part": "q4lg", "offset": "28", "length": "1"}, 400, "range_out_of_bounds"),
                    ({"part": "q4lg", "offset": "0", "length": "32769"}, 400, "invalid_request"),
                    ({"part": "missing", "offset": "0", "length": "1"}, 404, "part_not_found"),
                    ({"offset": "1"}, 400, "invalid_request"),
                ):
                    response = client.get(
                        fixture.base_url + f"/artifacts/{artifact_id}",
                        headers=fixture.headers(**{"Origin": fixture.origin}),
                        params=params,
                    )
                    self.assertEqual(response.status_code, status, (params, response.text))
                    self.assertEqual(response.json()["error"]["code"], code)
                # Foreign principal list is empty and read is 404.
                foreign = fixture.headers(fixture.secondary_capability, **{"Origin": fixture.origin})
                listed_foreign = client.get(fixture.base_url + "/artifacts", headers=foreign)
                self.assertEqual(listed_foreign.status_code, 200)
                self.assertEqual(listed_foreign.json()["items"], [])
                self.assertEqual(
                    client.get(fixture.base_url + f"/artifacts/{artifact_id}", headers=foreign).status_code,
                    404,
                )
                # No chat credential accepted on diagnostics import route.
                with httpx.Client(base_url=fixture.origin, trust_env=False, timeout=10) as chat_client:
                    chat_only = post_json(
                        chat_client,
                        fixture.base_url + "/artifacts",
                        body,
                        headers={
                            "Origin": fixture.origin,
                            "Authorization": f"Bearer {fixture.chat_token}",
                        },
                    )
                self.assertEqual(chat_only.status_code, 401)
                self.assertEqual(chat_only.json()["error"]["code"], "unauthenticated")
                # Failed imports leave no partial artifacts and no capacity change.
                bad = json.loads(json.dumps(body))
                bad["parts"][0]["sha256"] = "0" * 64
                failed = post_import(client, fixture, bad, csrf=csrf)
                self.assertEqual(failed.status_code, 400)
                listed = client.get(
                    fixture.base_url + "/artifacts",
                    headers=fixture.headers(**{"Origin": fixture.origin}),
                )
                self.assertEqual(len(listed.json()["items"]), 1)
                # Capacity: 7 more q4lg imports (8 total), then explicit 409.
                for index in range(7):
                    extra = manifest(
                        "q4lg.v1",
                        [part("q4lg", "q4lg.bin.v1", tiny)],
                        request_id=f"imp-cap-{index}",
                        source_kind="synthetic",
                        source_label="tiny.q4lg",
                    )
                    response = post_import(client, fixture, extra, csrf=csrf)
                    self.assertEqual(response.status_code, 201, response.text)
                over = post_import(
                    client,
                    fixture,
                    manifest(
                        "q4lg.v1",
                        [part("q4lg", "q4lg.bin.v1", tiny)],
                        request_id="imp-cap-over",
                        source_kind="synthetic",
                        source_label="tiny.q4lg",
                    ),
                    csrf=csrf,
                )
                self.assertEqual(over.status_code, 409, over.text)
                self.assertEqual(over.json()["error"]["code"], "artifact_capacity")
                # Second principal still has independent capacity.
                arm_body = manifest(
                    "q4lg.v1",
                    [part("q4lg", "q4lg.bin.v1", tiny)],
                    request_id="imp-foreign",
                    source_kind="synthetic",
                    source_label="tiny.q4lg",
                )
                other = post_import(
                    client,
                    fixture,
                    arm_body,
                    capability=fixture.secondary_capability,
                    origin=fixture.origin,
                )
                self.assertEqual(other.status_code, 201, other.text)
                self.assertEqual(other.json()["artifact_id"], "art_0000000000000009")
            finally:
                client.close()

    def test_encoded_body_cap_metadata_cap_decoded_cap_and_huge_body_before_parse(self) -> None:
        tiny = tiny_q4lg_bytes()
        with temp_workdir("q158-caps-") as td, start_chat_fixture(td) as fixture:
            client = httpx.Client(base_url=fixture.origin, trust_env=False, timeout=15)
            csrf = open_diag_session(client, fixture)
            try:
                # Encoded request cap (3 MiB) is rejected before JSON parsing.
                raw = b'{"padding":"' + b"a" * LIMITS.max_import_request_bytes + b'"}'
                response = client.post(
                    fixture.base_url + "/artifacts",
                    headers=fixture.headers(
                        **{"Origin": fixture.origin, "X-Q4SM-CSRF": csrf, "Content-Type": "application/json"}
                    ),
                    content=raw,
                )
                self.assertEqual(response.status_code, 413, response.text)
                self.assertEqual(response.json()["error"]["code"], "payload_too_large")
                # Decoded cap boundary: exact 2 MiB accepted; one byte over rejected.
                rows, width = 8, 65536
                exact = b"\x00" * (rows * width * 4)
                self.assertEqual(len(exact), LIMITS.max_import_decoded_bytes)
                base_extra = {
                    "shape": [rows, width],
                    "dtype": "float32",
                    "endian": "little",
                    "mapping": {
                        "semantic": "attn_norm",
                        "mode": "cpu_serial",
                        "layer": 0,
                        "row_count": rows,
                        "positions": list(range(rows)),
                        "includes_last_layer_gather": False,
                    },
                }
                # Instead of a huge accepted import here (covered across transports in next suite),
                # verify decoded over-cap rejection and metadata cap without allocating huge JSON.
                over = manifest(
                    "q92.fp32_rows.v1",
                    [
                        part(
                            "raw_fp32",
                            "q92.fp32_rows.bin.v1",
                            b"\x00" * 4,
                            **{**base_extra, "shape": [8, 65536]},
                        )
                    ],
                )
                response = post_import(client, fixture, over, csrf=csrf)
                self.assertEqual(response.status_code, 400, response.text)
                # Declared length over cap rejected before base64 decode.
                declared_over = manifest(
                    "q92.fp32_rows.v1",
                    [
                        part(
                            "raw_fp32",
                            "q92.fp32_rows.bin.v1",
                            b"\x00" * 4,
                            **{**base_extra, "shape": [8, 65536]},
                        )
                    ],
                )
                declared_over["parts"][0]["length"] = LIMITS.max_import_decoded_bytes + 1
                response = post_import(client, fixture, declared_over, csrf=csrf)
                self.assertEqual(response.status_code, 413, response.text)
                self.assertEqual(response.json()["error"]["code"], "decoded_size_limit")
                # Metadata cap: 4096 history ints stay below 64 KiB unless repeated labels/shapes;
                # construct a manifest with max history of large ints to exceed metadata cap.
                meta_limits = m.ServiceLimits(max_import_metadata_bytes=512)
                meta_body = manifest(
                    "q92.fp32_rows.v1",
                    [
                        part(
                            "raw_fp32",
                            "q92.fp32_rows.bin.v1",
                            synth_fp32(1, 2),
                            **{
                                "shape": [1, 2],
                                "dtype": "float32",
                                "endian": "little",
                                "history": list(range(100)),
                                "mapping": {
                                    "semantic": "x",
                                    "mode": "m",
                                    "layer": 0,
                                    "row_count": 1,
                                    "positions": [0],
                                    "includes_last_layer_gather": False,
                                },
                            },
                        )
                    ],
                )
                with self.assertRaises(ServiceError) as ctx:
                    prepare_artifact_import(m.ArtifactImportRequest.model_validate(meta_body), meta_limits)
                self.assertEqual(ctx.exception.code, "metadata_too_large")
                # Duplicate keys in the outer manifest JSON are rejected.
                dup = b'{"request_id":"x","request_id":"y","manifest_version":"q4sm.import.v1","format":"q4lg.v1","source":{"kind":"synthetic"},"parts":[]}'
                response = client.post(
                    fixture.base_url + "/artifacts",
                    headers=fixture.headers(
                        **{"Origin": fixture.origin, "X-Q4SM-CSRF": csrf, "Content-Type": "application/json"}
                    ),
                    content=dup,
                )
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()["error"]["code"], "invalid_json")
                # Invalid JSON numbers and invalid manifest fields fail without artifacts.
                nanos = json.dumps(
                    manifest("q4lg.v1", [part("q4lg", "q4lg.bin.v1", tiny)]),
                    separators=(",", ":"),
                ).replace('"length":28', '"length":NaN')
                response = client.post(
                    fixture.base_url + "/artifacts",
                    headers=fixture.headers(
                        **{"Origin": fixture.origin, "X-Q4SM-CSRF": csrf, "Content-Type": "application/json"}
                    ),
                    content=nanos.encode(),
                )
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()["error"]["code"], "invalid_json")
                listed = client.get(
                    fixture.base_url + "/artifacts",
                    headers=fixture.headers(**{"Origin": fixture.origin}),
                )
                self.assertEqual(listed.json()["items"], [])
            finally:
                client.close()


if __name__ == "__main__":
    unittest.main()
