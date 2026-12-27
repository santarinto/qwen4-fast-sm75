"""Q4SM-158 actual HTTP/fixture/CLI/SDK MCP parity, permissions and cap boundaries."""
from __future__ import annotations

import anyio
import base64
import json
import unittest
from typing import Any

import httpx
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from starlette.testclient import TestClient

from diagnostics import models as m
from diagnostics.app import create_app
from diagnostics.auth import AuthState
from diagnostics.simulator import RunManager
from diagnostics.store import JournalStore

try:
    from .support import (
        manifest,
        part,
        pinned_bytes,
        post_import,
        sha256,
        tiny_q4lg_bytes,
    )
except ImportError:
    from support import (
        manifest,
        part,
        pinned_bytes,
        post_import,
        sha256,
        tiny_q4lg_bytes,
    )
from diagnostics.tests.q166.support import (
    open_diag_session,
    post_json,
    start_chat_fixture,
)
from diagnostics.tests.slice.support import (
    REPO_ROOT,
    canonical_digest,
    fake_iq_processes,
    run_cli_offline,
    temp_workdir,
)
try:
    from .support import public_log_bytes
except ImportError:
    from support import public_log_bytes
from diagnostics.tests.q166.test_chat_binding import mcp_params


def _mcp_call(session_params: StdioServerParameters) -> dict[str, Any]:
    async def flow() -> dict[str, Any]:
        async with stdio_client(session_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools = await session.list_tools()
                names = [tool.name for tool in tools.tools]
                out: dict[str, Any] = {"tools": names}
                # Pinned q4lg via MCP.
                tiny = tiny_q4lg_bytes()
                q4lg_body = manifest(
                    "q4lg.v1",
                    [part("q4lg", "q4lg.bin.v1", tiny)],
                    request_id="mcp-q4lg",
                    source_kind="synthetic",
                    source_label="tiny.q4lg",
                )
                q4lg = await session.call_tool("diag_v1_artifact_import", q4lg_body)
                assert not q4lg.isError, q4lg.structuredContent
                q4lg_record = q4lg.structuredContent
                out["q4lg"] = q4lg_record
                meta = await session.call_tool(
                    "diag_v1_artifact_read", {"artifact_id": q4lg_record["artifact_id"]}
                )
                assert not meta.isError and meta.structuredContent["range"] is None
                out["q4lg_meta"] = meta.structuredContent
                ranged = await session.call_tool(
                    "diag_v1_artifact_read",
                    {"artifact_id": q4lg_record["artifact_id"], "part": "q4lg", "offset": "0", "length": 28},
                )
                assert not ranged.isError
                assert base64.b64decode(ranged.structuredContent["range"]["data_base64"]) == tiny
                out["q4lg_range"] = ranged.structuredContent
                listed = await session.call_tool("diag_v1_artifacts_list", {"limit": 100})
                assert not listed.isError
                out["list"] = listed.structuredContent
                # Pinned 9-diag via MCP.
                records = pinned_bytes("records")
                sidecar = pinned_bytes("sidecar")
                rec_body = manifest(
                    "q92.records.v1",
                    [
                        part("records", "q92.records.json.v1", records),
                        part("prompt_sidecar", "q92.prompts.json.v1", sidecar),
                    ],
                    request_id="mcp-records",
                    source_kind="measured",
                    source_label="records.json",
                )
                rec = await session.call_tool("diag_v1_artifact_import", rec_body)
                assert not rec.isError, rec.structuredContent
                out["records"] = rec.structuredContent
                # Negative through MCP is a typed isError, never a crash.
                bad_body = manifest(
                    "q92.records.v1",
                    [part("records", "q92.records.json.v1", records)],
                    request_id="mcp-bad",
                )
                bad_body["parts"][0]["sha256"] = "0" * 64
                bad = await session.call_tool("diag_v1_artifact_import", bad_body)
                assert bad.isError and bad.structuredContent["error"]["code"] == "hash_mismatch"
                out["bad_error"] = bad.structuredContent
                return out

    return anyio.run(flow)


class ImportTransportParityTests(unittest.TestCase):
    def test_http_lab_fixture_cli_and_sdk_mcp_import_read_parity_and_isolation(self) -> None:
        with temp_workdir("q158-parity-") as td:
            sandbox = td / "sandbox"
            sandbox.mkdir()
            records = pinned_bytes("records")
            sidecar = pinned_bytes("sidecar")
            raw = pinned_bytes("attn_norm")
            (sandbox / "records.json").write_bytes(records)
            (sandbox / "fixtures.json").write_bytes(sidecar)
            (sandbox / "attn_norm-0").write_bytes(raw)
            with start_chat_fixture(td / "svc") as fixture:
                client = httpx.Client(base_url=fixture.origin, trust_env=False, timeout=20)
                csrf = open_diag_session(client, fixture)
                try:
                    # HTTP capability import with prompt sidecar.
                    records_body = manifest(
                        "q92.records.v1",
                        [
                            part("records", "q92.records.json.v1", records),
                            part("prompt_sidecar", "q92.prompts.json.v1", sidecar),
                        ],
                        request_id="http-records",
                        source_kind="measured",
                        source_label="records.json",
                    )
                    http_created = post_import(client, fixture, records_body, capability=fixture.capability)
                    self.assertEqual(http_created.status_code, 201, http_created.text)
                    http_record = http_created.json()
                    self.assertEqual(http_record["original_sha256"], sha256(records))
                    # Lab-fixture session/CSRF import of raw FP32 rows at pinned mapping.
                    mapping = {
                        "semantic": "attn_norm",
                        "mode": "cpu_serial",
                        "layer": 0,
                        "row_count": 11,
                        "positions": list(range(11)),
                        "includes_last_layer_gather": False,
                    }
                    raw_body = manifest(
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
                        request_id="session-raw",
                        source_kind="measured",
                        source_label="attn_norm-0",
                    )
                    session_created = post_import(client, fixture, raw_body, csrf=csrf)
                    self.assertEqual(session_created.status_code, 201, session_created.text)
                    raw_record = session_created.json()
                    self.assertEqual(raw_record["original_sha256"], sha256(raw))
                    raw_id = raw_record["artifact_id"]
                    # MCP reads the exact artifact imported over HTTP/session.
                    async def read_via_mcp() -> dict[str, Any]:
                        async with stdio_client(mcp_params(fixture)) as (r, w):
                            async with ClientSession(r, w) as session:
                                await session.initialize()
                                listed = await session.call_tool("diag_v1_artifacts_list", {"limit": 100})
                                assert not listed.isError
                                record_res = await session.call_tool(
                                    "diag_v1_artifact_read", {"artifact_id": http_record["artifact_id"]}
                                )
                                assert not record_res.isError
                                raw_res = await session.call_tool(
                                    "diag_v1_artifact_read",
                                    {"artifact_id": raw_id, "part": "raw_fp32", "offset": "212992", "length": 26624},
                                )
                                assert not raw_res.isError
                                first = await session.call_tool(
                                    "diag_v1_artifact_read",
                                    {"artifact_id": raw_id, "part": "raw_fp32", "offset": "212992", "length": 16},
                                )
                                last = await session.call_tool(
                                    "diag_v1_artifact_read",
                                    {"artifact_id": raw_id, "part": "raw_fp32", "offset": str(212992 + 26624 - 16), "length": 16},
                                )
                                return {
                                    "list": listed.structuredContent,
                                    "record": record_res.structuredContent,
                                    "raw": raw_res.structuredContent,
                                    "first": first.structuredContent,
                                    "last": last.structuredContent,
                                }

                    mcp_data = anyio.run(read_via_mcp)
                    http_meta = client.get(
                        fixture.base_url + f"/artifacts/{http_record['artifact_id']}",
                        headers=fixture.headers(),
                    ).json()
                    self.assertEqual(canonical_digest(mcp_data["record"]), canonical_digest(http_meta))
                    self.assertEqual(mcp_data["record"]["artifact"]["metadata"]["q92_records"]["rows"][4]["ttft_ns"], "1264417936")
                    self.assertEqual(mcp_data["record"]["artifact"]["metadata"]["q92_records"]["rows"][4]["output_ids"], [24, 220, 825])
                    self.assertEqual(mcp_data["record"]["artifact"]["metadata"]["q92_records"]["rows"][5]["output_ids"][0], 26)
                    self.assertEqual(mcp_data["record"]["artifact"]["metadata"]["q92_records"]["rows"][4]["input_ids"], [200000, 24309, 220, 837, 34, 13, 49542, 24, 49652])
                    self.assertEqual(base64.b64decode(mcp_data["raw"]["range"]["data_base64"])[:16].hex(), "b5984abfa8f5b03e3ad786bfeee959bf")
                    self.assertEqual(base64.b64decode(mcp_data["raw"]["range"]["data_base64"])[-16:].hex(), "e3ae7b3fb11780befea3a1be07c852bc")
                    self.assertEqual(base64.b64decode(mcp_data["first"]["range"]["data_base64"]).hex(), "b5984abfa8f5b03e3ad786bfeee959bf")
                    self.assertEqual(base64.b64decode(mcp_data["last"]["range"]["data_base64"]).hex(), "e3ae7b3fb11780befea3a1be07c852bc")
                    self.assertEqual(mcp_data["raw"]["range"]["offset"], "212992")
                    self.assertEqual(mcp_data["raw"]["range"]["length"], "26624")
                    self.assertEqual(mcp_data["raw"]["range"]["total_bytes"], "292864")
                    # HTTP range and CLI read match MCP canonical bodies.
                    http_raw = client.get(
                        fixture.base_url + f"/artifacts/{raw_id}",
                        headers=fixture.headers(),
                        params={"part": "raw_fp32", "offset": "212992", "length": "26624"},
                    ).json()
                    self.assertEqual(canonical_digest(http_raw), canonical_digest(mcp_data["raw"]))
                    # Exact 32 KiB decoded range succeeds; one byte over is rejected.
                    max_range = client.get(
                        fixture.base_url + f"/artifacts/{raw_id}",
                        headers=fixture.headers(),
                        params={"part": "raw_fp32", "offset": "0", "length": "32768"},
                    )
                    self.assertEqual(max_range.status_code, 200, max_range.text[:300])
                    decoded_max = base64.b64decode(max_range.json()["range"]["data_base64"])
                    self.assertEqual(len(decoded_max), 32768)
                    self.assertEqual(decoded_max, raw[:32768])
                    over_range = client.get(
                        fixture.base_url + f"/artifacts/{raw_id}",
                        headers=fixture.headers(),
                        params={"part": "raw_fp32", "offset": "0", "length": "32769"},
                    )
                    self.assertEqual(over_range.status_code, 400)
                    self.assertEqual(over_range.json()["error"]["code"], "invalid_request")
                    cli_read = run_cli_offline(
                        fixture.runtime_dir,
                        "artifact-read",
                        raw_id,
                        "--part",
                        "raw_fp32",
                        "--offset",
                        "212992",
                        "--length",
                        "26624",
                    )
                    self.assertEqual(cli_read.returncode, 0, cli_read.stderr)
                    self.assertEqual(canonical_digest(json.loads(cli_read.stdout)), canonical_digest(http_raw))
                    cli_meta = run_cli_offline(fixture.runtime_dir, "artifact-read", http_record["artifact_id"])
                    self.assertEqual(cli_meta.returncode, 0, cli_meta.stderr)
                    self.assertEqual(canonical_digest(json.loads(cli_meta.stdout)), canonical_digest(http_meta))
                    # CLI imports replay, HTTP/MCP read it.
                    replay_path = sandbox / "replay.json"
                    replay_path.write_bytes(pinned_bytes("replay"))
                    replay_manifest = manifest(
                        "replay.v1",
                        [part("replay", "q4sm.replay.json.v1", pinned_bytes("replay"))],
                        request_id="cli-replay",
                        source_kind="replay",
                        source_label="replay.json",
                    )
                    manifest_path = sandbox / "replay-manifest.json"
                    manifest_path.write_text(json.dumps(replay_manifest, separators=(",", ":")), encoding="utf-8")
                    cli_import = run_cli_offline(
                        fixture.runtime_dir, "artifact-import", "--manifest", str(manifest_path)
                    )
                    self.assertEqual(cli_import.returncode, 0, cli_import.stderr)
                    cli_record = json.loads(cli_import.stdout)
                    self.assertEqual(cli_record["format"], "replay.v1")
                    self.assertEqual(cli_record["original_sha256"], sha256(pinned_bytes("replay")))
                    self.assertTrue(cli_record["metadata"]["replay"]["synthetic"])
                    http_replay = client.get(
                        fixture.base_url + f"/artifacts/{cli_record['artifact_id']}",
                        headers=fixture.headers(),
                    ).json()
                    self.assertEqual(canonical_digest(http_replay["artifact"]), canonical_digest(cli_record))
                    # Public log import over HTTP; clipped excerpt vs parent digest explicit.
                    pub = public_log_bytes()
                    pub_created = post_import(
                        client,
                        fixture,
                        manifest(
                            "public_log.v1",
                            [part("public_log", "qwen4_fast.log_excerpt.v1", pub)],
                            request_id="http-log",
                            source_kind="public_fixture",
                            source_label="public-log.json",
                        ),
                        capability=fixture.capability,
                    )
                    self.assertEqual(pub_created.status_code, 201, pub_created.text)
                    pub_data = pub_created.json()["metadata"]["public_log"]
                    self.assertEqual(pub_data["excerpt_sha256"], sha256(pub))
                    self.assertEqual(
                        pub_data["parent_log_sha256"],
                        "49fe73daf169a6cce1e36bc5d5796ff4ebfaf75d255c60dcdc7f14974c4359bb",
                    )
                    self.assertEqual(len(pub_data["rows"]), 4)
                    # Actual MCP import for q4lg and 9-diag; CLI list sees them.
                    mcp_result = _mcp_call(mcp_params(fixture))
                    expected_tools = [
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
                    ]
                    self.assertEqual(mcp_result["tools"], expected_tools)
                    self.assertEqual(mcp_result["q4lg"]["metadata"]["q4lg"]["values"][1]["bits_hex"], "8000")
                    self.assertEqual(mcp_result["q4lg"]["metadata"]["q4lg"]["values"][1]["value"], -0.0)
                    self.assertEqual(mcp_result["q4lg_range"]["range"]["range_sha256"], sha256(tiny_q4lg_bytes()))
                    self.assertEqual(mcp_result["records"]["original_sha256"], sha256(records))
                    self.assertEqual(mcp_result["records"]["metadata"]["q92_records"]["rows"][4]["ttft_ns"], "1264417936")
                    self.assertEqual(mcp_result["bad_error"]["error"]["code"], "hash_mismatch")
                    cli_list = run_cli_offline(fixture.runtime_dir, "artifacts-list", "--limit", "100")
                    self.assertEqual(cli_list.returncode, 0, cli_list.stderr)
                    cli_items = {item["artifact_id"] for item in json.loads(cli_list.stdout)["items"]}
                    http_list = client.get(
                        fixture.base_url + "/artifacts",
                        headers=fixture.headers(),
                        params={"limit": "100"},
                    ).json()
                    self.assertEqual(cli_items, {item["artifact_id"] for item in http_list["items"]})
                    # Foreign principal list empty/read 404; own import independent.
                    foreign_headers = fixture.headers(fixture.secondary_capability)
                    self.assertEqual(
                        client.get(fixture.base_url + "/artifacts", headers=foreign_headers).json()["items"],
                        [],
                    )
                    self.assertEqual(
                        client.get(
                            fixture.base_url + f"/artifacts/{http_record['artifact_id']}",
                            headers=foreign_headers,
                        ).status_code,
                        404,
                    )
                    # Imported replay run_id must not authorize control or overwrite a live run.
                    occupant = post_json(
                        client,
                        fixture.base_url + "/runs",
                        {
                            "request_id": "live-occupant",
                            "source": {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"},
                            "preset": "sim_two_token_v1",
                        },
                        headers=fixture.headers(**{"Content-Type": "application/json"}),
                    )
                    self.assertEqual(occupant.status_code, 202, occupant.text)
                    occupant_run_id = occupant.json()["run_id"]
                    # Imported replay uses this same run_... ID; live journal row keeps its own identity.
                    self.assertEqual(occupant_run_id, "run_000000000001")
                    self.assertEqual(
                        cli_record["metadata"]["replay"]["run_id"], occupant_run_id
                    )
                    live_status = client.get(
                        fixture.base_url + f"/runs/{occupant_run_id}",
                        headers=fixture.headers(),
                    )
                    self.assertEqual(live_status.status_code, 200, live_status.text)
                    self.assertEqual(live_status.json()["request_id"], "live-occupant")
                    self.assertEqual(
                        live_status.json()["descriptor"]["fixture_id"], "sim_two_token_v1"
                    )
                    # Simulated run may finish quickly; cancellation/status by artifact ID still never maps to a run.
                    artifact_cancel = post_json(
                        client,
                        fixture.base_url + f"/runs/{cli_record['artifact_id']}/cancel",
                        {"request_id": "artifact-cancel"},
                        headers=fixture.headers(**{"Content-Type": "application/json"}),
                    )
                    self.assertEqual(artifact_cancel.status_code, 400)
                    artifact_status = client.get(
                        fixture.base_url + f"/runs/{cli_record['artifact_id']}",
                        headers=fixture.headers(),
                    )
                    self.assertEqual(artifact_status.status_code, 400)
                    # Artifact read itself never exposes run control fields.
                    self.assertNotIn("state", http_replay["artifact"])
                    self.assertNotIn("controls", json.loads(cli_import.stdout))
                    # Request logs carry metadata only, never artifact payload bytes.
                    request_log = (
                        fixture.request_log.read_text(encoding="utf-8")
                        if fixture.request_log.is_file()
                        else ""
                    )
                    for secret_payload in (
                        records,
                        sidecar,
                        raw,
                        pinned_bytes("replay"),
                        public_log_bytes(),
                    ):
                        encoded = base64.b64encode(secret_payload).decode("ascii")
                        self.assertNotIn(encoded[:64], request_log)
                        self.assertNotIn(encoded[-64:], request_log)
                finally:
                    client.close()
            self.assertEqual(fake_iq_processes(), [])

    def test_decoded_2mib_cap_across_http_lab_session_cli_and_sdk_mcp(self) -> None:
        rows, width = 8, 65536
        exact = b"\x00" * (rows * width * 4)
        self.assertEqual(len(exact), m.ServiceLimits().max_import_decoded_bytes)
        mapping = {
            "semantic": "attn_norm",
            "mode": "cpu_serial",
            "layer": 0,
            "row_count": rows,
            "positions": list(range(rows)),
            "includes_last_layer_gather": False,
        }
        body = manifest(
            "q92.fp32_rows.v1",
            [
                part(
                    "raw_fp32",
                    "q92.fp32_rows.bin.v1",
                    exact,
                    shape=[rows, width],
                    dtype="float32",
                    endian="little",
                    mapping=mapping,
                )
            ],
            request_id="cap-http",
            source_kind="measured",
            source_label="attn_norm-0",
        )
        body_json = json.dumps(body, separators=(",", ":")).encode("utf-8")
        self.assertLessEqual(len(body_json), m.ServiceLimits().max_import_request_bytes)
        with temp_workdir("q158-cap-transports-") as td, start_chat_fixture(td / "svc") as fixture:
            client = httpx.Client(base_url=fixture.origin, trust_env=False, timeout=30)
            csrf = open_diag_session(client, fixture)
            try:
                # 1. Actual HTTP capability transport at exact decoded cap.
                http_resp = post_json(
                    client,
                    fixture.base_url + "/artifacts",
                    body,
                    headers=fixture.headers(**{"Content-Type": "application/json"}),
                )
                self.assertEqual(http_resp.status_code, 201, http_resp.text[:400])
                self.assertEqual(http_resp.json()["total_bytes"], str(len(exact)))
                # 2. Lab fixture browser-session/CSRF transport at exact cap, padded to exact 3 MiB body.
                padded = body_json + b" " * (m.ServiceLimits().max_import_request_bytes - len(body_json))
                self.assertEqual(len(padded), m.ServiceLimits().max_import_request_bytes)
                session_resp = client.post(
                    fixture.base_url + "/artifacts",
                    headers={
                        **fixture.headers(),
                        "Origin": fixture.origin,
                        "X-Q4SM-CSRF": csrf,
                        "Content-Type": "application/json",
                    },
                    content=padded,
                )
                self.assertEqual(session_resp.status_code, 201, session_resp.text[:400])
                self.assertEqual(session_resp.json()["total_bytes"], str(len(exact)))
                # One byte above the encoded cap is rejected before parsing.
                too_big = client.post(
                    fixture.base_url + "/artifacts",
                    headers={
                        **fixture.headers(),
                        "Origin": fixture.origin,
                        "X-Q4SM-CSRF": csrf,
                        "Content-Type": "application/json",
                    },
                    content=padded + b" ",
                )
                self.assertEqual(too_big.status_code, 413, too_big.text[:300])
                self.assertEqual(too_big.json()["error"]["code"], "payload_too_large")
                # 3. CLI transport at exact decoded cap.
                manifest_path = td / "cap-manifest.json"
                manifest_path.write_bytes(body_json)
                cli = run_cli_offline(
                    fixture.runtime_dir,
                    "artifact-import",
                    "--manifest",
                    str(manifest_path),
                    timeout=30.0,
                )
                self.assertEqual(cli.returncode, 0, cli.stderr[:400])
                cli_record = json.loads(cli.stdout)
                self.assertEqual(cli_record["total_bytes"], str(len(exact)))
                self.assertEqual(cli_record["original_sha256"], sha256(exact))
                # 4. Actual SDK stdio MCP transport at exact decoded cap.
                async def mcp_import() -> dict[str, Any]:
                    async with stdio_client(mcp_params(fixture)) as (r, w):
                        async with ClientSession(r, w) as session:
                            await session.initialize()
                            res = await session.call_tool("diag_v1_artifact_import", body)
                            self.assertFalse(res.isError, res.structuredContent)
                            record = res.structuredContent
                            ranged = await session.call_tool(
                                "diag_v1_artifact_read",
                                {
                                    "artifact_id": record["artifact_id"],
                                    "part": "raw_fp32",
                                    "offset": str(len(exact) - 16),
                                    "length": 16,
                                },
                            )
                            self.assertFalse(ranged.isError, ranged.structuredContent)
                            return {"record": record, "range": ranged.structuredContent}

                mcp_res = anyio.run(mcp_import)
                self.assertEqual(mcp_res["record"]["total_bytes"], str(len(exact)))
                self.assertEqual(mcp_res["record"]["original_sha256"], sha256(exact))
                self.assertEqual(
                    base64.b64decode(mcp_res["range"]["range"]["data_base64"]),
                    b"\x00" * 16,
                )
            finally:
                client.close()
            self.assertEqual(fake_iq_processes(), [])

    def test_in_process_scope_permissions_and_foreign_isolation(self) -> None:
        tiny = tiny_q4lg_bytes()
        with temp_workdir("q158-scope-") as td:
            auth = AuthState("cap-" + "a" * 24, "127.0.0.1:9999", "http://127.0.0.1:9999")
            auth.add_capability("reader-" + "b" * 24, "reader", frozenset({"diag.read"}))
            auth.add_capability("capture-" + "c" * 24, "capturer", frozenset({"diag.capture"}))
            store = JournalStore(td)
            manager = RunManager(store)
            app = create_app(store, manager, auth, lab_dist=REPO_ROOT / "web/dist")
            body = manifest(
                "q4lg.v1",
                [part("q4lg", "q4lg.bin.v1", tiny)],
                request_id="scope-1",
                source_kind="synthetic",
                source_label="tiny.q4lg",
            )
            with TestClient(app, base_url="http://127.0.0.1:9999") as client:
                read_headers = {"X-Q4SM-Diag-Capability": "reader-" + "b" * 24}
                capture_headers = {"X-Q4SM-Diag-Capability": "capture-" + "c" * 24}
                forbidden = client.post("/diag/v1/artifacts", headers=read_headers, json=body)
                self.assertEqual(forbidden.status_code, 403)
                self.assertEqual(forbidden.json()["error"]["code"], "forbidden_scope")
                created = client.post("/diag/v1/artifacts", headers=capture_headers, json=body)
                self.assertEqual(created.status_code, 201, created.text)
                artifact_id = created.json()["artifact_id"]
                # Capture-only principal may import but read requires diag.read.
                self.assertEqual(
                    client.get("/diag/v1/artifacts", headers=capture_headers).status_code, 403
                )
                # Reader principal sees no artifacts from capturer.
                self.assertEqual(
                    client.get("/diag/v1/artifacts", headers=read_headers).json()["items"], []
                )
                self.assertEqual(
                    client.get(f"/diag/v1/artifacts/{artifact_id}", headers=read_headers).status_code,
                    404,
                )
            manager.shutdown()
            store.close()


if __name__ == "__main__":
    unittest.main()
