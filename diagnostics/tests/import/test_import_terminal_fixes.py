"""Q4SM-158 terminal contract regressions: early DONE prefix and post-terminal rejection."""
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
        post_import,
        tiny_q4lg_bytes,
    )
except ImportError:  # unittest discover -s diagnostics/tests/import
    from support import (
        RESEARCH_ROOT,
        manifest,
        part,
        post_import,
        tiny_q4lg_bytes,
    )
from diagnostics.tests.q166.support import open_diag_session, start_chat_fixture
from diagnostics.tests.q166.test_chat_binding import mcp_params
from diagnostics.tests.slice.support import run_cli_offline, temp_workdir

LIMITS = m.ServiceLimits()
TERMINAL_EVIDENCE = (
    RESEARCH_ROOT
    / "web-debug-ui/architecture/reviews/158-fox-final/evidence"
)


def _load_capture(name: str) -> dict[str, Any]:
    path = TERMINAL_EVIDENCE / name
    if not path.is_file():
        raise AssertionError(f"missing Fox terminal capture {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _replay_body(obj: dict[str, Any], *, request_id: str) -> dict[str, Any]:
    return manifest(
        "replay.v1",
        [part("replay", "q4sm.replay.json.v1", json.dumps(obj, separators=(",", ":")).encode())],
        request_id=request_id,
        source_kind="replay",
    )


def _prepare(body: dict[str, Any]) -> Any:
    return prepare_artifact_import(m.ArtifactImportRequest.model_validate(body), LIMITS)


class TerminalContractUnitTests(unittest.TestCase):
    def test_unchanged_protocol_prefix_captures_import_and_keep_planned_coverage(self) -> None:
        expected = {
            "protocol-0.json": ([], []),
            "protocol-1.json": ([201], [3]),
            "protocol-2.json": ([201, 202], [3, 4]),
        }
        terminal_seq = {"protocol-0.json": "3", "protocol-1.json": "4", "protocol-2.json": "5"}
        for name, (outputs, observed) in expected.items():
            obj = _load_capture(name)
            self.assertEqual(obj["result"]["result"]["state"], "succeeded")
            self.assertEqual(obj["result"]["result"]["coverage"]["expected_output_count"], 2)
            prepared = _prepare(_replay_body(obj, request_id=f"terminal-{name}"))
            replay = prepared.metadata.replay
            assert replay is not None
            self.assertEqual(replay.state, "succeeded")
            self.assertEqual(replay.output_ids, outputs)
            self.assertEqual(replay.token_ids, outputs)
            self.assertEqual(prepared.coverage.positions, observed)
            self.assertEqual(
                replay.result.result.coverage.positions,
                [0, 1, 2, 3, 4],
            )
            self.assertEqual(replay.result.result.coverage.expected_output_count, 2)
            self.assertEqual(replay.result.result.terminal_event_seq, terminal_seq[name])
            self.assertEqual(replay.result.result.final_cursor, terminal_seq[name])
            self.assertEqual(obj["events"]["high_seq"], terminal_seq[name])
            self.assertEqual(replay.result.result.event_count, int(terminal_seq[name]))

    def test_after_terminal_fixture_rejected_before_storage(self) -> None:
        obj = _load_capture("after-terminal.json")
        # The corrupted fixture is schema-valid and describes an impossible terminal position.
        m.EventPage.model_validate(obj["events"])
        m.ReadyResult.model_validate(obj["result"])
        self.assertEqual(obj["result"]["result"]["terminal_event_seq"], "4")
        self.assertEqual(obj["result"]["result"]["final_cursor"], "5")
        self.assertEqual(obj["events"]["high_seq"], "5")
        with self.assertRaises(ServiceError) as ctx:
            _prepare(_replay_body(obj, request_id="after-terminal"))
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.code, "invalid_artifact")

        terminal_before_tokens = copy.deepcopy(_load_capture("protocol-2.json"))
        events = terminal_before_tokens["events"]["items"]
        terminal = events.pop(4)
        events.insert(2, terminal)
        for index, event in enumerate(events, start=1):
            event["seq"] = event["producer_seq"] = str(index)
        terminal_before_tokens["result"]["result"]["terminal_event_seq"] = "3"
        terminal_before_tokens["result"]["result"]["tokens"][0]["event_seq"] = "4"
        terminal_before_tokens["result"]["result"]["tokens"][1]["event_seq"] = "5"
        with self.assertRaises(ServiceError) as ctx:
            _prepare(_replay_body(terminal_before_tokens, request_id="terminal-first"))
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.code, "invalid_artifact")


class TerminalContractTransportTests(unittest.TestCase):
    def test_protocol_captures_import_over_http_sdk_mcp_and_cli(self) -> None:
        for name in ("protocol-0.json", "protocol-1.json", "protocol-2.json"):
            obj = _load_capture(name)
            outputs = obj["result"]["result"]["output_ids"]
            observed = [int(token["position"]) for token in obj["result"]["result"]["tokens"]]
            terminal_seq = obj["result"]["result"]["terminal_event_seq"]
            with temp_workdir(f"q158-terminal-{name}-") as td, start_chat_fixture(td / "svc") as fixture:
                client = httpx.Client(base_url=fixture.origin, trust_env=False, timeout=15)
                csrf = open_diag_session(client, fixture)
                try:
                    body = _replay_body(obj, request_id=f"http-{name}")
                    http_resp = post_import(client, fixture, body, csrf=csrf)
                    self.assertEqual(http_resp.status_code, 201, http_resp.text[:300])
                    http_record = http_resp.json()
                    self.assertEqual(http_record["metadata"]["replay"]["state"], "succeeded")
                    self.assertEqual(http_record["metadata"]["replay"]["output_ids"], outputs)
                    self.assertEqual(http_record["coverage"]["positions"], observed)
                    self.assertEqual(
                        http_record["metadata"]["replay"]["result"]["result"]["coverage"]["positions"],
                        [0, 1, 2, 3, 4],
                    )
                    self.assertEqual(
                        http_record["metadata"]["replay"]["result"]["result"]["terminal_event_seq"],
                        terminal_seq,
                    )

                    async def mcp_import() -> Any:
                        async with stdio_client(mcp_params(fixture)) as (read_stream, write_stream):
                            async with ClientSession(read_stream, write_stream) as session:
                                await session.initialize()
                                response = await session.call_tool(
                                    "diag_v1_artifact_import",
                                    {**body, "request_id": f"mcp-{name}"},
                                )
                                self.assertFalse(response.isError, response.structuredContent)
                                return response.structuredContent

                    mcp_record = anyio.run(mcp_import)
                    self.assertEqual(mcp_record["metadata"]["replay"]["state"], "succeeded")
                    self.assertEqual(mcp_record["metadata"]["replay"]["output_ids"], outputs)
                    self.assertEqual(mcp_record["coverage"]["positions"], observed)

                    cli_body = {**body, "request_id": f"cli-{name}"}
                    manifest_path = td / f"{name}.manifest.json"
                    manifest_path.write_text(
                        json.dumps(cli_body, separators=(",", ":")), encoding="utf-8"
                    )
                    cli = run_cli_offline(
                        fixture.runtime_dir, "artifact-import", "--manifest", str(manifest_path)
                    )
                    self.assertEqual(cli.returncode, 0, cli.stderr[:300])
                    cli_record = json.loads(cli.stdout)
                    self.assertEqual(cli_record["metadata"]["replay"]["state"], "succeeded")
                    self.assertEqual(cli_record["metadata"]["replay"]["output_ids"], outputs)
                    self.assertEqual(cli_record["coverage"]["positions"], observed)
                    listed = client.get(
                        fixture.base_url + "/artifacts",
                        headers=fixture.headers(),
                        params={"limit": "100"},
                    ).json()
                    self.assertEqual(listed["total"], 3)
                    self.assertFalse(fixture.ledger_path.exists())
                finally:
                    client.close()

    def test_after_terminal_rejected_http_sdk_mcp_cli_without_storage_or_quota(self) -> None:
        obj = _load_capture("after-terminal.json")
        with temp_workdir("q158-terminal-neg-") as td, start_chat_fixture(td / "svc") as fixture:
            client = httpx.Client(base_url=fixture.origin, trust_env=False, timeout=15)
            csrf = open_diag_session(client, fixture)
            try:
                body = _replay_body(obj, request_id="http-after-terminal")
                http_resp = post_import(client, fixture, body, csrf=csrf)
                self.assertEqual(http_resp.status_code, 400, http_resp.text[:300])
                self.assertEqual(http_resp.json()["error"]["code"], "invalid_artifact")
                listed = client.get(
                    fixture.base_url + "/artifacts", headers=fixture.headers()
                ).json()
                self.assertEqual(listed["total"], 0)

                async def mcp_reject() -> None:
                    async with stdio_client(mcp_params(fixture)) as (read_stream, write_stream):
                        async with ClientSession(read_stream, write_stream) as session:
                            await session.initialize()
                            response = await session.call_tool(
                                "diag_v1_artifact_import",
                                {**body, "request_id": "mcp-after-terminal"},
                            )
                            self.assertTrue(response.isError)
                            self.assertEqual(
                                response.structuredContent["error"]["code"], "invalid_artifact"
                            )

                anyio.run(mcp_reject)
                manifest_path = td / "after-terminal.manifest.json"
                manifest_path.write_text(
                    json.dumps({**body, "request_id": "cli-after-terminal"}, separators=(",", ":")),
                    encoding="utf-8",
                )
                cli = run_cli_offline(
                    fixture.runtime_dir, "artifact-import", "--manifest", str(manifest_path)
                )
                self.assertNotEqual(cli.returncode, 0)
                listed = client.get(
                    fixture.base_url + "/artifacts", headers=fixture.headers()
                ).json()
                self.assertEqual(listed["total"], 0)

                # Corrupt rejects must not consume any of the eight principal slots.
                for index in range(8):
                    created = post_import(
                        client,
                        fixture,
                        manifest(
                            "q4lg.v1",
                            [part("q4lg", "q4lg.bin.v1", tiny_q4lg_bytes())],
                            request_id=f"terminal-slot-{index}",
                            source_kind="synthetic",
                        ),
                        csrf=csrf,
                    )
                    self.assertEqual(created.status_code, 201, created.text[:300])
                    self.assertEqual(created.json()["artifact_id"], f"art_{index + 1:016x}")
                over = post_import(
                    client,
                    fixture,
                    manifest(
                        "q4lg.v1",
                        [part("q4lg", "q4lg.bin.v1", tiny_q4lg_bytes())],
                        request_id="terminal-slot-over",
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
