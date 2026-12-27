"""Q4SM-158 state/terminal flag regressions aligned to the v1 producer invariant."""
from __future__ import annotations

import copy
import json
import unittest
from typing import Any, get_args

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
TERMINAL_REVIEW = (
    RESEARCH_ROOT
    / "web-debug-ui/architecture/reviews/158-fox-terminal/evidence"
)
PROTOCOL_2 = TERMINAL_REVIEW / "protocol-2.json"
CONTRADICTION = TERMINAL_REVIEW / "contradiction.json"


def _load(name: str) -> dict[str, Any]:
    path = TERMINAL_REVIEW / name
    if not path.is_file():
        raise AssertionError(f"missing Fox terminal review fixture {path}")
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


class StateFlagUnitTests(unittest.TestCase):
    def _expect_invalid(self, obj: dict[str, Any], request_id: str) -> ServiceError:
        m.EventPage.model_validate(obj["events"])
        m.ReadyResult.model_validate(obj["result"])
        with self.assertRaises(ServiceError) as ctx:
            _prepare(_replay_body(obj, request_id=request_id))
        self.assertEqual(ctx.exception.status, 400, ctx.exception.message)
        self.assertEqual(ctx.exception.code, "invalid_artifact", ctx.exception.message)
        return ctx.exception

    def test_all_five_terminal_states_false_or_omitted_are_rejected(self) -> None:
        origin = _load("protocol-2.json")
        for state in get_args(m.TerminalState):
            for flag_mode in ("false", "omitted"):
                mutated = copy.deepcopy(origin)
                payload = mutated["events"]["items"][1]["payload"]
                self.assertEqual(payload["state"], "running")
                self.assertIs(payload["terminal"], False)
                payload["state"] = state
                if flag_mode == "false":
                    payload["terminal"] = False
                else:
                    payload.pop("terminal", None)
                with self.subTest(state=state, flag_mode=flag_mode):
                    self._expect_invalid(mutated, f"early-terminal-{state}-{flag_mode}")

                final_mutated = copy.deepcopy(origin)
                final_payload = final_mutated["events"]["items"][-1]["payload"]
                final_payload["state"] = state
                final_mutated["result"]["result"]["state"] = state
                if flag_mode == "false":
                    final_payload["terminal"] = False
                else:
                    final_payload.pop("terminal", None)
                with self.subTest(state=state, flag_mode=flag_mode, position="final"):
                    self._expect_invalid(
                        final_mutated, f"final-terminal-{state}-{flag_mode}"
                    )

    def test_nonterminal_states_false_or_omitted_valid_and_true_rejected(self) -> None:
        origin = _load("protocol-2.json")
        nonterminal_states = [s for s in get_args(m.RunState) if s not in get_args(m.TerminalState)]
        self.assertEqual(set(nonterminal_states), {"accepted", "running", "cancelling"})
        for state in nonterminal_states:
            for flag_mode in ("false", "omitted"):
                mutated = copy.deepcopy(origin)
                payload = mutated["events"]["items"][1]["payload"]
                payload["state"] = state
                if flag_mode == "false":
                    payload["terminal"] = False
                else:
                    payload.pop("terminal", None)
                with self.subTest(state=state, flag_mode=flag_mode):
                    prepared = _prepare(
                        _replay_body(mutated, request_id=f"nonterminal-{state}-{flag_mode}")
                    )
                    self.assertEqual(prepared.metadata.replay.state, "succeeded")
                    stored = prepared.metadata.replay.events[1].payload
                    self.assertEqual(stored.state, state)
                    self.assertIs(stored.terminal, False)

        for state in nonterminal_states:
            mutated = copy.deepcopy(origin)
            mutated["events"]["items"][1]["payload"]["state"] = state
            mutated["events"]["items"][1]["payload"]["terminal"] = True
            with self.subTest(state=state, flag="true"):
                self._expect_invalid(mutated, f"nonterminal-flag-true-{state}")

    def test_exact_fox_contradiction_fixture_rejected_before_storage(self) -> None:
        contradiction = _load("contradiction.json")
        origin = _load("protocol-2.json")
        self.assertEqual(contradiction["events"]["items"][1]["payload"]["state"], "cancelled")
        self.assertIs(contradiction["events"]["items"][1]["payload"]["terminal"], False)
        # Confirm the single-field contradiction differs from the unedited capture only in state.
        self.assertNotEqual(contradiction["events"]["items"][1]["payload"]["state"], origin["events"]["items"][1]["payload"]["state"])
        self._expect_invalid(contradiction, "fox-contradiction")
        # Unedited protocol-2 remains the positive control.
        prepared = _prepare(_replay_body(origin, request_id="fox-protocol-2-control"))
        assert prepared.metadata.replay is not None
        self.assertEqual(prepared.metadata.replay.state, "succeeded")
        self.assertEqual(prepared.metadata.replay.output_ids, [201, 202])

    def test_state_phase_and_result_flag_mismatches_rejected(self) -> None:
        origin = _load("protocol-2.json")
        phase_wrong = copy.deepcopy(origin)
        phase_wrong["events"]["items"][1]["phase"] = "terminal"
        self._expect_invalid(phase_wrong, "nonterminal-terminal-phase")

        terminal_phase_wrong = copy.deepcopy(origin)
        terminal_phase_wrong["events"]["items"][-1]["phase"] = "run"
        self._expect_invalid(terminal_phase_wrong, "terminal-run-phase")


class StateFlagTransportTests(unittest.TestCase):
    def test_fox_contradiction_rejected_http_sdk_mcp_cli_without_storage_or_quota(self) -> None:
        contradiction = _load("contradiction.json")
        with temp_workdir("q158-state-flag-") as td, start_chat_fixture(td / "svc") as fixture:
            client = httpx.Client(base_url=fixture.origin, trust_env=False, timeout=20)
            csrf = open_diag_session(client, fixture)
            try:
                body = _replay_body(contradiction, request_id="state-flag-http")
                http_resp = post_import(client, fixture, body, csrf=csrf)
                self.assertEqual(http_resp.status_code, 400, http_resp.text[:300])
                self.assertEqual(http_resp.json()["error"]["code"], "invalid_artifact")

                async def mcp_reject() -> None:
                    async with stdio_client(mcp_params(fixture)) as (read_stream, write_stream):
                        async with ClientSession(read_stream, write_stream) as session:
                            await session.initialize()
                            response = await session.call_tool(
                                "diag_v1_artifact_import",
                                {**body, "request_id": "state-flag-mcp"},
                            )
                            self.assertTrue(response.isError)
                            self.assertEqual(
                                response.structuredContent["error"]["code"], "invalid_artifact"
                            )

                anyio.run(mcp_reject)
                manifest_path = td / "contradiction.json"
                manifest_path.write_text(
                    json.dumps({**body, "request_id": "state-flag-cli"}, separators=(",", ":")),
                    encoding="utf-8",
                )
                cli = run_cli_offline(
                    fixture.runtime_dir, "artifact-import", "--manifest", str(manifest_path)
                )
                self.assertNotEqual(cli.returncode, 0)
                listed = client.get(
                    fixture.base_url + "/artifacts",
                    headers=fixture.headers(),
                    params={"limit": "100"},
                ).json()
                self.assertEqual(listed["total"], 0)

                # All eight slots remain available after the typed contradiction rejects.
                for index in range(8):
                    created = post_import(
                        client,
                        fixture,
                        manifest(
                            "q4lg.v1",
                            [part("q4lg", "q4lg.bin.v1", tiny_q4lg_bytes())],
                            request_id=f"state-flag-slot-{index}",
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
                        request_id="state-flag-slot-over",
                        source_kind="synthetic",
                    ),
                    csrf=csrf,
                )
                self.assertEqual(over.status_code, 409)
                self.assertEqual(over.json()["error"]["code"], "artifact_capacity")
            finally:
                client.close()

    def test_all_terminal_names_false_omitted_http_and_positive_control_transports(self) -> None:
        origin = _load("protocol-2.json")
        bad_bodies: list[tuple[str, dict[str, Any]]] = []
        for state in get_args(m.TerminalState):
            for flag_mode in ("false", "omitted"):
                mutated = copy.deepcopy(origin)
                payload = mutated["events"]["items"][1]["payload"]
                payload["state"] = state
                if flag_mode == "false":
                    payload["terminal"] = False
                else:
                    payload.pop("terminal", None)
                bad_bodies.append(
                    (
                        f"{state}-{flag_mode}",
                        _replay_body(mutated, request_id=f"http-{state}-{flag_mode}"),
                    )
                )
        good = _replay_body(origin, request_id="state-flag-positive-http")
        with temp_workdir("q158-state-http-") as td, start_chat_fixture(td / "svc") as fixture:
            client = httpx.Client(base_url=fixture.origin, trust_env=False, timeout=20)
            csrf = open_diag_session(client, fixture)
            try:
                for label, body in bad_bodies:
                    response = post_import(client, fixture, body, csrf=csrf)
                    self.assertEqual(response.status_code, 400, (label, response.text[:300]))
                    self.assertEqual(response.json()["error"]["code"], "invalid_artifact", label)
                listed = client.get(
                    fixture.base_url + "/artifacts", headers=fixture.headers()
                ).json()
                self.assertEqual(listed["total"], 0)

                http_good = post_import(client, fixture, good, csrf=csrf)
                self.assertEqual(http_good.status_code, 201, http_good.text[:300])
                http_record = http_good.json()
                self.assertEqual(http_record["metadata"]["replay"]["state"], "succeeded")
                self.assertEqual(http_record["metadata"]["replay"]["output_ids"], [201, 202])

                async def mcp_good() -> Any:
                    async with stdio_client(mcp_params(fixture)) as (read_stream, write_stream):
                        async with ClientSession(read_stream, write_stream) as session:
                            await session.initialize()
                            response = await session.call_tool(
                                "diag_v1_artifact_import",
                                {**good, "request_id": "state-flag-positive-mcp"},
                            )
                            self.assertFalse(response.isError, response.structuredContent)
                            return response.structuredContent

                mcp_record = anyio.run(mcp_good)
                self.assertEqual(mcp_record["metadata"]["replay"]["state"], "succeeded")
                cli_path = td / "good.json"
                cli_path.write_text(
                    json.dumps({**good, "request_id": "state-flag-positive-cli"}, separators=(",", ":")),
                    encoding="utf-8",
                )
                cli = run_cli_offline(
                    fixture.runtime_dir, "artifact-import", "--manifest", str(cli_path)
                )
                self.assertEqual(cli.returncode, 0, cli.stderr[:300])
                self.assertEqual(json.loads(cli.stdout)["metadata"]["replay"]["state"], "succeeded")
            finally:
                client.close()


if __name__ == "__main__":
    unittest.main()
