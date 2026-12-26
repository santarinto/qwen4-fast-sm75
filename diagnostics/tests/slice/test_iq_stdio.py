"""Q4SM-157 tests: pinned IQ stdio grammar, real-pipe fake child and lifecycle."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import anyio
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from diagnostics import models as m
from diagnostics.adapters.iq_stdio import events as iq_events
from diagnostics.adapters.iq_stdio.profile import (
    FAKE_WORKER_ARGV,
    IQ_PROTOCOL_SOURCE,
    IqStdioProfile,
    _profile_digest,
    offline_fake_iq_profile,
    validate_iq_profile,
)
from diagnostics.adapters.iq_stdio.protocol import (
    CapsMessage,
    DoneMessage,
    ErrMessage,
    IqProtocolError,
    LineAssembler,
    ReadyMessage,
    TokensMessage,
    format_gen,
    parse_protocol_line,
)
from diagnostics.adapters.iq_stdio.transport import IqStdioTransport
from diagnostics.errors import ServiceError
from diagnostics.jsonutil import canonical_json_bytes, canonical_json_dumps
from diagnostics.registry import mcp_tools
from diagnostics.simulator import RunManager
from diagnostics.store import JournalStore
from diagnostics.tests.slice.support import (
    canonical_digest,
    fake_iq_processes,
    http_client,
    iq_run_start_body,
    mcp_params,
    post_iq_start,
    post_start,
    run_cli,
    start_service,
    temp_workdir,
    wait_for_terminal,
    wait_until,
)


def make_iq_request(request_id: str, input_ids: list[int], max_new_tokens: int, **limits: object) -> m.RunStartRequest:
    body: dict[str, object] = iq_run_start_body(request_id, input_ids, max_new_tokens, **limits)
    return m.RunStartRequest.model_validate(body)


def start_iq_manager(td: Path, mode: str) -> tuple[JournalStore, RunManager]:
    store = JournalStore(td)
    manager = RunManager(store, iq_profile=offline_fake_iq_profile(mode=mode))
    return store, manager


def wait_terminal_in_store(store: JournalStore, run_id: str, timeout: float = 5.0) -> m.RunSnapshot:
    return wait_until(
        lambda: (snap if (snap := store.get_snapshot(run_id)).terminal else None),
        timeout=timeout,
        label=f"terminal {run_id}",
    )


def wait_token_visible(store: JournalStore, run_id: str, token_id: int = 201, timeout: float = 4.0) -> None:
    def predicate() -> bool:
        page = store.get_events(m.EventsReadRequest(run_id=run_id, after="0", limit=64, wait_ms=0))
        return any(
            event.kind == "token" and event.payload.token_id == token_id
            for event in page.items
        )

    wait_until(predicate, timeout=timeout, label=f"token {token_id} visible")


def pid_is_gone(pid: int) -> bool:
    return not Path(f"/proc/{pid}").exists()


class IqProtocolAndProfileTests(unittest.TestCase):
    def test_gen_nospec_grammar_and_parser_boundaries(self) -> None:
        self.assertEqual(format_gen([101], 1), "GEN nospec 1 - 101")
        self.assertEqual(format_gen([101, 102, 103], 2), "GEN nospec 2 - 101,102,103")
        with self.assertRaises(ValueError):
            format_gen([], 1)
        with self.assertRaises(ValueError):
            format_gen(list(range(17)), 1)
        with self.assertRaises(ValueError):
            format_gen([-1], 1)
        with self.assertRaises(ValueError):
            format_gen([1_000_000_001], 1)
        with self.assertRaises(ValueError):
            format_gen([101], 0)
        with self.assertRaises(ValueError):
            format_gen([101], 9)

        self.assertEqual(parse_protocol_line("CAPS cancel_sigusr1 delta_prompt"), CapsMessage(("cancel_sigusr1", "delta_prompt")))
        self.assertEqual(parse_protocol_line("READY"), ReadyMessage())
        self.assertEqual(parse_protocol_line("T 201,202"), TokensMessage((201, 202)))
        self.assertEqual(parse_protocol_line("T 0"), TokensMessage((0,)))
        done = parse_protocol_line("DONE 2 1.5 2.5 1.000")
        self.assertEqual(
            done,
            DoneMessage(completion_tokens=2, prefill_tps=1.5, decode_tps=2.5, avg_accept=1.0),
        )
        self.assertEqual(parse_protocol_line("ERR bad_prompt injected"), ErrMessage("bad_prompt injected"))

        malformed = [
            "T 201,",
            "T 201,,202",
            "T -1",
            "T abc",
            "T 201 202",
            "DONE 2 nan 1.0 1.000",
            "DONE 2 inf 1.0 1.000",
            "DONE 2 1.0 -2.0 1.000",
            "DONE -1 1.0 2.0 1.000",
            "DONE 2 1e3 2.0 1.000",
            "ERR ",
            "ERR bad\x00line",
            "BOGUS line",
            "CAPS bad!cap",
            "CAPS " + "x" * 40,
        ]
        for line in malformed:
            with self.subTest(line=line):
                with self.assertRaises(IqProtocolError) as ctx:
                    parse_protocol_line(line)
                self.assertEqual(ctx.exception.code, "engine_malformed_line")

        assembler = LineAssembler()
        lines = []
        for chunk in (b"CA", b"PS cancel_sigusr1 delta_prompt\nREA", b"DY\r\nT 20", b"1,202\nDO", b"NE 2 1.0 2.0 1.000\n"):
            lines.extend(assembler.feed(chunk))
        self.assertEqual(
            lines,
            [
                "CAPS cancel_sigusr1 delta_prompt",
                "READY",
                "T 201,202",
                "DONE 2 1.0 2.0 1.000",
            ],
        )
        self.assertEqual(assembler.finish(), [])
        incomplete = LineAssembler()
        self.assertEqual(incomplete.feed(b"T 201"), [])
        with self.assertRaises(IqProtocolError):
            incomplete.finish()
        overflow = LineAssembler(max_line_bytes=8)
        with self.assertRaises(IqProtocolError):
            overflow.feed(b"T 123456789")

    def test_no_process_launch_outside_owned_adapter_and_no_arbitrary_command_surface(self) -> None:
        root = Path(__file__).resolve().parents[2]
        allowed_transport = root / "adapters" / "iq_stdio" / "transport.py"
        for path in root.rglob("*.py"):
            if "tests" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            if path == allowed_transport:
                self.assertIn("subprocess.Popen", text)
                self.assertNotIn("shell=True", text)
                self.assertNotIn("os.kill(", text)
                self.assertNotIn("serve.py", text)
                continue
            for forbidden in ("import subprocess", "from subprocess", "subprocess.", "Popen(", "os.system(", "os.exec", "shell=True"):
                self.assertNotIn(forbidden, text, f"{path.relative_to(root)} contains {forbidden}")
        # Typed run_start/model schema has no arbitrary executable/shell/args/path controls.
        schema = m.RunStartRequest.model_json_schema()

        def property_names(obj: object, found: set[str]) -> None:
            if isinstance(obj, dict):
                props = obj.get("properties")
                if isinstance(props, dict):
                    found.update(props.keys())
                for value in obj.values():
                    property_names(value, found)
            elif isinstance(obj, list):
                for item in obj:
                    property_names(item, found)

        names: set[str] = set()
        property_names(schema, names)
        for forbidden in ("executable", "command", "args", "argv", "shell", "path", "cwd", "profile_path", "pid"):
            self.assertNotIn(forbidden, names)

    def test_profile_digest_and_real_launch_denied_before_spawn(self) -> None:
        profile = offline_fake_iq_profile(mode="normal")
        self.assertEqual(validate_iq_profile(profile), profile)
        self.assertEqual(profile.protocol_source, IQ_PROTOCOL_SOURCE)
        self.assertEqual(profile.fixed_argv, FAKE_WORKER_ARGV)
        self.assertRegex(profile.profile_sha256, r"^[0-9a-f]{64}$")
        self.assertRegex(profile.fixed_worker_sha256 or "", r"^[0-9a-f]{64}$")

        tampered = dataclasses.replace(profile, profile_sha256="0" * 64)
        with self.assertRaises(ServiceError) as ctx:
            validate_iq_profile(tampered)
        self.assertEqual((ctx.exception.status, ctx.exception.code), (403, "engine_start_denied"))
        self.assertEqual(ctx.exception.details["reason"], "profile_integrity_failed")

        real_base = IqStdioProfile(
            profile_id="real_iq_stdio_unreviewed",
            adapter_version="1.0.0",
            transport_kind="real_iq_stdio",
            protocol_source=IQ_PROTOCOL_SOURCE,
            fixed_module="/bin/sh",
            fixed_argv=("-c", "echo forbidden"),
            test_mode=None,
            fixed_worker_sha256=None,
            profile_sha256="",
        )
        real = dataclasses.replace(real_base, profile_sha256=_profile_digest(real_base))
        with temp_workdir("iq-real-denied-") as td:
            with mock.patch("diagnostics.adapters.iq_stdio.transport.subprocess.Popen") as popen:
                with self.assertRaises(ServiceError) as real_ctx:
                    IqStdioTransport(real, td).start()
                self.assertEqual((real_ctx.exception.status, real_ctx.exception.code), (403, "engine_start_denied"))
                self.assertEqual(real_ctx.exception.details["reason"], "real_worker_requires_external_approval")
                popen.assert_not_called()
                with self.assertRaises(ServiceError) as tampered_ctx:
                    IqStdioTransport(tampered, td).start()
                self.assertEqual(tampered_ctx.exception.code, "engine_start_denied")
                popen.assert_not_called()

        # Default RunManager has no fake profile and denies before any spawn call.
        with temp_workdir("iq-default-denied-") as td:
            store = JournalStore(td)
            manager = RunManager(store)
            try:
                with mock.patch("diagnostics.adapters.iq_stdio.transport.subprocess.Popen") as popen:
                    with self.assertRaises(ServiceError) as default_ctx:
                        manager.start_run(make_iq_request("default-denied", [101], 1))
                    self.assertEqual(default_ctx.exception.status, 403)
                    self.assertEqual(default_ctx.exception.code, "engine_start_denied")
                    self.assertEqual(default_ctx.exception.details["engine"], "iq_stdio")
                    popen.assert_not_called()
                    self.assertEqual(store.list_runs(m.RunsListRequest()).total, 0)
            finally:
                manager.shutdown()
                store.close()


class IqTransportRealPipeTests(unittest.TestCase):
    def _handshake(self, transport: IqStdioTransport) -> tuple[str, ...]:
        caps: tuple[str, ...] = ()
        deadline = time.monotonic() + 3.0
        while True:
            message = transport.next_message(
                deadline,
                threading.Event(),
                threading.Event(),
            )
            if isinstance(message, CapsMessage):
                caps = message.caps
                transport.capabilities = caps
            elif isinstance(message, ReadyMessage):
                return caps
            else:
                self.fail(f"unexpected handshake message {message!r}")

    def test_real_owned_pipe_normal_and_split_writes_and_pid_cleanup(self) -> None:
        for mode, expected_ids in (("normal", [201, 202]), ("split", [201, 202])):
            with self.subTest(mode=mode):
                with temp_workdir(f"iq-pipe-{mode}-") as td:
                    transport = IqStdioTransport(offline_fake_iq_profile(mode=mode), td)
                    transport.start()
                    self.assertIsNotNone(transport.pid)
                    self.assertNotEqual(transport.pid, os.getpid())
                    self.assertIsNotNone(transport.proc)
                    caps = self._handshake(transport)
                    self.assertIn("cancel_sigusr1", caps)
                    command = format_gen([101, 102, 103], 2)
                    transport.send_line(command)
                    tokens: list[int] = []
                    done: DoneMessage | None = None
                    deadline = time.monotonic() + 3.0
                    while done is None:
                        message = transport.next_message(
                            deadline,
                            threading.Event(),
                            threading.Event(),
                        )
                        if isinstance(message, TokensMessage):
                            tokens.extend(message.token_ids)
                        elif isinstance(message, DoneMessage):
                            done = message
                        else:
                            self.fail(f"unexpected generation message {message!r}")
                    self.assertEqual(tokens, expected_ids)
                    self.assertIsNotNone(done)
                    assert done is not None
                    self.assertEqual(done.completion_tokens, 2)
                    cleanup = transport.stop_and_reap(1.0)
                    self.assertTrue(cleanup["reaped"])
                    self.assertEqual(cleanup["exit_code"], 0)
                    transcript = transport.transcript()
                    self.assertEqual(transcript["sent_lines"][0], command)
                    self.assertEqual(transcript["sent_lines"][-1], "QUIT")
                    self.assertIn("CAPS cancel_sigusr1 delta_prompt", transcript["received_lines"])
                    self.assertIn("READY", transcript["received_lines"])
                    self.assertIn("DONE 2 1.0 2.0 1.000", transcript["received_lines"])
                    self.assertTrue(any("T 201" in line for line in transcript["received_lines"]))
                    pid = cleanup["pid"]
                    assert pid is not None
                    wait_until(lambda: pid_is_gone(pid), timeout=2.0, label="fake child reaped")


class IqServiceRunTests(unittest.TestCase):
    def test_input_1_or_3_and_generated_1_or_2_matrix_with_measured_observation_no_fake_timing(self) -> None:
        with temp_workdir("iq-matrix-") as td:
            with start_service(td, iq_fake_worker=True, iq_fake_mode="normal") as service:
                client = http_client()
                try:
                    for input_count in (1, 3):
                        input_ids = [101, 102, 103][:input_count]
                        for max_new in (1, 2):
                            with self.subTest(input_count=input_count, max_new=max_new):
                                started = post_iq_start(
                                    client,
                                    service,
                                    f"iq-{input_count}-{max_new}",
                                    input_ids,
                                    max_new,
                                )
                                self.assertEqual(started.status_code, 202, started.text)
                                rid = started.json()["run_id"]
                                snap = wait_for_terminal(client, service, rid, timeout=6.0)
                                self.assertEqual(snap["state"], "succeeded")
                                self.assertEqual(snap["terminal_reason"], "child_done")
                                descriptor = snap["descriptor"]
                                self.assertEqual(descriptor["adapter"], "iq_stdio")
                                self.assertEqual(descriptor["adapter_version"], "1.0.0")
                                self.assertEqual(descriptor["fixture_id"], "raw_ids_v1")
                                self.assertEqual(descriptor["mode"], "fake_cpu")
                                self.assertEqual(descriptor["evidence_source"], "simulated")
                                self.assertEqual(descriptor["input_ids"], input_ids)
                                self.assertRegex(descriptor["fixture_sha256"], r"^[0-9a-f]{64}$")
                                self.assertRegex(descriptor["binary_sha256"], r"^[0-9a-f]{64}$")
                                self.assertEqual(descriptor["device_map"][0]["device_ref"], "fake-iq-cpu-0")
                                self.assertIn("fake CPU", descriptor["device_map"][0]["role"])
                                self.assertEqual(descriptor["clocks"][0]["clock_id"], "diag.monotonic.v1")
                                self.assertEqual(descriptor["clocks"][0]["method"], "measured")
                                self.assertEqual(descriptor["clocks"][0]["origin"], "service-monotonic")
                                coverage = snap["coverage"]
                                self.assertEqual(coverage["layers"], [])
                                self.assertEqual(coverage["cpu_spans"], 0)
                                self.assertEqual(coverage["copies"], 0)
                                self.assertEqual(coverage["expected_output_count"], max_new)
                                self.assertEqual(coverage["positions"], list(range(input_count + max_new)))
                                self.assertFalse(coverage["kernel_timing"]["available"])
                                missing_fields = {item["field"] for item in descriptor["missing"]}
                                self.assertTrue({"layer_timing", "device_timing", "kernel_timing", "model_id"}.issubset(missing_fields))

                                page = client.get(
                                    service.base_url + f"/runs/{rid}/events",
                                    headers=service.headers(),
                                    params={"after": "0", "limit": "64", "wait_ms": "0"},
                                ).json()
                                self.assertTrue(page["complete"])
                                self.assertEqual(
                                    [event["kind"] for event in page["items"]],
                                    ["state", "state"] + ["token"] * max_new + ["state"],
                                )
                                self.assertTrue(all(event["producer"] == "iq_stdio" for event in page["items"]))
                                token_events = [event for event in page["items"] if event["kind"] == "token"]
                                self.assertEqual(
                                    [event["payload"]["token_id"] for event in token_events],
                                    [201 + i for i in range(max_new)],
                                )
                                self.assertEqual(
                                    [event["payload"]["output_index"] for event in token_events],
                                    list(range(max_new)),
                                )
                                self.assertEqual(
                                    [event["payload"]["position"] for event in token_events],
                                    [input_count + i for i in range(max_new)],
                                )
                                self.assertEqual(
                                    [event["position"] for event in token_events],
                                    [input_count + i for i in range(max_new)],
                                )
                                self.assertEqual(
                                    [event["phase"] for event in token_events],
                                    ["prefill"] + ["decode"] * (max_new - 1),
                                )
                                for event in page["items"]:
                                    self.assertIsInstance(event["observed_ns"], str)
                                    self.assertGreater(int(event["observed_ns"]), 0)
                                # No fabricated layer/copy/cpu/kernel/device timing records.
                                self.assertFalse(
                                    any(event["kind"] in {"layer_begin", "layer_end", "copy", "cpu", "kernel", "wait"} for event in page["items"])
                                )
                                result = client.get(service.base_url + f"/runs/{rid}/result", headers=service.headers()).json()
                                self.assertEqual(result["status"], "ready")
                                self.assertEqual(result["result"]["state"], "succeeded")
                                self.assertTrue(result["result"]["synthetic"])
                                self.assertEqual(result["result"]["evidence_source"], "simulated")
                                self.assertEqual(result["result"]["input_ids"], input_ids)
                                self.assertEqual(result["result"]["output_ids"], [201 + i for i in range(max_new)])
                                self.assertEqual(
                                    [(token["output_index"], token["position"], token["token_id"]) for token in result["result"]["tokens"]],
                                    [(i, input_count + i, 201 + i) for i in range(max_new)],
                                )
                    engine_runs = client.get(
                        service.base_url + "/runs",
                        headers=service.headers(),
                        params={"source": "engine", "limit": "100"},
                    ).json()
                    self.assertEqual(engine_runs["total"], 4)
                    self.assertTrue(all(item["source"] == "engine" and item["preset"] == "raw_ids_v1" for item in engine_runs["items"]))
                    sim_runs = client.get(
                        service.base_url + "/runs",
                        headers=service.headers(),
                        params={"source": "simulated"},
                    ).json()
                    self.assertEqual(sim_runs["total"], 0)
                finally:
                    client.close()
            wait_until(lambda: not fake_iq_processes(), timeout=2.0, label="fake children gone")

    def test_grouped_burst_shares_one_observation_timestamp_and_split_writes_succeed(self) -> None:
        with temp_workdir("iq-grouped-") as td:
            with start_service(td, iq_fake_worker=True, iq_fake_mode="grouped") as service:
                client = http_client()
                try:
                    started = post_iq_start(client, service, "iq-grouped", [101, 102, 103], 2)
                    self.assertEqual(started.status_code, 202)
                    rid = started.json()["run_id"]
                    snap = wait_for_terminal(client, service, rid)
                    self.assertEqual(snap["state"], "succeeded")
                    page = client.get(
                        service.base_url + f"/runs/{rid}/events",
                        headers=service.headers(),
                    ).json()
                    tokens = [event for event in page["items"] if event["kind"] == "token"]
                    self.assertEqual([event["payload"]["token_id"] for event in tokens], [201, 202])
                    self.assertEqual(tokens[0]["observed_ns"], tokens[1]["observed_ns"])
                    self.assertEqual(tokens[0]["producer_seq"], tokens[1]["producer_seq"])
                    self.assertEqual(tokens[0]["step"], tokens[1]["step"])
                    self.assertEqual([event["payload"]["position"] for event in tokens], [3, 4])
                    result = client.get(service.base_url + f"/runs/{rid}/result", headers=service.headers()).json()
                    self.assertEqual(result["result"]["output_ids"], [201, 202])
                finally:
                    client.close()

        with temp_workdir("iq-split-") as td:
            with start_service(td, iq_fake_worker=True, iq_fake_mode="split") as service:
                client = http_client()
                try:
                    started = post_iq_start(client, service, "iq-split", [101, 102, 103], 2)
                    self.assertEqual(started.status_code, 202)
                    rid = started.json()["run_id"]
                    snap = wait_for_terminal(client, service, rid)
                    self.assertEqual(snap["state"], "succeeded")
                    result = client.get(service.base_url + f"/runs/{rid}/result", headers=service.headers()).json()
                    self.assertEqual(result["result"]["output_ids"], [201, 202])
                finally:
                    client.close()

    def test_child_failure_modes_emit_error_failed_terminal_and_release_slot(self) -> None:
        cases = {
            "err": ("engine_err", []),
            "crash": ("engine_crash", [201]),
            "malformed": ("engine_malformed_line", []),
            "count_mismatch": ("engine_count_mismatch", [201]),
            "stderr_pressure": ("engine_stderr_pressure", []),
        }
        for mode, (expected_reason, expected_partial) in cases.items():
            with self.subTest(mode=mode):
                with temp_workdir(f"iq-fail-{mode}-") as td:
                    with start_service(td, iq_fake_worker=True, iq_fake_mode=mode) as service:
                        client = http_client()
                        try:
                            started = post_iq_start(client, service, f"fail-{mode}", [101, 102, 103], 2)
                            self.assertEqual(started.status_code, 202, started.text)
                            rid = started.json()["run_id"]
                            snap = wait_for_terminal(client, service, rid, timeout=6.0)
                            self.assertEqual(snap["state"], "failed")
                            self.assertEqual(snap["terminal_reason"], expected_reason)
                            page = client.get(
                                service.base_url + f"/runs/{rid}/events",
                                headers=service.headers(),
                            ).json()
                            self.assertTrue(page["complete"])
                            terminals = [
                                event
                                for event in page["items"]
                                if event["kind"] == "state" and event["payload"]["terminal"]
                            ]
                            self.assertEqual(len(terminals), 1)
                            self.assertEqual(terminals[0]["payload"]["state"], "failed")
                            errors = [event for event in page["items"] if event["kind"] == "error"]
                            self.assertEqual(len(errors), 1)
                            self.assertEqual(errors[0]["payload"]["code"], expected_reason)
                            self.assertTrue(errors[0]["payload"]["message"])
                            tokens = [event["payload"]["token_id"] for event in page["items"] if event["kind"] == "token"]
                            self.assertEqual(tokens, expected_partial)
                            result = client.get(service.base_url + f"/runs/{rid}/result", headers=service.headers()).json()
                            self.assertEqual(result["status"], "ready")
                            self.assertEqual(result["result"]["state"], "failed")
                            self.assertEqual(result["result"]["output_ids"], expected_partial)
                            # Slot released: another start is accepted (same failing mode repeats safely).
                            again = post_iq_start(client, service, f"retry-{mode}", [101], 1)
                            self.assertEqual(again.status_code, 202)
                            wait_for_terminal(client, service, again.json()["run_id"], timeout=6.0)
                            # Child was reaped before terminal; no fake child left alive.
                            wait_until(lambda: not fake_iq_processes(), timeout=2.0, label=f"cleanup {mode}")
                        finally:
                            client.close()

    def test_default_disabled_and_strict_request_validation_deny_without_spawn(self) -> None:
        with temp_workdir("iq-default-http-") as td:
            with start_service(td) as service:
                client = http_client()
                try:
                    full = iq_run_start_body("default-full", [101, 102], 2)
                    r = client.post(
                        service.base_url + "/runs",
                        headers=service.headers(**{"Content-Type": "application/json"}),
                        content=canonical_json_bytes(full),
                    )
                    self.assertEqual(r.status_code, 403)
                    self.assertEqual(r.json()["error"]["code"], "engine_start_denied")
                    self.assertEqual(r.json()["error"]["details"]["engine"], "iq_stdio")
                    self.assertEqual(r.json()["error"]["details"]["reason"], "iq_stdio_adapter_default_disabled")
                    self.assertEqual(client.get(service.base_url + "/runs", headers=service.headers()).json()["total"], 0)
                    caps = client.get(service.base_url + "/capabilities", headers=service.headers()).json()
                    adapter = {item["adapter"]: item for item in caps["adapters"]}["engine_iq_stdio"]
                    self.assertFalse(adapter["available"])
                    self.assertIn("denies engine starts", adapter["reason"])
                    self.assertIn("engine_start", {item["feature"] for item in caps["unavailable_features"]})
                    cli = run_cli(
                        service,
                        "start",
                        "--request-id",
                        "default-cli-iq",
                        "--source-kind",
                        "engine",
                        "--preset",
                        "raw_ids_v1",
                        "--input-ids",
                        "101",
                        "--max-new-tokens",
                        "1",
                    )
                    self.assertEqual(cli.returncode, 1)
                    self.assertEqual(json.loads(cli.stderr)["error"]["code"], "engine_start_denied")

                    async def mcp_default() -> None:
                        async with stdio_client(mcp_params(service)) as (rstream, wstream):
                            async with ClientSession(rstream, wstream) as session:
                                await session.initialize()
                                res = await session.call_tool(
                                    "diag_v1_run_start",
                                    {
                                        "request_id": "default-mcp-iq",
                                        "source": {
                                            "kind": "engine",
                                            "engine": "iq_stdio",
                                            "input_ids": [101],
                                            "max_new_tokens": 1,
                                        },
                                        "preset": "raw_ids_v1",
                                    },
                                )
                                self.assertTrue(res.isError)
                                self.assertEqual(res.structuredContent["error"]["code"], "engine_start_denied")

                    anyio.run(mcp_default)
                    self.assertEqual(fake_iq_processes(), [])
                finally:
                    client.close()

        with temp_workdir("iq-strict-") as td:
            with start_service(td, iq_fake_worker=True, iq_fake_mode="normal") as service:
                client = http_client()
                try:
                    invalid_bodies = [
                        {"request_id": "missing", "source": {"kind": "engine", "engine": "iq_stdio"}, "preset": "raw_ids_v1"},
                        {"request_id": "badpreset", "source": {"kind": "engine", "engine": "iq_stdio", "input_ids": [101], "max_new_tokens": 1}, "preset": "sim_two_token_v1"},
                        {"request_id": "empty", "source": {"kind": "engine", "engine": "iq_stdio", "input_ids": [], "max_new_tokens": 1}, "preset": "raw_ids_v1"},
                        {"request_id": "many", "source": {"kind": "engine", "engine": "iq_stdio", "input_ids": list(range(17)), "max_new_tokens": 1}, "preset": "raw_ids_v1"},
                        {"request_id": "neg", "source": {"kind": "engine", "engine": "iq_stdio", "input_ids": [-1], "max_new_tokens": 1}, "preset": "raw_ids_v1"},
                        {"request_id": "big", "source": {"kind": "engine", "engine": "iq_stdio", "input_ids": [1_000_000_001], "max_new_tokens": 1}, "preset": "raw_ids_v1"},
                        {"request_id": "zero", "source": {"kind": "engine", "engine": "iq_stdio", "input_ids": [101], "max_new_tokens": 0}, "preset": "raw_ids_v1"},
                        {"request_id": "nine", "source": {"kind": "engine", "engine": "iq_stdio", "input_ids": [101], "max_new_tokens": 9}, "preset": "raw_ids_v1"},
                        {"request_id": "float", "source": {"kind": "engine", "engine": "iq_stdio", "input_ids": [101], "max_new_tokens": 1.0}, "preset": "raw_ids_v1"},
                        {
                            "request_id": "exe",
                            "source": {"kind": "engine", "engine": "iq_stdio", "input_ids": [101], "max_new_tokens": 1, "executable": "/bin/sh"},
                            "preset": "raw_ids_v1",
                        },
                        {
                            "request_id": "args",
                            "source": {"kind": "engine", "engine": "iq_stdio", "input_ids": [101], "max_new_tokens": 1, "args": ["-c", "id"]},
                            "preset": "raw_ids_v1",
                        },
                        {
                            "request_id": "path",
                            "source": {"kind": "engine", "engine": "iq_stdio", "input_ids": [101], "max_new_tokens": 1, "path": "/bin/sh"},
                            "preset": "raw_ids_v1",
                        },
                        {
                            "request_id": "shell",
                            "source": {"kind": "engine", "engine": "iq_stdio", "input_ids": [101], "max_new_tokens": 1, "shell": True},
                            "preset": "raw_ids_v1",
                        },
                    ]
                    for body in invalid_bodies:
                        with self.subTest(request_id=body["request_id"]):
                            r = client.post(
                                service.base_url + "/runs",
                                headers=service.headers(**{"Content-Type": "application/json"}),
                                content=canonical_json_bytes(body),
                            )
                            self.assertEqual(r.status_code, 400, r.text)
                            self.assertEqual(r.json()["error"]["code"], "invalid_request")
                    self.assertEqual(client.get(service.base_url + "/runs", headers=service.headers()).json()["total"], 0)
                    self.assertEqual(fake_iq_processes(), [])

                    async def mcp_invalid() -> None:
                        async with stdio_client(mcp_params(service)) as (rstream, wstream):
                            async with ClientSession(rstream, wstream) as session:
                                await session.initialize()
                                bad = await session.call_tool(
                                    "diag_v1_run_start",
                                    {
                                        "request_id": "mcp-exe",
                                        "source": {
                                            "kind": "engine",
                                            "engine": "iq_stdio",
                                            "input_ids": [101],
                                            "max_new_tokens": 1,
                                            "executable": "/bin/sh",
                                        },
                                        "preset": "raw_ids_v1",
                                    },
                                )
                                self.assertTrue(bad.isError)
                                self.assertEqual(bad.structuredContent["error"]["code"], "invalid_arguments")

                    anyio.run(mcp_invalid)
                finally:
                    client.close()

    def test_http_mcp_cli_parity_on_real_pipe_iq_run(self) -> None:
        with temp_workdir("iq-parity-") as td:
            with start_service(td, iq_fake_worker=True, iq_fake_mode="normal") as service:
                client = http_client()
                try:
                    caps_http = client.get(service.base_url + "/capabilities", headers=service.headers()).json()
                    started = post_iq_start(client, service, "iq-http-parity", [101, 102, 103], 2)
                    self.assertEqual(started.status_code, 202)
                    rid = started.json()["run_id"]
                    snap = wait_for_terminal(client, service, rid)
                    self.assertEqual(snap["state"], "succeeded")
                    events_http = client.get(
                        service.base_url + f"/runs/{rid}/events",
                        headers=service.headers(),
                        params={"after": "0", "limit": "64", "wait_ms": "0"},
                    ).json()
                    result_http = client.get(service.base_url + f"/runs/{rid}/result", headers=service.headers()).json()
                    self.assertEqual(result_http["result"]["output_ids"], [201, 202])

                    mcp_state: dict[str, object] = {}

                    async def mcp_flow() -> None:
                        async with stdio_client(mcp_params(service)) as (rstream, wstream):
                            async with ClientSession(rstream, wstream) as session:
                                await session.initialize()
                                listed = await session.list_tools()
                                self.assertEqual([tool.name for tool in listed.tools], [tool["name"] for tool in mcp_tools()])
                                cap = await session.call_tool("diag_v1_capabilities", {})
                                self.assertFalse(cap.isError)
                                mcp_state["caps"] = cap.structuredContent
                                events = await session.call_tool(
                                    "diag_v1_events_read",
                                    {"run_id": rid, "after": "0", "limit": 64, "wait_ms": 0},
                                )
                                self.assertFalse(events.isError)
                                mcp_state["events"] = events.structuredContent
                                result = await session.call_tool("diag_v1_result_read", {"run_id": rid})
                                self.assertFalse(result.isError)
                                mcp_state["result"] = result.structuredContent
                                status = await session.call_tool("diag_v1_run_status", {"run_id": rid})
                                self.assertEqual(status.structuredContent["state"], "succeeded")
                                mcp_start = await session.call_tool(
                                    "diag_v1_run_start",
                                    {
                                        "request_id": "iq-mcp-start",
                                        "source": {
                                            "kind": "engine",
                                            "engine": "iq_stdio",
                                            "input_ids": [101],
                                            "max_new_tokens": 1,
                                        },
                                        "preset": "raw_ids_v1",
                                    },
                                )
                                self.assertFalse(mcp_start.isError)
                                rid_mcp = mcp_start.structuredContent["run_id"]
                                for _ in range(120):
                                    st = await session.call_tool("diag_v1_run_status", {"run_id": rid_mcp})
                                    if st.structuredContent["terminal"]:
                                        break
                                    await anyio.sleep(0.05)
                                res_mcp = await session.call_tool("diag_v1_result_read", {"run_id": rid_mcp})
                                self.assertFalse(res_mcp.isError)
                                mcp_state["mcp_start_result"] = res_mcp.structuredContent

                    anyio.run(mcp_flow)
                    self.assertEqual(canonical_digest(mcp_state["caps"]), canonical_digest(caps_http))
                    self.assertEqual(canonical_digest(mcp_state["events"]), canonical_digest(events_http))
                    self.assertEqual(canonical_digest(mcp_state["result"]), canonical_digest(result_http))
                    self.assertEqual(mcp_state["mcp_start_result"]["result"]["output_ids"], [201])
                    self.assertEqual(mcp_state["mcp_start_result"]["result"]["input_ids"], [101])

                    cli_result = run_cli(service, "result", rid)
                    self.assertEqual(cli_result.returncode, 0, cli_result.stderr)
                    self.assertEqual(canonical_digest(json.loads(cli_result.stdout)), canonical_digest(result_http))
                    cli_events = run_cli(service, "events", rid, "--after", "0", "--limit", "64")
                    self.assertEqual(cli_events.returncode, 0, cli_events.stderr)
                    self.assertEqual(canonical_digest(json.loads(cli_events.stdout)), canonical_digest(events_http))
                    cli_caps = run_cli(service, "capabilities")
                    self.assertEqual(cli_caps.returncode, 0, cli_caps.stderr)
                    self.assertEqual(canonical_digest(json.loads(cli_caps.stdout)), canonical_digest(caps_http))
                    cli_start = run_cli(
                        service,
                        "start",
                        "--request-id",
                        "cli-iq-parity",
                        "--source-kind",
                        "engine",
                        "--preset",
                        "raw_ids_v1",
                        "--input-ids",
                        "101,102,103",
                        "--max-new-tokens",
                        "2",
                    )
                    self.assertEqual(cli_start.returncode, 0, cli_start.stderr)
                    rid_cli = json.loads(cli_start.stdout)["run_id"]
                    wait_for_terminal(client, service, rid_cli)
                    cli_res = run_cli(service, "result", rid_cli)
                    self.assertEqual(cli_res.returncode, 0, cli_res.stderr)
                    self.assertEqual(json.loads(cli_res.stdout)["result"]["output_ids"], [201, 202])
                    cli_runs = run_cli(service, "runs", "--source", "engine")
                    self.assertEqual(cli_runs.returncode, 0, cli_runs.stderr)
                    self.assertGreaterEqual(json.loads(cli_runs.stdout)["total"], 3)
                finally:
                    client.close()

    def test_barrier_token_before_done_release_and_cancel_partial_actual_http(self) -> None:
        with temp_workdir("iq-barrier-service-") as td:
            with start_service(td, iq_fake_worker=True, iq_fake_mode="barrier") as service:
                client = http_client()
                try:
                    started = post_iq_start(client, service, "iq-barrier-ok", [101, 102, 103], 2)
                    self.assertEqual(started.status_code, 202)
                    rid = started.json()["run_id"]
                    for _ in range(150):
                        page = client.get(
                            service.base_url + f"/runs/{rid}/events",
                            headers=service.headers(),
                            params={"after": "0", "limit": "64", "wait_ms": "0"},
                        ).json()
                        if any(e["kind"] == "token" and e["payload"]["token_id"] == 201 for e in page["items"]):
                            break
                        time.sleep(0.02)
                    else:
                        self.fail("first token not observed before DONE")
                    self.assertFalse(page["complete"])
                    snap = client.get(service.base_url + f"/runs/{rid}", headers=service.headers()).json()
                    self.assertFalse(snap["terminal"])
                    self.assertFalse(any(e["kind"] == "state" and e["payload"]["state"] == "succeeded" for e in page["items"]))
                    service.iq_barrier_file.write_text("release\n", encoding="utf-8")
                    final = wait_for_terminal(client, service, rid, timeout=5.0)
                    self.assertEqual(final["state"], "succeeded")
                    result = client.get(service.base_url + f"/runs/{rid}/result", headers=service.headers()).json()
                    self.assertEqual(result["result"]["output_ids"], [201, 202])
                    full = client.get(service.base_url + f"/runs/{rid}/events", headers=service.headers()).json()
                    self.assertEqual(
                        [e["kind"] for e in full["items"]],
                        ["state", "state", "token", "token", "state"],
                    )
                    service.iq_barrier_file.unlink(missing_ok=True)

                    cancel_started = post_iq_start(client, service, "iq-barrier-cancel", [101, 102, 103], 2)
                    self.assertEqual(cancel_started.status_code, 202)
                    rid2 = cancel_started.json()["run_id"]
                    for _ in range(150):
                        page2 = client.get(
                            service.base_url + f"/runs/{rid2}/events",
                            headers=service.headers(),
                            params={"after": "0", "limit": "64", "wait_ms": "0"},
                        ).json()
                        if any(e["kind"] == "token" and e["payload"]["token_id"] == 201 for e in page2["items"]):
                            break
                        time.sleep(0.02)
                    else:
                        self.fail("token before barrier cancel not observed")
                    cancel = client.post(
                        service.base_url + f"/runs/{rid2}/cancel",
                        headers=service.headers(**{"Content-Type": "application/json"}),
                        content=canonical_json_bytes({"request_id": "iq-barrier-cancel-1"}),
                    )
                    self.assertEqual(cancel.status_code, 200)
                    self.assertEqual(cancel.json()["state"], "cancelling")
                    final2 = wait_for_terminal(client, service, rid2, timeout=5.0)
                    self.assertEqual(final2["state"], "cancelled")
                    self.assertEqual(final2["terminal_reason"], "cancelled")
                    result2 = client.get(service.base_url + f"/runs/{rid2}/result", headers=service.headers()).json()
                    self.assertEqual(result2["result"]["state"], "cancelled")
                    self.assertEqual(result2["result"]["output_ids"], [201])
                    page2_full = client.get(service.base_url + f"/runs/{rid2}/events", headers=service.headers()).json()
                    self.assertTrue(page2_full["complete"])
                    self.assertEqual(
                        [e["kind"] for e in page2_full["items"] if e["kind"] == "token"],
                        ["token"],
                    )
                    self.assertTrue(any(e["kind"] == "state" and e["payload"]["state"] == "cancelling" for e in page2_full["items"]))
                    self.assertTrue(any(e["kind"] == "state" and e["payload"]["state"] == "cancelled" for e in page2_full["items"]))
                    self.assertFalse(any(e["kind"] == "state" and e["payload"]["state"] == "succeeded" for e in page2_full["items"]))
                finally:
                    client.close()
            wait_until(lambda: not fake_iq_processes(), timeout=2.0, label="barrier children gone")


    def test_cancel_during_ready_actual_http_and_slot_release(self) -> None:
        with temp_workdir("iq-ready-http-") as td:
            with start_service(td, iq_fake_worker=True, iq_fake_mode="ready_stall") as service:
                client = http_client()
                try:
                    started = post_iq_start(client, service, "iq-ready-http", [101], 1)
                    self.assertEqual(started.status_code, 202)
                    rid = started.json()["run_id"]
                    wait_until(
                        lambda: client.get(service.base_url + f"/runs/{rid}", headers=service.headers()).json()["state"]
                        in ("accepted", "running"),
                        timeout=2.0,
                        label="ready-stall accepted/running",
                    )
                    time.sleep(0.08)
                    started_at = time.monotonic()
                    cancel = client.post(
                        service.base_url + f"/runs/{rid}/cancel",
                        headers=service.headers(**{"Content-Type": "application/json"}),
                        content=canonical_json_bytes({"request_id": "iq-ready-http-cancel"}),
                    )
                    self.assertEqual(cancel.status_code, 200)
                    self.assertEqual(cancel.json()["state"], "cancelling")
                    final = wait_for_terminal(client, service, rid, timeout=3.0)
                    self.assertLess(time.monotonic() - started_at, 2.0)
                    self.assertEqual(final["state"], "cancelled")
                    result = client.get(service.base_url + f"/runs/{rid}/result", headers=service.headers()).json()
                    self.assertEqual(result["result"]["state"], "cancelled")
                    self.assertEqual(result["result"]["output_ids"], [])
                    again = post_iq_start(client, service, "iq-ready-http-again", [101], 1)
                    self.assertEqual(again.status_code, 202)
                    rid2 = again.json()["run_id"]
                    time.sleep(0.05)
                    cancel2 = client.post(
                        service.base_url + f"/runs/{rid2}/cancel",
                        headers=service.headers(**{"Content-Type": "application/json"}),
                        content=canonical_json_bytes({"request_id": "iq-ready-http-cancel-2"}),
                    )
                    self.assertEqual(cancel2.status_code, 200)
                    wait_for_terminal(client, service, rid2, timeout=3.0)
                finally:
                    client.close()
            wait_until(lambda: not fake_iq_processes(), timeout=2.0, label="ready HTTP children gone")


class IqCancellationAndCleanupTests(unittest.TestCase):
    def test_cancel_during_ready_stops_owned_child_bounded(self) -> None:
        with temp_workdir("iq-cancel-ready-") as td:
            store, manager = start_iq_manager(td, "ready_stall")
            try:
                ref, _ = manager.start_run(make_iq_request("cancel-ready", [101], 1))
                worker = manager._workers[ref.run_id]
                wait_until(
                    lambda: getattr(worker, "transport", None) is not None and worker.transport.pid is not None,
                    timeout=3.0,
                    label="ready_stall child spawned",
                )
                pid = int(worker.transport.pid)
                started = time.monotonic()
                snap = manager.cancel_run(m.RunCancelRequest(run_id=ref.run_id, request_id="cancel-ready-1"))
                self.assertEqual(snap.state, "cancelling")
                final = wait_terminal_in_store(store, ref.run_id, timeout=3.0)
                elapsed = time.monotonic() - started
                self.assertLess(elapsed, 1.5)
                self.assertEqual(final.state, "cancelled")
                self.assertEqual(final.terminal_reason, "cancelled")
                worker.thread.join(timeout=2.0)
                self.assertFalse(worker.thread.is_alive())
                self.assertTrue(pid_is_gone(pid))
                observations = worker.observations
                self.assertEqual(observations["outcome_state"], "cancelled")
                self.assertFalse(observations["transcript"]["cancel_signal_sent"])
                self.assertTrue(observations["cleanup_info"]["reaped"])
                self.assertIn("sent_sigterm_owned_pgrp", observations["cleanup_info"]["cleanup_actions"])
                result = store.get_result(ref.run_id)
                self.assertEqual(result.result.state, "cancelled")
                self.assertEqual(result.result.output_ids, [])
            finally:
                manager.shutdown()
                store.close()

    def test_cancel_during_generation_preserves_partial_and_drains_done(self) -> None:
        with temp_workdir("iq-cancel-gen-") as td:
            store, manager = start_iq_manager(td, "barrier")
            try:
                ref, _ = manager.start_run(make_iq_request("cancel-gen", [101, 102, 103], 2))
                worker = manager._workers[ref.run_id]
                wait_token_visible(store, ref.run_id, 201)
                pid = int(worker.transport.pid)
                self.assertFalse(store.get_snapshot(ref.run_id).terminal)
                started = time.monotonic()
                manager.cancel_run(m.RunCancelRequest(run_id=ref.run_id, request_id="cancel-gen-1"))
                final = wait_terminal_in_store(store, ref.run_id, timeout=3.0)
                self.assertLess(time.monotonic() - started, 1.5)
                self.assertEqual(final.state, "cancelled")
                worker.thread.join(timeout=2.0)
                self.assertFalse(worker.thread.is_alive())
                self.assertTrue(pid_is_gone(pid))
                observations = worker.observations
                self.assertEqual(observations["outcome_state"], "cancelled")
                self.assertTrue(observations["transcript"]["cancel_signal_sent"])
                self.assertTrue(observations["drain_info"]["cancel_signal_sent"])
                self.assertTrue(observations["drain_info"]["drained_terminal"])
                self.assertFalse(observations["drain_info"]["drain_timed_out"])
                self.assertTrue(observations["cleanup_info"]["reaped"])
                result = store.get_result(ref.run_id)
                self.assertEqual(result.result.state, "cancelled")
                self.assertEqual(result.result.output_ids, [201])
                page = store.get_events(m.EventsReadRequest(run_id=ref.run_id, after="0", limit=64, wait_ms=0))
                self.assertTrue(page.complete)
                self.assertEqual([e.payload.token_id for e in page.items if e.kind == "token"], [201])
                self.assertFalse(any(e.kind == "state" and e.payload.state == "succeeded" for e in page.items))
            finally:
                manager.shutdown()
                store.close()

    def test_timed_drain_kills_unresponsive_child_and_reaps(self) -> None:
        with temp_workdir("iq-drain-stall-") as td:
            store, manager = start_iq_manager(td, "drain_stall")
            try:
                ref, _ = manager.start_run(
                    make_iq_request("drain-stall", [101, 102, 103], 2, cleanup_grace_ms=100, deadline_ms=4000)
                )
                worker = manager._workers[ref.run_id]
                wait_token_visible(store, ref.run_id, 201)
                pid = int(worker.transport.pid)
                started = time.monotonic()
                manager.cancel_run(m.RunCancelRequest(run_id=ref.run_id, request_id="drain-stall-1"))
                final = wait_terminal_in_store(store, ref.run_id, timeout=3.0)
                elapsed = time.monotonic() - started
                self.assertLess(elapsed, 1.5)
                self.assertEqual(final.state, "cancelled")
                worker.thread.join(timeout=2.0)
                self.assertFalse(worker.thread.is_alive())
                self.assertTrue(pid_is_gone(pid))
                observations = worker.observations
                self.assertTrue(observations["transcript"]["cancel_signal_sent"])
                self.assertTrue(observations["drain_info"]["drain_timed_out"])
                self.assertFalse(observations["drain_info"]["drained_terminal"])
                self.assertTrue(observations["cleanup_info"]["reaped"])
                actions = observations["cleanup_info"]["cleanup_actions"]
                self.assertIn("sent_sigterm_owned_pgrp", actions)
                result = store.get_result(ref.run_id)
                self.assertEqual(result.result.state, "cancelled")
                self.assertEqual(result.result.output_ids, [201])
            finally:
                manager.shutdown()
                store.close()

    def test_no_cancel_capability_never_sends_sigusr1_and_tears_down_owned_group(self) -> None:
        with temp_workdir("iq-no-cancel-") as td:
            store, manager = start_iq_manager(td, "no_cancel")
            try:
                ref, _ = manager.start_run(
                    make_iq_request("no-cancel", [101, 102], 1, cleanup_grace_ms=100, deadline_ms=4000)
                )
                worker = manager._workers[ref.run_id]
                wait_token_visible(store, ref.run_id, 201)
                pid = int(worker.transport.pid)
                manager.cancel_run(m.RunCancelRequest(run_id=ref.run_id, request_id="no-cancel-1"))
                final = wait_terminal_in_store(store, ref.run_id, timeout=3.0)
                self.assertEqual(final.state, "cancelled")
                worker.thread.join(timeout=2.0)
                self.assertFalse(worker.thread.is_alive())
                self.assertTrue(pid_is_gone(pid))
                transcript = worker.observations["transcript"]
                self.assertFalse(transcript["cancel_signal_sent"])
                self.assertNotIn("SIGUSR1_UNEXPECTED", transcript.get("stderr_excerpt", ""))
                self.assertIn("sent_sigterm_owned_pgrp", worker.observations["cleanup_info"]["cleanup_actions"])
                self.assertTrue(worker.observations["cleanup_info"]["reaped"])
                self.assertEqual(store.get_result(ref.run_id).result.output_ids, [201])
            finally:
                manager.shutdown()
                store.close()

    def test_absolute_deadline_during_generation_times_out_and_cleans_child(self) -> None:
        with temp_workdir("iq-deadline-") as td:
            store, manager = start_iq_manager(td, "barrier")
            try:
                ref, _ = manager.start_run(
                    make_iq_request("deadline-iq", [101, 102, 103], 2, deadline_ms=250, cleanup_grace_ms=100)
                )
                worker = manager._workers[ref.run_id]
                wait_token_visible(store, ref.run_id, 201)
                pid = int(worker.transport.pid)
                final = wait_terminal_in_store(store, ref.run_id, timeout=3.0)
                self.assertEqual(final.state, "timed_out")
                self.assertEqual(final.terminal_reason, "deadline_exceeded")
                worker.thread.join(timeout=2.0)
                self.assertFalse(worker.thread.is_alive())
                self.assertTrue(pid_is_gone(pid))
                self.assertTrue(worker.observations["cleanup_info"]["reaped"])
                result = store.get_result(ref.run_id)
                self.assertEqual(result.result.state, "timed_out")
                self.assertEqual(result.result.output_ids, [201])
            finally:
                manager.shutdown()
                store.close()

    def test_shutdown_cleans_child_without_terminal_and_restart_marks_interrupted(self) -> None:
        with temp_workdir("iq-shutdown-") as td:
            store, manager = start_iq_manager(td, "barrier")
            ref = None
            worker = None
            pid = None
            try:
                ref, _ = manager.start_run(make_iq_request("shutdown-iq", [101, 102, 103], 2))
                worker = manager._workers[ref.run_id]
                wait_token_visible(store, ref.run_id, 201)
                pid = int(worker.transport.pid)
                started = time.monotonic()
                manager.shutdown()
                self.assertLess(time.monotonic() - started, 3.0)
                self.assertFalse(worker.thread.is_alive())
                self.assertTrue(pid_is_gone(pid))
                snap = store.get_snapshot(ref.run_id)
                self.assertFalse(snap.terminal)
                self.assertTrue(worker.observations["stop_requested"])
                store.close()
            finally:
                if worker is not None and worker.thread is not None and worker.thread.is_alive():
                    manager.shutdown()
                if pid is not None:
                    wait_until(lambda: pid_is_gone(pid), timeout=2.0, label="shutdown child gone")

            reopened = JournalStore(td)
            manager2 = RunManager(reopened, iq_profile=offline_fake_iq_profile(mode="normal"))
            try:
                assert ref is not None
                interrupted = reopened.recover_interrupted()
                self.assertIn(ref.run_id, interrupted)
                final = reopened.get_snapshot(ref.run_id)
                self.assertEqual(final.state, "interrupted")
                self.assertEqual(final.terminal_reason, "service_restart")
                result = reopened.get_result(ref.run_id)
                self.assertEqual(result.result.state, "interrupted")
                self.assertEqual(result.result.output_ids, [201])
                next_ref, created = manager2.start_run(make_iq_request("after-shutdown", [101], 1))
                self.assertTrue(created)
                fresh = wait_terminal_in_store(reopened, next_ref.run_id)
                self.assertEqual(fresh.state, "succeeded")
                self.assertEqual(reopened.get_result(next_ref.run_id).result.output_ids, [201])
            finally:
                manager2.shutdown()
                reopened.close()


if __name__ == "__main__":
    unittest.main()
