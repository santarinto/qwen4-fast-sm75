"""Durable regressions for the four Fox Q166 blockers.

All cases use only disposable loopback fixtures, the real offline fake CPU child
and, where noted, the actual stdio MCP SDK and CLI. No real model, GPU, shared
service, external network, prompt retention or credentials are used.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import secrets
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

import anyio
import httpx
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from diagnostics import models as m
from diagnostics.adapters.iq_stdio.profile import offline_fake_iq_profile
from diagnostics.adapters.iq_stdio.protocol import ReadyMessage
from diagnostics.adapters.iq_stdio.transport import IqStdioTransport
from diagnostics.auth import AuthState
from diagnostics.chat import ChatBindingService, ChatFixtureContext
from diagnostics.simulator import RunManager
from diagnostics.store import JournalStore
from diagnostics.tests.q166.support import (
    chat_arm_body,
    chat_payload,
    chat_start_body,
    issue_arm_http,
    ledger_entries,
    open_diag_session,
    post_json,
    start_chat_fixture,
    wait_chat_read,
)
from diagnostics.tests.slice.support import (
    PYTHON,
    REPO_ROOT,
    canonical_digest,
    fake_iq_processes,
    run_cli_offline,
    temp_workdir,
    wait_until,
)
from tools import serve

NO_CHILD_ACTIONS = ["no_child_spawned"]


def _proxy_chat(
    client: httpx.Client,
    fixture: Any,
    arm_handle: str,
    payload: dict[str, Any],
    *,
    chat_token: str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    headers = {
        **fixture.chat_headers(chat_token),
        "Content-Type": "application/json",
        "X-Q4SM-Chat-Arm": arm_handle,
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    with client.stream(
        "POST",
        fixture.origin + "/v1/chat/completions",
        headers=headers,
        content=raw,
    ) as response:
        body = b"".join(response.iter_bytes())
        hdrs = {k.lower(): v for k, v in response.headers.items()}
        return response.status_code, hdrs, body


def _session_client(fixture: Any) -> tuple[httpx.Client, str]:
    client = httpx.Client(base_url=fixture.origin, trust_env=False, timeout=15.0)
    csrf = open_diag_session(client, fixture)
    return client, csrf


def _arm_session(
    client: httpx.Client,
    fixture: Any,
    csrf: str,
    request_id: str,
    payload: dict[str, Any],
    **overrides: Any,
) -> httpx.Response:
    body = chat_arm_body(request_id, payload, **overrides)
    return post_json(
        client,
        fixture.base_url + "/chat/arms",
        body,
        headers={"Origin": fixture.origin, "X-Q4SM-CSRF": csrf},
    )


def _start_typed(
    client: httpx.Client,
    fixture: Any,
    request_id: str,
    arm_handle: str,
    payload: dict[str, Any],
    *,
    capability: str | None = None,
    chat_token: str | None = None,
) -> httpx.Response:
    return post_json(
        client,
        fixture.base_url + "/chat/runs",
        chat_start_body(request_id, arm_handle, payload),
        headers=fixture.headers(
            capability=capability,
            **{"X-Q4SM-Chat-Authorization": f"Bearer {chat_token or fixture.chat_token}"},
        ),
    )


def _expected_headers(binding: dict[str, Any]) -> dict[str, str]:
    return {
        "Content-Type": "application/json",
        "X-Q4SM-Expected-Chat-Id": binding["chat_completion_id"],
        "X-Q4SM-Expected-Request-Id": binding["request_id"],
        "X-Q4SM-Expected-Profile-Id": binding["profile_id"],
        "X-Q4SM-Expected-Profile-Generation": binding["profile_generation"],
        "X-Q4SM-Expected-Profile-Sha256": binding["profile_sha256"],
        "X-Q4SM-Expected-Capture-Preset": binding["capture_preset"],
        "X-Q4SM-Expected-Payload-Sha256": binding["payload_sha256"],
    }


def _terminal_events(page: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        event
        for event in page["items"]
        if event["kind"] == "state" and event["payload"]["terminal"]
    ]


class PrelaunchAndExpiryRegressionTests(unittest.TestCase):
    def _run_mode(self, mode: str) -> None:
        with temp_workdir(f"q166-fox-pre-{mode}-") as td:
            runtime = td / "runtime"
            runtime.mkdir(mode=0o700)
            store = JournalStore(runtime)
            profile = offline_fake_iq_profile(mode="normal")
            manager = RunManager(store, iq_profile=profile)
            token = secrets.token_urlsafe(32)
            auth = AuthState(secrets.token_urlsafe(32), "127.0.0.1", "http://127.0.0.1")
            auth.add_chat_token(token, "operator")
            service = ChatBindingService(
                store,
                manager,
                profile,
                auth=auth,
                deadline_ms=400,
                worker_ledger_path=runtime / "ledger.jsonl",
            )
            data = chat_payload("test")
            arm = service.issue_arm(
                "operator", m.ChatArmRequest.model_validate(chat_arm_body("fox-test", data))
            )
            role = threading.Event()
            resume = threading.Event()

            class Handler(serve.make_handler(ChatFixtureContext(chat_token=token), binding_seam=service)):
                def _send_sse(self, obj: Any) -> bool:  # type: ignore[override]
                    sent = super()._send_sse(obj)
                    if not role.is_set():
                        role.set()
                        resume.wait(4)
                    return sent

            with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
                thread = threading.Thread(
                    target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
                )
                thread.start()
                try:
                    base = f"http://127.0.0.1:{server.server_port}"
                    with httpx.Client(base_url=base, trust_env=False, timeout=7) as client:
                        with client.stream(
                            "POST",
                            "/v1/chat/completions",
                            headers={
                                "Authorization": "Bearer " + token,
                                "X-Q4SM-Chat-Arm": arm.arm_handle,
                            },
                            json=data,
                        ) as response:
                            self.assertEqual(response.status_code, 200)
                            self.assertTrue(role.wait(2))
                            rid = response.headers["x-q4sm-run-id"]
                            binding = store.get_chat_binding(rid, principal="operator")
                            self.assertEqual(
                                binding.chat_completion_id,
                                response.headers["x-q4sm-chat-id"],
                            )
                            # Ownership is registered at reservation before the
                            # role flush; the child has not been dispatched yet.
                            self.assertFalse(manager.get_worker_observations(rid))
                            self.assertIn(rid, manager._workers)
                            self.assertEqual(fake_iq_processes(), [])
                            if mode == "cancel":
                                ack = manager.cancel_run(
                                    m.RunCancelRequest(run_id=rid, request_id="cancel-first"),
                                    principal="operator",
                                )
                                self.assertEqual(ack.state, "cancelling")
                            elif mode == "late":
                                time.sleep(0.62)
                            resume.set()
                            body = response.read()
                        self.assertEqual(b"[DONE]" in body, mode == "ok")
                        wait_until(
                            lambda: bool(ledger_entries(runtime / "ledger.jsonl")),
                            timeout=4.0,
                            label=f"{mode} ledger",
                        )
                        final = store.get_snapshot(rid)
                        self.assertTrue(final.terminal)
                        expected = {"ok": "succeeded", "cancel": "cancelled", "late": "timed_out"}[mode]
                        self.assertEqual(final.state, expected)
                        read = service.read_chat_run(
                            "operator",
                            m.ChatRunReadRequest(run_id=rid, after="0", limit=64),
                        )
                        events = store.get_events(
                            m.EventsReadRequest(run_id=rid, after="0", limit=64, wait_ms=0)
                        ).model_dump(mode="json")
                        terminals = _terminal_events(events)
                        self.assertEqual(len(terminals), 1)
                        self.assertEqual(terminals[0]["payload"]["state"], expected)
                        ledger = ledger_entries(runtime / "ledger.jsonl")
                        self.assertEqual(len(ledger), 1)
                        record = ledger[0]
                        if mode == "ok":
                            self.assertEqual(read.delivery_status, "complete")
                            self.assertTrue(read.delivery_complete)
                            self.assertTrue(record["spawned"])
                            self.assertEqual(record["gen_count"], 1)
                            self.assertTrue(record["reaped"])
                            self.assertEqual(
                                store.get_result(rid).result.output_ids, [201, 202]
                            )  # type: ignore[union-attr]
                        else:
                            self.assertFalse(record["spawned"])
                            self.assertEqual(record["gen_count"], 0)
                            self.assertEqual(record["sent_lines"], [])
                            self.assertIsNone(record["pid"])
                            self.assertTrue(record["reaped"])
                            self.assertEqual(record["cleanup_actions"], NO_CHILD_ACTIONS)
                            self.assertFalse(read.delivery_complete)
                            if mode == "cancel":
                                self.assertEqual(read.delivery_status, "cancelled")
                            else:
                                self.assertEqual(read.delivery_status, "incomplete")
                            self.assertEqual(fake_iq_processes(), [])

                        # Fresh admission after the terminal no-child outcome works and
                        # runs the normal positive control exactly once.
                        arm2 = service.issue_arm(
                            "operator",
                            m.ChatArmRequest.model_validate(chat_arm_body("fox-fresh", data)),
                        )
                        with client.stream(
                            "POST",
                            "/v1/chat/completions",
                            headers={
                                "Authorization": "Bearer " + token,
                                "X-Q4SM-Chat-Arm": arm2.arm_handle,
                            },
                            json=data,
                        ) as fresh:
                            self.assertEqual(fresh.status_code, 200)
                            fresh_rid = fresh.headers["x-q4sm-run-id"]
                            self.assertNotEqual(fresh_rid, rid)
                            fresh_body = fresh.read()
                        self.assertIn(b"[DONE]", fresh_body)
                        wait_until(
                            lambda: bool(ledger_entries(runtime / "ledger.jsonl")) and len(
                                ledger_entries(runtime / "ledger.jsonl")
                            )
                            == 2,
                            timeout=4.0,
                            label="fresh ledger",
                        )
                        fresh_final = store.get_snapshot(fresh_rid)
                        self.assertTrue(fresh_final.terminal)
                        self.assertEqual(fresh_final.state, "succeeded")
                        fresh_read = service.read_chat_run(
                            "operator",
                            m.ChatRunReadRequest(run_id=fresh_rid, after="0", limit=64),
                        )
                        self.assertTrue(fresh_read.delivery_complete)
                        fresh_record = ledger_entries(runtime / "ledger.jsonl")[1]
                        self.assertTrue(fresh_record["spawned"])
                        self.assertEqual(fresh_record["gen_count"], 1)
                        self.assertTrue(fresh_record["reaped"])
                        self.assertEqual(fake_iq_processes(), [])
                finally:
                    resume.set()
                    server.shutdown()
                    thread.join(timeout=2.0)
                    manager.shutdown()
                    service.shutdown()
                    store.close()
            self.assertEqual(fake_iq_processes(), [])

    def test_positive_control_role_flush_reservation_completes_once(self) -> None:
        self._run_mode("ok")

    def test_cancel_before_dispatch_zero_launch_gen_one_terminal_and_fresh_admission(self) -> None:
        self._run_mode("cancel")

    def test_expiry_wins_before_dispatch_zero_launch_gen_one_terminal_and_fresh_admission(self) -> None:
        self._run_mode("late")


class HandshakeCancelRegressionTests(unittest.TestCase):
    def test_cancel_during_handshake_sends_zero_gen_reaps_and_frees_slot(self) -> None:
        with temp_workdir("q166-fox-handshake-") as td:
            with start_chat_fixture(
                td, iq_fake_mode="ready_stall", deadline_ms=5000
            ) as fixture:
                client, csrf = _session_client(fixture)
                try:
                    payload = chat_payload("handshake cancel", max_tokens=2)
                    arm = _arm_session(client, fixture, csrf, "handshake-1", payload)
                    self.assertEqual(arm.status_code, 200, arm.text)
                    start = _start_typed(
                        client,
                        fixture,
                        "handshake-1",
                        arm.json()["arm_handle"],
                        payload,
                    )
                    self.assertEqual(start.status_code, 202, start.text)
                    started = start.json()
                    binding = started["binding"]
                    rid = binding["run_id"]
                    wait_until(
                        lambda: len(fake_iq_processes()) == 1,
                        timeout=4.0,
                        label="handshake child spawned",
                    )
                    wait_until(
                        lambda: client.get(
                            fixture.base_url + f"/runs/{rid}", headers=fixture.headers()
                        ).json()["state"]
                        == "running",
                        timeout=4.0,
                        label="running committed before handshake",
                    )
                    cancel = post_json(
                        client,
                        fixture.base_url + f"/runs/{rid}/cancel",
                        {"request_id": "handshake-cancel"},
                        headers=fixture.headers(**{"Content-Type": "application/json"}),
                    )
                    self.assertEqual(cancel.status_code, 200, cancel.text)
                    final = wait_chat_read(
                        client,
                        fixture,
                        rid,
                        lambda v: v["terminal"] and v["reply_finished"],
                        timeout=8.0,
                    )
                    self.assertEqual(final["state"], "cancelled")
                    self.assertEqual(final["generation_state"], "cancelled")
                    self.assertEqual(final["delivery_status"], "cancelled")
                    self.assertFalse(final["delivery_complete"])
                    self.assertFalse(final["complete"])
                    wait_until(
                        lambda: len(ledger_entries(fixture.ledger_path)) == 1,
                        timeout=4.0,
                        label="handshake ledger",
                    )
                    record = ledger_entries(fixture.ledger_path)[0]
                    self.assertTrue(record["spawned"])
                    self.assertIsNotNone(record["pid"])
                    self.assertEqual(record["gen_count"], 0)
                    self.assertFalse(
                        any(line.startswith("GEN ") for line in record["sent_lines"])
                    )
                    self.assertTrue(record["reaped"])
                    self.assertEqual(fake_iq_processes(), [])
                    events = client.get(
                        fixture.base_url + f"/runs/{rid}/events",
                        headers=fixture.headers(),
                        params={"after": "0", "limit": 64, "wait_ms": 0},
                    ).json()
                    terminals = _terminal_events(events)
                    self.assertEqual(len(terminals), 1)
                    self.assertEqual(terminals[0]["payload"]["state"], "cancelled")
                    result = client.get(
                        fixture.base_url + f"/runs/{rid}/result",
                        headers=fixture.headers(),
                    ).json()
                    self.assertEqual(result["result"]["state"], "cancelled")
                    self.assertEqual(result["result"]["output_ids"], [])

                    # Fresh admission after handshake cancellation reuses the slot.
                    payload2 = chat_payload("handshake fresh", max_tokens=2)
                    arm2 = _arm_session(client, fixture, csrf, "handshake-2", payload2)
                    self.assertEqual(arm2.status_code, 200, arm2.text)
                    start2 = _start_typed(
                        client,
                        fixture,
                        "handshake-2",
                        arm2.json()["arm_handle"],
                        payload2,
                    )
                    self.assertEqual(start2.status_code, 202, start2.text)
                    rid2 = start2.json()["binding"]["run_id"]
                    self.assertNotEqual(rid2, rid)
                    wait_until(
                        lambda: len(fake_iq_processes()) == 1,
                        timeout=4.0,
                        label="fresh handshake child spawned",
                    )
                    cancel2 = post_json(
                        client,
                        fixture.base_url + f"/runs/{rid2}/cancel",
                        {"request_id": "handshake-cancel-2"},
                        headers=fixture.headers(**{"Content-Type": "application/json"}),
                    )
                    self.assertEqual(cancel2.status_code, 200, cancel2.text)
                    final2 = wait_chat_read(
                        client,
                        fixture,
                        rid2,
                        lambda v: v["terminal"] and v["reply_finished"],
                        timeout=8.0,
                    )
                    self.assertEqual(final2["state"], "cancelled")
                    self.assertEqual(final2["generation_state"], "cancelled")
                    self.assertEqual(final2["delivery_status"], "cancelled")
                    self.assertFalse(final2["delivery_complete"])
                    wait_until(
                        lambda: len(ledger_entries(fixture.ledger_path)) == 2,
                        timeout=4.0,
                        label="fresh handshake ledger",
                    )
                    fresh_record = ledger_entries(fixture.ledger_path)[1]
                    self.assertTrue(fresh_record["spawned"])
                    self.assertEqual(fresh_record["gen_count"], 0)
                    self.assertTrue(fresh_record["reaped"])
                    self.assertEqual(fake_iq_processes(), [])
                finally:
                    client.close()


class BindingCancelGuardRegressionTests(unittest.TestCase):
    def test_expected_binding_headers_and_journal_replacement_fail_closed(self) -> None:
        with temp_workdir("q166-fox-guard-run-") as td:
            a_dir = td / "a"
            b_dir = td / "b"
            a_dir.mkdir()
            b_dir.mkdir()
            binding_a: dict[str, Any] | None = None
            rid_a = ""
            port = 0
            with start_chat_fixture(a_dir, iq_fake_mode="normal") as fixture_a:
                port = fixture_a.port
                client, csrf = _session_client(fixture_a)
                try:
                    payload = chat_payload("guard a", max_tokens=2)
                    arm = _arm_session(client, fixture_a, csrf, "guard-a", payload)
                    self.assertEqual(arm.status_code, 200, arm.text)
                    start = _start_typed(
                        client, fixture_a, "guard-a", arm.json()["arm_handle"], payload
                    )
                    self.assertEqual(start.status_code, 202, start.text)
                    rid_a = start.json()["binding"]["run_id"]
                    final = wait_chat_read(
                        client,
                        fixture_a,
                        rid_a,
                        lambda v: v["complete"],
                        timeout=8.0,
                    )
                    binding_a = final["binding"]
                    self.assertEqual(final["state"], "succeeded")
                finally:
                    client.close()
            self.assertIsNotNone(binding_a)
            self.assertEqual(rid_a, "run_000000000001")
            binding_a = binding_a or {}

            # Second fresh journal on the same loopback port reuses run_000000000001
            # with a different chat ID, generation and profile digest.
            with start_chat_fixture(
                b_dir,
                port=port,
                iq_fake_mode="barrier_pre",
                profile_generation="other-gen",
            ) as fixture_b:
                client, csrf = _session_client(fixture_b)
                try:
                    payload_b = chat_payload("guard b", max_tokens=2)
                    arm_b = issue_arm_http(
                        client,
                        fixture_b,
                        "guard-b",
                        payload_b,
                        arm_overrides={"profile_generation": "other-gen"},
                    )
                    self.assertEqual(arm_b.status_code, 200, arm_b.text)
                    start_b = _start_typed(
                        client,
                        fixture_b,
                        "guard-b",
                        arm_b.json()["arm_handle"],
                        payload_b,
                    )
                    self.assertEqual(start_b.status_code, 202, start_b.text)
                    binding_b = start_b.json()["binding"]
                    rid_b = binding_b["run_id"]
                    self.assertEqual(rid_b, rid_a)
                    self.assertNotEqual(
                        binding_b["chat_completion_id"], binding_a["chat_completion_id"]
                    )
                    self.assertNotEqual(
                        binding_b["profile_generation"], binding_a["profile_generation"]
                    )
                    self.assertNotEqual(
                        binding_b["profile_sha256"], binding_a["profile_sha256"]
                    )
                    wait_until(
                        lambda: client.get(
                            fixture_b.base_url + f"/runs/{rid_b}",
                            headers=fixture_b.headers(),
                        ).json()["state"]
                        == "running",
                        timeout=4.0,
                        label="B running",
                    )
                    # Stale expected binding from journal A must not cancel B and
                    # must not consume the request id for idempotency.
                    stale = post_json(
                        client,
                        fixture_b.base_url + f"/runs/{rid_b}/cancel",
                        {"request_id": "stale-cancel"},
                        headers=fixture_b.headers(**_expected_headers(binding_a)),
                    )
                    self.assertEqual(stale.status_code, 409, stale.text)
                    self.assertEqual(
                        stale.json()["error"]["code"], "binding_mismatch"
                    )
                    snap_b = client.get(
                        fixture_b.base_url + f"/runs/{rid_b}",
                        headers=fixture_b.headers(),
                    ).json()
                    self.assertEqual(snap_b["state"], "running")
                    self.assertFalse(snap_b["terminal"])
                    # Only the current B fixture child exists; stale cancel
                    # neither spawned nor cancelled an additional run.
                    self.assertEqual(len(fake_iq_processes()), 1)
                    # Wrong generation/chat ID combinations also fail closed.
                    for override in (
                        {"X-Q4SM-Expected-Chat-Id": "chatcmpl-wrong"},
                        {"X-Q4SM-Expected-Profile-Generation": "gen-wrong"},
                        {"X-Q4SM-Expected-Profile-Sha256": "0" * 64},
                    ):
                        wrong = post_json(
                            client,
                            fixture_b.base_url + f"/runs/{rid_b}/cancel",
                            {"request_id": "stale-cancel"},
                            headers=fixture_b.headers(
                                **{**_expected_headers(binding_b), **override}
                            ),
                        )
                        self.assertEqual(wrong.status_code, 409, wrong.text)
                        self.assertEqual(
                            wrong.json()["error"]["code"], "binding_mismatch"
                        )
                    still_b = client.get(
                        fixture_b.base_url + f"/runs/{rid_b}",
                        headers=fixture_b.headers(),
                    ).json()
                    self.assertEqual(still_b["state"], "running")
                    self.assertFalse(still_b["terminal"])

                    # Same request id now succeeds with the exact current binding.
                    ok = post_json(
                        client,
                        fixture_b.base_url + f"/runs/{rid_b}/cancel",
                        {"request_id": "stale-cancel"},
                        headers=fixture_b.headers(**_expected_headers(binding_b)),
                    )
                    self.assertEqual(ok.status_code, 200, ok.text)
                    self.assertIn(ok.json()["state"], ("cancelling", "cancelled"))
                    final_b = wait_chat_read(
                        client,
                        fixture_b,
                        rid_b,
                        lambda v: v["terminal"],
                        timeout=8.0,
                    )
                    self.assertEqual(final_b["state"], "cancelled")
                    # Idempotent replay with a now-wrong expected binding fails
                    # closed; replay with the matching binding is accepted.
                    replay_wrong = post_json(
                        client,
                        fixture_b.base_url + f"/runs/{rid_b}/cancel",
                        {"request_id": "stale-cancel"},
                        headers=fixture_b.headers(
                            **{
                                **_expected_headers(binding_b),
                                "X-Q4SM-Expected-Chat-Id": "chatcmpl-wrong",
                            }
                        ),
                    )
                    self.assertEqual(replay_wrong.status_code, 409, replay_wrong.text)
                    self.assertEqual(
                        replay_wrong.json()["error"]["code"], "binding_mismatch"
                    )
                    replay_ok = post_json(
                        client,
                        fixture_b.base_url + f"/runs/{rid_b}/cancel",
                        {"request_id": "stale-cancel"},
                        headers=fixture_b.headers(**_expected_headers(binding_b)),
                    )
                    self.assertEqual(replay_ok.status_code, 200, replay_ok.text)
                    self.assertEqual(replay_ok.json()["state"], "cancelled")
                    (fixture_b.runtime_dir / "iq-test-barrier").write_text(
                        "release\n", encoding="utf-8"
                    )
                    wait_until(
                        lambda: not fake_iq_processes(),
                        timeout=4.0,
                        label="B child reaped",
                    )
                finally:
                    client.close()


class BusyForeignOmissionRegressionTests(unittest.TestCase):
    def _secondary_runtime_view(self, root: Path, fixture: Any) -> Path:
        view = root / "secondary-runtime"
        view.mkdir(mode=0o700)
        os.chmod(view, 0o700)
        for name, data in (
            ("endpoint.json", (fixture.runtime_dir / "endpoint.json").read_text(encoding="utf-8")),
            ("operator-capability", fixture.secondary_capability + "\n"),
            ("chat-token", fixture.secondary_chat_token + "\n"),
        ):
            path = view / name
            path.write_text(data, encoding="utf-8")
            os.chmod(path, 0o600)
        return view

    def test_foreign_busy_omits_active_run_id_across_http_cli_and_mcp(self) -> None:
        with temp_workdir("q166-fox-busy-") as td:
            with start_chat_fixture(td, iq_fake_mode="barrier_pre") as fixture:
                client, csrf = _session_client(fixture)
                try:
                    occupant = post_json(
                        client,
                        fixture.base_url + "/runs",
                        {
                            "request_id": "busy-occupant",
                            "source": {
                                "kind": "engine",
                                "engine": "iq_stdio",
                                "input_ids": [101, 102, 103],
                                "max_new_tokens": 2,
                            },
                            "preset": "raw_ids_v1",
                        },
                        headers=fixture.headers(**{"Content-Type": "application/json"}),
                    )
                    self.assertEqual(occupant.status_code, 202, occupant.text)
                    rid = occupant.json()["run_id"]
                    wait_until(
                        lambda: client.get(
                            fixture.base_url + f"/runs/{rid}", headers=fixture.headers()
                        ).json()["state"]
                        == "running",
                        timeout=4.0,
                        label="occupant running",
                    )
                    # Same-owner busy may still include its own active ID.
                    own_busy = post_json(
                        client,
                        fixture.base_url + "/runs",
                        {
                            "request_id": "busy-own",
                            "source": {
                                "kind": "simulated",
                                "adapter": "simulator",
                                "version": "1.0.0",
                            },
                            "preset": "sim_two_token_v1",
                        },
                        headers=fixture.headers(**{"Content-Type": "application/json"}),
                    )
                    self.assertEqual(own_busy.status_code, 409)
                    self.assertEqual(
                        own_busy.json()["error"]["details"].get("active_run_id"), rid
                    )

                    foreign_cap = fixture.headers(
                        capability=fixture.secondary_capability,
                        **{"Content-Type": "application/json"},
                    )
                    generic = post_json(
                        client,
                        fixture.base_url + "/runs",
                        {
                            "request_id": "busy-foreign-generic",
                            "source": {
                                "kind": "simulated",
                                "adapter": "simulator",
                                "version": "1.0.0",
                            },
                            "preset": "sim_two_token_v1",
                        },
                        headers=foreign_cap,
                    )
                    self.assertEqual(generic.status_code, 409, generic.text)
                    self.assertEqual(generic.json()["error"]["code"], "busy")
                    self.assertNotIn(
                        "active_run_id", generic.json()["error"]["details"]
                    )
                    self.assertNotIn(rid, generic.text)

                    payload = chat_payload("busy foreign chat", max_tokens=2)
                    arm = issue_arm_http(
                        client,
                        fixture,
                        "busy-foreign-chat",
                        payload,
                        capability=fixture.secondary_capability,
                    )
                    self.assertEqual(arm.status_code, 200, arm.text)
                    typed = _start_typed(
                        client,
                        fixture,
                        "busy-foreign-chat",
                        arm.json()["arm_handle"],
                        payload,
                        capability=fixture.secondary_capability,
                        chat_token=fixture.secondary_chat_token,
                    )
                    self.assertEqual(typed.status_code, 409, typed.text)
                    self.assertEqual(typed.json()["error"]["code"], "busy")
                    self.assertNotIn(
                        "active_run_id", typed.json()["error"]["details"]
                    )
                    self.assertNotIn(rid, typed.text)

                    # HTTP streaming chat admission with a separate arm also omits.
                    arm_stream = issue_arm_http(
                        client,
                        fixture,
                        "busy-foreign-stream",
                        payload,
                        capability=fixture.secondary_capability,
                    )
                    self.assertEqual(arm_stream.status_code, 200, arm_stream.text)
                    status, _headers, raw = _proxy_chat(
                        client,
                        fixture,
                        arm_stream.json()["arm_handle"],
                        payload,
                        chat_token=fixture.secondary_chat_token,
                    )
                    self.assertEqual(status, 409, raw[:400])
                    self.assertNotIn(rid.encode(), raw)
                    self.assertNotIn(b"active_run_id", raw)
                    self.assertIn(b"busy", raw)

                    # CLI generic + chat admission through a secondary runtime view.
                    view = self._secondary_runtime_view(td, fixture)
                    cli_generic = run_cli_offline(
                        view,
                        "start",
                        "--request-id",
                        "busy-foreign-cli-generic",
                    )
                    self.assertEqual(cli_generic.returncode, 1, cli_generic.stdout)
                    cli_generic_err = json.loads(cli_generic.stderr)
                    self.assertEqual(cli_generic_err["error"]["code"], "busy")
                    self.assertNotIn(
                        "active_run_id", cli_generic_err["error"]["details"]
                    )
                    self.assertNotIn(rid, cli_generic.stderr + cli_generic.stdout)
                    cli_arm = run_cli_offline(
                        view,
                        "chat-arm",
                        "--request-id",
                        "busy-foreign-cli-chat",
                        "--text",
                        "busy cli chat",
                        "--max-tokens",
                        "2",
                    )
                    self.assertEqual(cli_arm.returncode, 0, cli_arm.stderr)
                    cli_start = run_cli_offline(
                        view,
                        "chat-start",
                        "--request-id",
                        "busy-foreign-cli-chat",
                        "--arm-handle",
                        json.loads(cli_arm.stdout)["arm_handle"],
                        "--text",
                        "busy cli chat",
                        "--max-tokens",
                        "2",
                    )
                    self.assertEqual(cli_start.returncode, 1, cli_start.stdout)
                    cli_start_err = json.loads(cli_start.stderr)
                    self.assertEqual(cli_start_err["error"]["code"], "busy")
                    self.assertNotIn(
                        "active_run_id", cli_start_err["error"]["details"]
                    )
                    self.assertNotIn(rid, cli_start.stderr + cli_start.stdout)

                    # Actual SDK stdio MCP generic + chat admission via secondary view.
                    async def mcp_flow() -> None:
                        params = StdioServerParameters(
                            command=PYTHON,
                            args=[
                                "-B",
                                "-m",
                                "diagnostics.mcp_server",
                                "--runtime-dir",
                                str(view),
                            ],
                            cwd=str(REPO_ROOT),
                        )
                        async with stdio_client(params) as (read, write):
                            async with ClientSession(read, write) as session:
                                await session.initialize()
                                generic_args = {
                                    "request_id": "busy-foreign-mcp-generic",
                                    "source": {
                                        "kind": "simulated",
                                        "adapter": "simulator",
                                        "version": "1.0.0",
                                    },
                                    "preset": "sim_two_token_v1",
                                }
                                res_generic = await session.call_tool(
                                    "diag_v1_run_start", generic_args
                                )
                                self.assertTrue(res_generic.isError)
                                err_generic = res_generic.structuredContent["error"]
                                self.assertEqual(err_generic["code"], "busy")
                                self.assertNotIn("active_run_id", err_generic["details"])
                                self.assertNotIn(rid, json.dumps(res_generic.structuredContent))
                                arm_args = chat_arm_body(
                                    "busy-foreign-mcp-chat", payload
                                )
                                arm_res = await session.call_tool("diag_v1_chat_arm", arm_args)
                                self.assertFalse(arm_res.isError, arm_res.structuredContent)
                                start_args = chat_start_body(
                                    "busy-foreign-mcp-chat",
                                    arm_res.structuredContent["arm_handle"],
                                    payload,
                                )
                                res_start = await session.call_tool(
                                    "diag_v1_chat_start", start_args
                                )
                                self.assertTrue(res_start.isError)
                                err_start = res_start.structuredContent["error"]
                                self.assertEqual(err_start["code"], "busy")
                                self.assertNotIn("active_run_id", err_start["details"])
                                self.assertNotIn(rid, json.dumps(res_start.structuredContent))

                    anyio.run(mcp_flow)
                    # Occupant is untouched and still owned by A; release barrier/cancel.
                    self.assertEqual(
                        client.get(
                            fixture.base_url + f"/runs/{rid}", headers=fixture.headers()
                        ).json()["state"],
                        "running",
                    )
                    cancel = post_json(
                        client,
                        fixture.base_url + f"/runs/{rid}/cancel",
                        {"request_id": "busy-occupant-cancel"},
                        headers=fixture.headers(**{"Content-Type": "application/json"}),
                    )
                    self.assertEqual(cancel.status_code, 200, cancel.text)
                    (fixture.runtime_dir / "iq-test-barrier").write_text(
                        "release\n", encoding="utf-8"
                    )
                    wait_until(
                        lambda: client.get(
                            fixture.base_url + f"/runs/{rid}", headers=fixture.headers()
                        ).json()["terminal"],
                        timeout=8.0,
                        label="occupant terminal",
                    )
                    wait_until(
                        lambda: not fake_iq_processes(),
                        timeout=4.0,
                        label="occupant child reaped",
                    )
                finally:
                    client.close()


class DuplicateTypedStartDigestRegressionTests(unittest.TestCase):
    def test_duplicate_typed_start_returns_identical_immutable_fields_held_and_terminal(self) -> None:
        with temp_workdir("q166-fox-duplicate-") as td:
            with start_chat_fixture(td, iq_fake_mode="barrier_pre") as fixture:
                client, csrf = _session_client(fixture)
                try:
                    payload = chat_payload("duplicate typed", max_tokens=2)
                    arm = _arm_session(client, fixture, csrf, "dup-typed", payload)
                    self.assertEqual(arm.status_code, 200, arm.text)
                    body = chat_start_body(
                        "dup-typed", arm.json()["arm_handle"], payload
                    )
                    headers = fixture.headers(
                        **{"X-Q4SM-Chat-Authorization": f"Bearer {fixture.chat_token}"}
                    )
                    barrier = threading.Barrier(5)

                    def submit() -> httpx.Response:
                        barrier.wait(timeout=4)
                        with httpx.Client(
                            base_url=fixture.origin, trust_env=False, timeout=15
                        ) as c:
                            return post_json(
                                c, fixture.base_url + "/chat/runs", body, headers=headers
                            )

                    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
                        responses = list(pool.map(lambda _: submit(), range(5)))
                    self.assertEqual([r.status_code for r in responses], [202] * 5)
                    decoded = [r.json() for r in responses]
                    first = decoded[0]
                    rid = first["binding"]["run_id"]
                    binding = first["binding"]
                    base_run = first["run"]
                    self.assertEqual(base_run["run_id"], rid)
                    self.assertEqual(base_run["request_id"], "dup-typed")
                    self.assertEqual(len(base_run["body_sha256"]), 64)
                    for item in decoded[1:]:
                        self.assertEqual(item["binding"], binding)
                        self.assertEqual(
                            {k: v for k, v in item["run"].items() if k != "state"},
                            {k: v for k, v in base_run.items() if k != "state"},
                        )
                    wait_until(
                        lambda: client.get(
                            fixture.base_url + f"/runs/{rid}", headers=fixture.headers()
                        ).json()["state"]
                        == "running",
                        timeout=4.0,
                        label="duplicate run held running",
                    )
                    self.assertEqual(len(fake_iq_processes()), 1)
                    # While held, a later duplicate preserves all immutable fields
                    # (state may change while held).
                    held = post_json(
                        client, fixture.base_url + "/chat/runs", body, headers=headers
                    )
                    self.assertEqual(held.status_code, 202, held.text)
                    held_data = held.json()
                    self.assertEqual(held_data["binding"], binding)
                    self.assertEqual(held_data["run"]["run_id"], rid)
                    self.assertEqual(held_data["run"]["request_id"], "dup-typed")
                    self.assertEqual(
                        held_data["run"]["body_sha256"], base_run["body_sha256"]
                    )
                    (fixture.runtime_dir / "iq-test-barrier").write_text(
                        "release\n", encoding="utf-8"
                    )
                    final = wait_chat_read(
                        client, fixture, rid, lambda v: v["complete"], timeout=8.0
                    )
                    self.assertEqual(final["state"], "succeeded")
                    self.assertEqual(final["delivery_status"], "complete")
                    # After terminal, the duplicate still returns the original
                    # immutable identity including body_sha256 while state changes.
                    after = post_json(
                        client, fixture.base_url + "/chat/runs", body, headers=headers
                    )
                    self.assertEqual(after.status_code, 202, after.text)
                    after_data = after.json()
                    self.assertEqual(after_data["binding"], binding)
                    self.assertEqual(after_data["run"]["run_id"], rid)
                    self.assertEqual(after_data["run"]["request_id"], "dup-typed")
                    self.assertEqual(
                        after_data["run"]["body_sha256"], base_run["body_sha256"]
                    )
                    self.assertEqual(after_data["run"]["state"], "succeeded")
                    self.assertEqual(
                        {k: v for k, v in after_data["run"].items() if k != "state"},
                        {k: v for k, v in base_run.items() if k != "state"},
                    )
                    ledger = ledger_entries(fixture.ledger_path)
                    self.assertEqual(len(ledger), 1)
                    self.assertEqual(ledger[0]["gen_count"], 1)
                    self.assertTrue(ledger[0]["reaped"])
                    self.assertEqual(fake_iq_processes(), [])
                finally:
                    client.close()



class ReadyDeadlineJournalContentionRegressionTests(unittest.TestCase):
    def _run_ready_mode(self, mode: str) -> None:
        with temp_workdir(f"q166-ready-{mode}-") as td:
            runtime = td / "runtime"
            runtime.mkdir(mode=0o700)
            store = JournalStore(runtime)
            profile = offline_fake_iq_profile(mode="normal")
            manager = RunManager(store, iq_profile=profile)
            service = ChatBindingService(
                store,
                manager,
                profile,
                deadline_ms=500,
                worker_ledger_path=runtime / "ledger.jsonl",
            )
            data = chat_payload(f"ready gate {mode}", max_tokens=2)
            arm = service.issue_arm(
                "operator",
                m.ChatArmRequest.model_validate(
                    chat_arm_body(f"fox-ready-{mode}", data)
                ),
            )
            orig_next = IqStdioTransport.next_message
            orig_send = IqStdioTransport.send_line
            ready = threading.Event()
            release = threading.Event()
            gen_offsets: list[float] = []
            handle_box: dict[str, Any] = {}

            def observe_ready(self: Any, *args: Any, **kwargs: Any) -> Any:
                msg = orig_next(self, *args, **kwargs)
                if isinstance(msg, ReadyMessage):
                    ready.set()
                    assert release.wait(3)
                return msg

            def trace_send(self: Any, line: str, *args: Any, **kwargs: Any) -> Any:
                if line.startswith("GEN "):
                    handle = handle_box.get("handle")
                    if handle is not None:
                        gen_offsets.append(
                            round((time.monotonic() - handle.deadline_monotonic) * 1000, 2)
                        )
                return orig_send(self, line, *args, **kwargs)

            try:
                with patch.object(IqStdioTransport, "next_message", observe_ready), patch.object(
                    IqStdioTransport, "send_line", trace_send
                ):
                    started = service.start_typed_chat(
                        "operator",
                        m.ChatStartRequest.model_validate(
                            chat_start_body(
                                f"fox-ready-{mode}", arm.arm_handle, data
                            )
                        ),
                    )
                    rid = started.binding.run_id
                    handle = manager._workers[rid]
                    handle_box["handle"] = handle
                    self.assertTrue(ready.wait(2.0), "child READY before deadline")
                    self.assertLessEqual(
                        handle.deadline_monotonic - time.monotonic(), 0.8
                    )
                    if mode == "normal":
                        release.set()
                    elif mode == "cancel":
                        ack = manager.cancel_run(
                            m.RunCancelRequest(
                                run_id=rid, request_id="ready-cancel"
                            ),
                            principal="operator",
                        )
                        self.assertEqual(ack.state, "cancelling")
                        release.set()
                    elif mode == "late-ready":
                        time.sleep(
                            max(0.0, handle.deadline_monotonic - time.monotonic())
                            + 0.18
                        )
                        release.set()
                    elif mode == "lock":
                        # Competing actual journal lock holder delays the
                        # snapshot until 180 ms past the original deadline.
                        with store._lock:
                            release.set()
                            time.sleep(
                                max(0.0, handle.deadline_monotonic - time.monotonic())
                                + 0.18
                            )
                    else:
                        raise AssertionError(f"unknown ready mode {mode}")
                    handle.join(timeout=4.0)
                    wait_until(
                        lambda: bool(ledger_entries(runtime / "ledger.jsonl")),
                        timeout=4.0,
                        label=f"{mode} ledger",
                    )
                    record = ledger_entries(runtime / "ledger.jsonl")[0]
                    snapshot = store.get_snapshot(rid)
                    events = store.get_events(
                        m.EventsReadRequest(
                            run_id=rid, after="0", limit=64, wait_ms=0
                        )
                    ).model_dump(mode="json")
                    terminals = _terminal_events(events)
                    self.assertEqual(len(terminals), 1, mode)
                    result = store.get_result(rid)
                    self.assertTrue(record["reaped"], mode)
                    self.assertTrue(record["spawned"], mode)
                    self.assertEqual(fake_iq_processes(), [], mode)
                    if mode == "normal":
                        self.assertEqual(snapshot.state, "succeeded")
                        self.assertEqual(record["gen_count"], 1)
                        self.assertEqual(terminals[0]["payload"]["state"], "succeeded")
                        self.assertEqual(result.result.output_ids, [201, 202])  # type: ignore[union-attr]
                    else:
                        expected_state = (
                            "cancelled" if mode == "cancel" else "timed_out"
                        )
                        self.assertEqual(snapshot.state, expected_state, mode)
                        self.assertEqual(gen_offsets, [], mode)
                        self.assertEqual(record["gen_count"], 0, mode)
                        self.assertFalse(
                            any(
                                line.startswith("GEN ")
                                for line in record["sent_lines"]
                            ),
                            mode,
                        )
                        self.assertEqual(
                            terminals[0]["payload"]["state"], expected_state, mode
                        )
                        self.assertEqual(result.result.output_ids, [])  # type: ignore[union-attr]
                if mode == "lock":
                    # Slot is reusable: fresh admission after timed_out runs normal.
                    fresh_data = chat_payload("fresh after lock", max_tokens=2)
                    arm2 = service.issue_arm(
                        "operator",
                        m.ChatArmRequest.model_validate(
                            chat_arm_body("fox-ready-fresh", fresh_data)
                        ),
                    )
                    fresh = service.start_typed_chat(
                        "operator",
                        m.ChatStartRequest.model_validate(
                            chat_start_body(
                                "fox-ready-fresh", arm2.arm_handle, fresh_data
                            )
                        ),
                    )
                    fresh_rid = fresh.binding.run_id
                    self.assertNotEqual(fresh_rid, rid)
                    fresh_snap = wait_until(
                        lambda: (
                            lambda snap: snap if snap.terminal else None
                        )(store.get_snapshot(fresh_rid)),
                        timeout=4.0,
                        label="fresh admission terminal",
                    )
                    self.assertEqual(fresh_snap.state, "succeeded")
                    fresh_result = store.get_result(fresh_rid)
                    self.assertEqual(fresh_result.result.output_ids, [201, 202])  # type: ignore[union-attr]
                    wait_until(
                        lambda: len(ledger_entries(runtime / "ledger.jsonl")) >= 2,
                        timeout=4.0,
                        label="fresh ledger",
                    )
                    fresh_record = ledger_entries(runtime / "ledger.jsonl")[1]
                    self.assertEqual(fresh_record["gen_count"], 1)
                    self.assertTrue(fresh_record["reaped"])
                    self.assertEqual(fake_iq_processes(), [])
            finally:
                release.set()
                manager.shutdown()
                service.shutdown()
                store.close()
            self.assertEqual(fake_iq_processes(), [])

    def test_ready_deadline_contention_two_trials_zero_gen_reap_and_fresh_admission(self) -> None:
        for trial in range(2):
            with self.subTest(trial=trial):
                self._run_ready_mode("lock")

    def test_ready_controls_normal_cancel_and_late_ready(self) -> None:
        for mode in ("normal", "cancel", "late-ready"):
            with self.subTest(mode=mode):
                self._run_ready_mode(mode)


class ReadyShutdownJournalContentionRegressionTests(unittest.TestCase):
    def _run_shutdown(self, phase: str) -> None:
        with temp_workdir(f"q166-ready-shutdown-{phase}-") as td:
            runtime = td / "runtime"
            runtime.mkdir(mode=0o700)
            store = JournalStore(runtime)
            profile = offline_fake_iq_profile(mode="normal")
            manager = RunManager(store, iq_profile=profile)
            service = ChatBindingService(
                store,
                manager,
                profile,
                deadline_ms=4000,
                worker_ledger_path=runtime / "ledger.jsonl",
            )
            data = chat_payload("fixture")
            arm = service.issue_arm(
                "operator",
                m.ChatArmRequest.model_validate(chat_arm_body("fox-stop", data)),
            )
            ready = threading.Event()
            resume = threading.Event()
            reading = threading.Event()
            orig_next = IqStdioTransport.next_message
            orig_send = IqStdioTransport.send_line
            orig_get = store.get_snapshot
            history: list[tuple[int, str]] = []
            gen_lines: list[str] = []

            def record(note: str) -> None:
                history.append((time.monotonic_ns(), note))

            def gate_ready(self: Any, *args: Any, **kwargs: Any) -> Any:
                msg = orig_next(self, *args, **kwargs)
                if isinstance(msg, ReadyMessage):
                    record("READY")
                    ready.set()
                    assert resume.wait(3)
                return msg

            def observe_get(*args: Any, **kwargs: Any) -> Any:
                if ready.is_set() and not reading.is_set():
                    record("snapshot-enter")
                    reading.set()
                return orig_get(*args, **kwargs)

            def observe_send(self: Any, line: str, *args: Any, **kwargs: Any) -> Any:
                if line.startswith("GEN "):
                    gen_lines.append(line)
                    record("GEN stop_event=" + str(manager.stop_event.is_set()))
                return orig_send(self, line, *args, **kwargs)

            stop_thread = threading.Thread(
                target=manager.shutdown, name="q166-test-shutdown", daemon=True
            )
            try:
                with patch.object(IqStdioTransport, "next_message", gate_ready), patch.object(
                    IqStdioTransport, "send_line", observe_send
                ), patch.object(store, "get_snapshot", observe_get):
                    started = service.start_typed_chat(
                        "operator",
                        m.ChatStartRequest.model_validate(
                            chat_start_body("fox-stop", arm.arm_handle, data)
                        ),
                    )
                    rid = started.binding.run_id
                    handle = manager._workers[rid]
                    self.assertTrue(ready.wait(2.0), "child READY")
                    self.assertGreater(
                        handle.deadline_monotonic - time.monotonic(), 2.0
                    )
                    if phase == "before":
                        stop_thread.start()
                        self.assertTrue(manager.stop_event.wait(1.0))
                        record("shutdown-signalled")
                        resume.set()
                    else:
                        with store._lock:
                            resume.set()
                            self.assertTrue(reading.wait(1.0), "snapshot-enter")
                            stop_thread.start()
                            self.assertTrue(manager.stop_event.wait(1.0))
                            record("shutdown-signalled")
                            record("releasing-snapshot-lock")
                    stop_thread.join(timeout=3.0)
                    self.assertFalse(stop_thread.is_alive(), "shutdown completed")
                    handle.join(timeout=4.0)
                    wait_until(
                        lambda: bool(ledger_entries(runtime / "ledger.jsonl")),
                        timeout=4.0,
                        label="shutdown ledger",
                    )
                    record_entry = ledger_entries(runtime / "ledger.jsonl")[0]
                    snap = store.get_snapshot(rid)
                    events = store.get_events(
                        m.EventsReadRequest(
                            run_id=rid, after="0", limit=64, wait_ms=0
                        )
                    ).model_dump(mode="json")
                    self.assertEqual(gen_lines, [], phase)
                    self.assertFalse(
                        (runtime / "iq-gen-acked").is_file(),
                        "child must not acknowledge GEN on shutdown",
                    )
                    self.assertEqual(record_entry["gen_count"], 0, phase)
                    self.assertFalse(
                        any(
                            line.startswith("GEN ")
                            for line in record_entry["sent_lines"]
                        ),
                        phase,
                    )
                    self.assertTrue(record_entry["reaped"], phase)
                    self.assertIsNotNone(record_entry["pid"], phase)
                    self.assertEqual(record_entry["wire_emitted_ids"], [], phase)
                    self.assertFalse(
                        any(
                            line.startswith("T ")
                            for line in record_entry["received_lines"]
                        ),
                        phase,
                    )
                    # Unfinished-on-shutdown: no terminal event committed; run
                    # remains running for restart recovery -> interrupted.
                    self.assertFalse(snap.terminal, phase)
                    self.assertEqual(snap.state, "running", phase)
                    self.assertEqual(_terminal_events(events), [], phase)
                    if phase == "during":
                        notes = [note for _, note in history]
                        self.assertIn("snapshot-enter", notes)
                        self.assertLess(
                            notes.index("snapshot-enter"),
                            notes.index("shutdown-signalled"),
                        )
                    interrupted = store.recover_interrupted()
                    self.assertIn(rid, interrupted, phase)
                    recovered = store.get_snapshot(rid)
                    self.assertTrue(recovered.terminal, phase)
                    self.assertEqual(recovered.state, "interrupted", phase)
                    result = store.get_result(rid)
                    self.assertEqual(result.result.state, "interrupted")  # type: ignore[union-attr]
                    self.assertEqual(result.result.output_ids, [])  # type: ignore[union-attr]
                    self.assertEqual(fake_iq_processes(), [], phase)
            finally:
                resume.set()
                if stop_thread.is_alive():
                    stop_thread.join(timeout=3.0)
                manager.shutdown()
                service.shutdown()
                store.close()
            self.assertEqual(fake_iq_processes(), [])

    def test_ready_shutdown_before_and_during_journal_contention_zero_gen_reap_recoverable(self) -> None:
        for phase in ("before", "during", "during", "during"):
            with self.subTest(phase=phase):
                self._run_shutdown(phase)

if __name__ == "__main__":
    unittest.main()
