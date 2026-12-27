"""Q4SM-166 offline bound chat invocation acceptance tests.

Every test uses the real public ASGI fixture origin, the actual tools/serve.py
streaming serializer through an internal loopback server with an injected
ChatBindingService seam, the real diagnostics app/journal and, where noted, the
actual stdio MCP SDK and CLI.  No model, GPU, real engine or external network is
used.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import threading
import time
import unittest
from pathlib import Path
from typing import Any

import anyio
import httpx
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from diagnostics import models as m
from diagnostics.adapters.iq_stdio.profile import offline_fake_iq_profile
from diagnostics.chat import ChatBindingService, ChatFixtureContext
from diagnostics.errors import ServiceError
from diagnostics.jsonutil import canonical_json_bytes, canonical_json_dumps
from diagnostics.registry import schema_digest
from diagnostics.simulator import RunManager
from diagnostics.store import JournalStore
from diagnostics.tests.q166.support import (
    RunningChatFixture,
    chat_arm_body,
    chat_payload,
    chat_start_body,
    issue_arm_http,
    ledger_entries,
    open_diag_session,
    parse_sse_objects,
    payload_digest,
    post_json,
    start_chat_fixture,
    wait_chat_read,
)
from diagnostics.tests.slice.support import (
    PYTHON,
    REPO_ROOT,
    canonical_digest,
    fake_iq_processes,
    http_client,
    run_cli,
    temp_workdir,
    wait_until,
)
from tools import serve


def mcp_params(fixture: RunningChatFixture) -> StdioServerParameters:
    return StdioServerParameters(
        command=PYTHON,
        args=["-B", "-m", "diagnostics.mcp_server", "--runtime-dir", str(fixture.runtime_dir)],
        cwd=str(REPO_ROOT),
    )


def _session_client(fixture: RunningChatFixture) -> tuple[httpx.Client, str]:
    client = httpx.Client(base_url=fixture.origin, trust_env=False, timeout=15.0)
    csrf = open_diag_session(client, fixture)
    return client, csrf


def _arm_session(
    client: httpx.Client,
    fixture: RunningChatFixture,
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


def _start_session(
    client: httpx.Client,
    fixture: RunningChatFixture,
    csrf: str,
    request_id: str,
    arm_handle: str,
    payload: dict[str, Any],
    *,
    chat_token: str | None = None,
) -> httpx.Response:
    headers = {
        "Origin": fixture.origin,
        "X-Q4SM-CSRF": csrf,
        "X-Q4SM-Chat-Authorization": f"Bearer {chat_token or fixture.chat_token}",
    }
    return post_json(
        client,
        fixture.base_url + "/chat/runs",
        chat_start_body(request_id, arm_handle, payload),
        headers=headers,
    )


def _proxy_chat(
    client: httpx.Client,
    fixture: RunningChatFixture,
    arm_handle: str,
    payload: dict[str, Any],
    *,
    chat_token: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    headers = {
        **fixture.chat_headers(chat_token),
        "Content-Type": "application/json",
        "X-Q4SM-Chat-Arm": arm_handle,
        **(extra_headers or {}),
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    with client.stream("POST", "/v1/chat/completions", headers=headers, content=raw) as response:
        body = b"".join(response.iter_bytes())
        hdrs = {k.lower(): v for k, v in response.headers.items()}
        return response.status_code, hdrs, body


def _arm_and_stream(
    client: httpx.Client,
    fixture: RunningChatFixture,
    csrf: str,
    request_id: str,
    payload: dict[str, Any],
) -> tuple[str, str, bytes]:
    arm = _arm_session(client, fixture, csrf, request_id, payload)
    if arm.status_code != 200:
        raise AssertionError(f"arm failed {arm.status_code}: {arm.text}")
    arm_handle = arm.json()["arm_handle"]
    status, headers, body = _proxy_chat(client, fixture, arm_handle, payload)
    if status != 200:
        raise AssertionError(f"chat failed {status}: {body[:400]!r}")
    return headers["x-q4sm-run-id"], headers["x-q4sm-chat-id"], body


def _wait_terminal(client: httpx.Client, fixture: RunningChatFixture, run_id: str, timeout: float = 10.0) -> dict[str, Any]:
    def terminal() -> dict[str, Any] | None:
        r = client.get(fixture.base_url + f"/runs/{run_id}", headers=fixture.headers())
        if r.status_code != 200:
            return None
        data = r.json()
        return data if data.get("terminal") else None

    return wait_until(terminal, timeout=timeout, label=f"run {run_id} terminal")


def _events(client: httpx.Client, fixture: RunningChatFixture, run_id: str, **params: Any) -> dict[str, Any]:
    r = client.get(fixture.base_url + f"/runs/{run_id}/events", headers=fixture.headers(), params=params)
    if r.status_code != 200:
        raise AssertionError(f"events failed {r.status_code}: {r.text}")
    return r.json()


def _chat_read(client: httpx.Client, fixture: RunningChatFixture, run_id: str, **params: Any) -> dict[str, Any]:
    r = client.get(fixture.base_url + f"/chat/runs/{run_id}", headers=fixture.headers(), params=params)
    if r.status_code != 200:
        raise AssertionError(f"chat read failed {r.status_code}: {r.text}")
    return r.json()


class ProtocolAuthAndScopeTests(unittest.TestCase):
    def test_capabilities_and_arm_auth_origin_csrf_and_redaction(self) -> None:
        with temp_workdir("q166-auth-") as td:
            with start_chat_fixture(td) as fixture:
                client, csrf = _session_client(fixture)
                try:
                    # Health advertises fixture identity without any credential.
                    health = client.get(fixture.origin + "/health")
                    self.assertEqual(health.status_code, 200)
                    fx = health.json()["chat_fixture"]
                    self.assertEqual(fx["profile_id"], m.CHAT_PROFILE_ID)
                    self.assertEqual(fx["profile_generation"], m.CHAT_PROFILE_GENERATION)
                    self.assertEqual(fx["capture_preset"], m.CHAT_CAPTURE_PRESET)
                    self.assertEqual(fx["input_ids"], [101, 102, 103])
                    self.assertEqual(fx["max_input_ids"], 16)
                    self.assertEqual(fx["max_output_ids"], 8)
                    self.assertEqual(fx["deadline_ms"], 30000)
                    self.assertTrue(fx["muse_unavailable"])

                    caps = client.get(fixture.base_url + "/capabilities", headers=fixture.headers())
                    self.assertEqual(caps.status_code, 200)
                    cap_data = caps.json()
                    self.assertEqual(cap_data["schema_digest"], schema_digest())
                    self.assertEqual(
                        [op["name"] for op in cap_data["operations"]],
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
                    adapters = {a["adapter"]: a for a in cap_data["adapters"]}
                    self.assertTrue(adapters[m.CHAT_PROFILE_ID]["available"])
                    self.assertIn("profile_sha256=", adapters[m.CHAT_PROFILE_ID]["reason"])
                    self.assertIn("max_input_ids=16", adapters[m.CHAT_PROFILE_ID]["reason"])
                    self.assertIn("max_output_ids=8", adapters[m.CHAT_PROFILE_ID]["reason"])
                    self.assertIn("deadline_ms=30000", adapters[m.CHAT_PROFILE_ID]["reason"])
                    self.assertFalse(adapters["muse_glimmer_1_5"]["available"])
                    self.assertIn("muse_chat", {f["feature"] for f in cap_data["unavailable_features"]})

                    payload = chat_payload("Scope prompt secret-marker-xyz")
                    body = chat_arm_body("arm-auth-1", payload)
                    # Missing auth, chat token alone, foreign origin, missing/wrong CSRF.
                    with httpx.Client(base_url=fixture.origin, trust_env=False, timeout=5.0) as unauth:
                        missing = post_json(unauth, fixture.base_url + "/chat/arms", body)
                        self.assertEqual(missing.status_code, 401)
                        self.assertEqual(missing.json()["error"]["code"], "unauthenticated")
                    with httpx.Client(base_url=fixture.origin, trust_env=False, timeout=5.0) as unauth:
                        chat_only = post_json(
                            unauth,
                            fixture.base_url + "/chat/arms",
                            body,
                            headers={"Authorization": f"Bearer {fixture.chat_token}"},
                        )
                        self.assertEqual(chat_only.status_code, 401)
                    foreign_origin = post_json(
                        client,
                        fixture.base_url + "/chat/arms",
                        body,
                        headers={"Origin": "http://evil.example", "X-Q4SM-CSRF": csrf},
                    )
                    self.assertEqual(foreign_origin.status_code, 403)
                    self.assertEqual(foreign_origin.json()["error"]["code"], "forbidden_origin")
                    no_csrf = post_json(client, fixture.base_url + "/chat/arms", body, headers={"Origin": fixture.origin})
                    self.assertEqual(no_csrf.status_code, 403)
                    self.assertEqual(no_csrf.json()["error"]["code"], "csrf_invalid")
                    wrong_csrf = post_json(
                        client,
                        fixture.base_url + "/chat/arms",
                        body,
                        headers={"Origin": fixture.origin, "X-Q4SM-CSRF": "wrong"},
                    )
                    self.assertEqual(wrong_csrf.status_code, 403)
                    self.assertEqual(wrong_csrf.json()["error"]["code"], "csrf_invalid")
                    # Strict unknown field / wrong digest / profile generation / preset rejection.
                    bad_extra = post_json(
                        client,
                        fixture.base_url + "/chat/arms",
                        {**body, "extra": 1},
                        headers={"Origin": fixture.origin, "X-Q4SM-CSRF": csrf},
                    )
                    self.assertEqual(bad_extra.status_code, 400)
                    self.assertEqual(bad_extra.json()["error"]["code"], "invalid_request")
                    for overrides, expected_code in (
                        ({"profile_id": "unknown_profile"}, "profile_mismatch"),
                        ({"profile_generation": "stale-gen"}, "profile_generation_mismatch"),
                        ({"capture_preset": "unknown_preset"}, "capture_preset_mismatch"),
                    ):
                        bad = _arm_session(client, fixture, csrf, "arm-auth-bad", payload, **overrides)
                        self.assertEqual(bad.status_code, 409)
                        self.assertEqual(bad.json()["error"]["code"], expected_code)

                    # Valid arm; one outstanding per principal.
                    arm = _arm_session(client, fixture, csrf, "arm-auth-1", payload)
                    self.assertEqual(arm.status_code, 200)
                    arm_data = arm.json()
                    self.assertEqual(arm_data["profile_id"], m.CHAT_PROFILE_ID)
                    self.assertEqual(arm_data["profile_generation"], m.CHAT_PROFILE_GENERATION)
                    self.assertEqual(arm_data["capture_preset"], m.CHAT_CAPTURE_PRESET)
                    self.assertEqual(arm_data["payload_sha256"], payload_digest(payload))
                    self.assertEqual(arm_data["limits"]["max_input_ids"], 16)
                    self.assertEqual(arm_data["limits"]["max_output_ids"], 8)
                    self.assertEqual(arm_data["limits"]["deadline_ms"], 30000)
                    self.assertEqual(arm_data["limits"]["arm_ttl_ms"], 30000)
                    second = _arm_session(client, fixture, csrf, "arm-auth-2", payload)
                    self.assertEqual(second.status_code, 409)
                    self.assertEqual(second.json()["error"]["code"], "arm_outstanding")

                    # No prompt, credential, arm handle or grant in request log/ledger/journal bytes.
                    request_log = fixture.request_log.read_text(encoding="utf-8")
                    self.assertNotIn("Scope prompt secret-marker-xyz", request_log)
                    self.assertNotIn(fixture.chat_token, request_log)
                    self.assertNotIn(arm_data["arm_handle"], request_log)
                    self.assertNotIn("csrf", request_log.lower().replace("csrf_present", ""))
                    self.assertEqual(ledger_entries(fixture.ledger_path), [])
                    db_bytes = (fixture.runtime_dir / "journal.sqlite3").read_bytes()
                    self.assertNotIn(b"Scope prompt secret-marker-xyz", db_bytes)
                    self.assertEqual(fake_iq_processes(), [])
                finally:
                    client.close()

    def test_separate_chat_credential_principal_scoping_and_second_identity_isolation(self) -> None:
        with temp_workdir("q166-scope-") as td:
            with start_chat_fixture(td, iq_fake_mode="barrier") as fixture:
                client, csrf = _session_client(fixture)
                try:
                    payload = chat_payload("Operator private prompt marker")
                    arm = _arm_session(client, fixture, csrf, "scope-op-1", payload)
                    self.assertEqual(arm.status_code, 200)
                    arm_handle = arm.json()["arm_handle"]
                    start_body = chat_start_body("scope-op-1", arm_handle, payload)

                    # Diagnostic capture permission alone is not a chat invocation credential.
                    no_chat = post_json(
                        client,
                        fixture.base_url + "/chat/runs",
                        start_body,
                        headers={
                            "X-Q4SM-Diag-Capability": fixture.capability,
                            "Origin": fixture.origin,
                            "X-Q4SM-CSRF": csrf,
                        },
                    )
                    self.assertEqual(no_chat.status_code, 401)
                    self.assertEqual(no_chat.json()["error"]["code"], "chat_auth_required")
                    diag_as_chat = post_json(
                        client,
                        fixture.base_url + "/chat/runs",
                        start_body,
                        headers={
                            "X-Q4SM-Diag-Capability": fixture.capability,
                            "Authorization": f"Bearer {fixture.capability}",
                            "Origin": fixture.origin,
                            "X-Q4SM-CSRF": csrf,
                        },
                    )
                    self.assertEqual(diag_as_chat.status_code, 401)
                    foreign_chat = post_json(
                        client,
                        fixture.base_url + "/chat/runs",
                        start_body,
                        headers={
                            "X-Q4SM-Diag-Capability": fixture.capability,
                            "Authorization": f"Bearer {fixture.secondary_chat_token}",
                            "Origin": fixture.origin,
                            "X-Q4SM-CSRF": csrf,
                        },
                    )
                    self.assertEqual(foreign_chat.status_code, 403)
                    self.assertEqual(foreign_chat.json()["error"]["code"], "chat_principal_mismatch")

                    # Valid typed start requires both credentials matching principal.
                    created = post_json(
                        client,
                        fixture.base_url + "/chat/runs",
                        start_body,
                        headers={
                            "X-Q4SM-Diag-Capability": fixture.capability,
                            "X-Q4SM-Chat-Authorization": f"Bearer {fixture.chat_token}",
                        },
                    )
                    self.assertEqual(created.status_code, 202, created.text)
                    started = created.json()
                    rid = started["run"]["run_id"]
                    self.assertEqual(started["binding"]["request_id"], "scope-op-1")
                    self.assertEqual(started["binding"]["binding_adapter"], "typed_start")
                    wait_until(
                        lambda: (client.get(fixture.base_url + f"/chat/runs/{rid}", headers=fixture.headers()).json()["reply_started"]),
                        timeout=6.0,
                        label="held typed chat token 201 persisted",
                    )
                    held = _chat_read(client, fixture, rid)
                    self.assertFalse(held["terminal"])
                    self.assertFalse(held["complete"])
                    self.assertEqual(held["deltas"][0]["token_ids"], [201])

                    # Foreign principal reads/SSE/cancel are denied without effects or leaks.
                    foreign = fixture.headers(capability=fixture.secondary_capability)
                    foreign_runs = client.get(fixture.base_url + "/runs", headers=foreign)
                    self.assertEqual(foreign_runs.status_code, 200)
                    self.assertEqual(foreign_runs.json()["items"], [])
                    for path in (
                        f"/runs/{rid}",
                        f"/runs/{rid}/events",
                        f"/runs/{rid}/result",
                        f"/chat/runs/{rid}",
                    ):
                        response = client.get(fixture.base_url + path, headers=foreign)
                        self.assertEqual(response.status_code, 404, path)
                        self.assertNotIn("Operator private", response.text)
                    with client.stream("GET", fixture.base_url + f"/runs/{rid}/stream", headers=foreign) as response:
                        self.assertEqual(response.status_code, 404)
                    foreign_cancel = post_json(
                        client,
                        fixture.base_url + f"/runs/{rid}/cancel",
                        {"request_id": "foreign-cancel-1"},
                        headers=foreign,
                    )
                    self.assertEqual(foreign_cancel.status_code, 404)
                    still = _chat_read(client, fixture, rid)
                    self.assertFalse(still["terminal"])
                    self.assertEqual(still["state"], "running")

                    # Capture-only capability lacks control scope -> 403; separate principal cannot use operator arm.
                    capture_only = fixture.headers(capability=fixture.capture_only_capability)
                    denied_control = post_json(
                        client,
                        fixture.base_url + f"/runs/{rid}/cancel",
                        {"request_id": "capture-only-cancel"},
                        headers=capture_only,
                    )
                    self.assertEqual(denied_control.status_code, 403)
                    self.assertEqual(denied_control.json()["error"]["code"], "forbidden_scope")
                    # Secondary principal issues its own arm and starts its own run (busy slot currently occupied).
                    ok_secondary_arm = post_json(
                        client,
                        fixture.base_url + "/chat/arms",
                        chat_arm_body("secondary-start-1", chat_payload("Secondary")),
                        headers=foreign,
                    )
                    self.assertEqual(ok_secondary_arm.status_code, 200)
                    self.assertEqual(client.get(fixture.base_url + "/chat/runs/" + rid, headers=foreign).status_code, 404)

                    # Release operator barrier -> succeeds; secondary's next start can run when slot is free.
                    (fixture.runtime_dir / "iq-test-barrier").write_text("release\n", encoding="utf-8")
                    final = wait_chat_read(
                        client,
                        fixture,
                        rid,
                        lambda v: v["complete"] or v["delivery_status"] in ("complete", "failed", "cancelled", "incomplete"),
                        timeout=8.0,
                    )
                    self.assertEqual(final["state"], "succeeded")
                    self.assertEqual(final["delivery_status"], "complete")
                    self.assertTrue(final["complete"])
                    self.assertEqual([d["text"] for d in final["deltas"]], ["Hello", " world"])
                    # Secondary run start uses its own chat credential and binding; operator cannot read it.
                    sec_payload = chat_payload("Secondary")
                    sec_arm = post_json(
                        client,
                        fixture.base_url + "/chat/runs",
                        chat_start_body("secondary-start-1", ok_secondary_arm.json()["arm_handle"], sec_payload),
                        headers={**foreign, "Authorization": f"Bearer {fixture.secondary_chat_token}"},
                    )
                    self.assertEqual(sec_arm.status_code, 202, sec_arm.text)
                    sec_rid = sec_arm.json()["run"]["run_id"]
                    self.assertNotEqual(sec_rid, rid)
                    self.assertEqual(client.get(fixture.base_url + f"/runs/{sec_rid}", headers=fixture.headers()).status_code, 404)
                    self.assertEqual(client.get(fixture.base_url + f"/chat/runs/{sec_rid}", headers=fixture.headers()).status_code, 404)
                    wait_until(lambda: not fake_iq_processes(), timeout=6.0, label="children reaped")
                finally:
                    client.close()

    def test_arm_expiry_and_replay_altered_attempt_payload_and_profile_rejections_before_spawn(self) -> None:
        with temp_workdir("q166-expiry-") as td:
            with start_chat_fixture(td, arm_ttl_ms=120) as fixture:
                client, csrf = _session_client(fixture)
                try:
                    payload = chat_payload("Reject me", max_tokens=2)
                    arm = _arm_session(client, fixture, csrf, "exp-1", payload)
                    self.assertEqual(arm.status_code, 200)
                    time.sleep(0.22)
                    expired = post_json(
                        client,
                        fixture.base_url + "/chat/runs",
                        chat_start_body("exp-1", arm.json()["arm_handle"], payload),
                        headers={
                            "X-Q4SM-Diag-Capability": fixture.capability,
                            "Authorization": f"Bearer {fixture.chat_token}",
                        },
                    )
                    self.assertEqual(expired.status_code, 409)
                    self.assertEqual(expired.json()["error"]["code"], "arm_expired")
                    self.assertEqual(ledger_entries(fixture.ledger_path), [])
                    self.assertEqual(fake_iq_processes(), [])
                finally:
                    client.close()

        with temp_workdir("q166-reject-") as td:
            with start_chat_fixture(td) as fixture:
                client, csrf = _session_client(fixture)
                try:
                    # Altered payload / attempt ID / foreign principal / model alias / options.
                    payload = chat_payload("Reject me", max_tokens=2)
                    arm = _arm_session(client, fixture, csrf, "rej-1", payload)
                    self.assertEqual(arm.status_code, 200)
                    handle = arm.json()["arm_handle"]
                    changed_payload = chat_payload("Altered body", max_tokens=2)
                    wrong_payload = post_json(
                        client,
                        fixture.base_url + "/chat/runs",
                        chat_start_body("rej-1", handle, changed_payload),
                        headers={
                            "X-Q4SM-Diag-Capability": fixture.capability,
                            "Authorization": f"Bearer {fixture.chat_token}",
                        },
                    )
                    self.assertEqual(wrong_payload.status_code, 409)
                    self.assertEqual(wrong_payload.json()["error"]["code"], "payload_mismatch")
                    wrong_attempt = post_json(
                        client,
                        fixture.base_url + "/chat/runs",
                        chat_start_body("different-attempt", handle, payload),
                        headers={
                            "X-Q4SM-Diag-Capability": fixture.capability,
                            "Authorization": f"Bearer {fixture.chat_token}",
                        },
                    )
                    self.assertEqual(wrong_attempt.status_code, 409)
                    self.assertEqual(wrong_attempt.json()["error"]["code"], "arm_attempt_mismatch")
                    foreign_http_status, _h, foreign_raw = _proxy_chat(
                        client,
                        fixture,
                        handle,
                        payload,
                        chat_token=fixture.secondary_chat_token,
                    )
                    self.assertEqual(foreign_http_status, 403)
                    self.assertIn(b"arm_principal_mismatch", foreign_raw)
                    self.assertEqual(ledger_entries(fixture.ledger_path), [])

                    # Unsupported options and multi-generation fields rejected before any run/spawn.
                    base_payload = payload
                    handle_opts = handle
                    for mutation, expected_status, expected in (
                        ({"model": "Qwen4-35B-A3B"}, 400, "model_alias_unsupported"),
                        ({"stream": False}, 400, "stream_required"),
                        ({"tools": []}, 400, "multigeneration_unsupported"),
                        ({"thinking_budget": 4}, 400, "multigeneration_unsupported"),
                        ({"reasoning": {"max_tokens": 4}}, 400, "multigeneration_unsupported"),
                        ({"chat_template_kwargs": {"thinking_budget": 4}}, 400, "multigeneration_unsupported"),
                        ({"temperature": 0.5}, 409, "payload_mismatch"),
                        ({"top_p": 0.5}, 409, "payload_mismatch"),
                        ({"top_k": 5}, 409, "payload_mismatch"),
                        ({"seed": 1}, 409, "payload_mismatch"),
                        ({"max_tokens": 9}, 400, "invalid_chat_request"),
                        ({"messages": [{"role": "user", "content": "one"}, {"role": "user", "content": "two"}]}, 400, None),
                        ({"messages": [{"role": "assistant", "content": "no"}]}, 400, None),
                        ({"extra": 1}, 400, "invalid_chat_request"),
                    ):
                        mutated = dict(base_payload)
                        mutated.update(mutation)
                        status, headers_bad, raw = _proxy_chat(client, fixture, handle_opts, mutated)
                        self.assertEqual(status, expected_status, f"{mutation}: {raw[:200]!r}")
                        self.assertNotIn("x-q4sm-run-id", headers_bad)
                        self.assertNotIn(b"data:", raw)
                        if expected is not None:
                            self.assertIn(expected.encode(), raw, mutation)
                    self.assertEqual(ledger_entries(fixture.ledger_path), [])
                    self.assertEqual(fake_iq_processes(), [])
                    self.assertEqual(client.get(fixture.base_url + "/runs", headers=fixture.headers()).json()["items"], [])

                    # Consume the still-unused arm successfully, then replay rejected without new spawn.
                    payload_ok = base_payload
                    handle_ok = handle_opts
                    request_id_ok = "rej-1"
                    status, headers, body = _proxy_chat(client, fixture, handle_ok, payload_ok)
                    self.assertEqual(status, 200, body[:300])
                    rid = headers["x-q4sm-run-id"]
                    wait_until(
                        lambda: _chat_read(client, fixture, rid)["complete"],
                        timeout=6.0,
                        label="first run complete",
                    )
                    before = len(ledger_entries(fixture.ledger_path))
                    self.assertEqual(before, 1)
                    status_replay, _h2, raw_replay = _proxy_chat(client, fixture, handle_ok, payload_ok)
                    self.assertEqual(status_replay, 409)
                    self.assertTrue(
                        b"idempotency_conflict" in raw_replay or b"attempt_already_bound" in raw_replay,
                        raw_replay,
                    )
                    status_changed, _h3, raw_changed = _proxy_chat(client, fixture, handle_ok, chat_payload("Changed", max_tokens=2))
                    self.assertEqual(status_changed, 409)
                    # Replay same typed attempt returns the authorized existing binding, no new launch.
                    replay_typed = post_json(
                        client,
                        fixture.base_url + "/chat/runs",
                        chat_start_body(request_id_ok, handle_ok, payload_ok),
                        headers={
                            "X-Q4SM-Diag-Capability": fixture.capability,
                            "Authorization": f"Bearer {fixture.chat_token}",
                        },
                    )
                    # Binding adaptor was http_chat; idempotent return uses same run and never spawns again.
                    self.assertIn(replay_typed.status_code, (202, 409))
                    self.assertEqual(len(ledger_entries(fixture.ledger_path)), 1)
                    self.assertGreaterEqual(
                        sum(1 for entry in ledger_entries(fixture.ledger_path) if entry.get("gen_count") == 1),
                        1,
                    )
                    wait_until(lambda: not fake_iq_processes(), timeout=4.0, label="replay children reaped")
                finally:
                    client.close()


class InProcessProfileFixtureTests(unittest.TestCase):
    def test_disconnect_between_admission_and_headers_cancels_unstarted_run_and_frees_slot(self) -> None:
        with temp_workdir("q166-preheader-") as td:
            runtime = td / "runtime"
            runtime.mkdir(mode=0o700)
            store = JournalStore(runtime)
            manager = RunManager(store, iq_profile=offline_fake_iq_profile(mode="normal"))
            try:
                from diagnostics.auth import AuthState

                auth = AuthState("cap-" + "x" * 24, "127.0.0.1:9999", "http://127.0.0.1:9999")
                auth.add_chat_token("chat-token-preheader", "operator")
                service = ChatBindingService(
                    store,
                    manager,
                    offline_fake_iq_profile(mode="normal"),
                    auth=auth,
                    worker_ledger_path=runtime / "ledger.jsonl",
                )
                payload = chat_payload("Preheader disconnect", max_tokens=2)
                arm = service.issue_arm(
                    "operator",
                    m.ChatArmRequest(
                        request_id="preheader-1",
                        profile_id=m.CHAT_PROFILE_ID,
                        profile_generation=m.CHAT_PROFILE_GENERATION,
                        capture_preset=m.CHAT_CAPTURE_PRESET,
                        payload_sha256=payload_digest(payload),
                    ),
                )
                payload_model = m.ChatPayload.model_validate(payload)
                lease = service.bind_http_chat(
                    headers={
                        "x-q4sm-chat-arm": arm.arm_handle,
                        "authorization": "Bearer chat-token-preheader",
                    },
                    raw_body=b"{}",
                    body=payload_model.model_dump(mode="json", exclude_none=True),
                    req_id="chatcmpl-preheader-test",
                    model_name=m.CHAT_MODEL_ID,
                    prompt_ids=list(m.CHAT_INPUT_IDS),
                    prompt_tok_count=3,
                    max_tokens=2,
                    starts_in_think=False,
                    tools=None,
                    stop_strings=[],
                    sampling=(0.0, 1.0, 0, None),
                    req_mode=None,
                    think_budget=None,
                    extra_reply_kw={},
                    stream=True,
                    include_usage=True,
                    arm_handle=arm.arm_handle,
                )
                self.assertEqual(lease.binding.request_id, "preheader-1")
                # Ownership is registered at reservation (before headers) so cancel
                # can race the flush without spawning a child or sending GEN.
                self.assertIsNotNone(lease.worker_handle)
                self.assertFalse(lease.worker_handle.has_worker)
                self.assertIn(lease.binding.run_id, manager._workers)
                self.assertEqual(fake_iq_processes(), [])
                lease.on_headers_sent(False)
                snap = store.get_snapshot(lease.binding.run_id)
                self.assertTrue(snap.terminal)
                self.assertEqual(snap.state, "cancelled")
                read = service.read_chat_run("operator", m.ChatRunReadRequest(run_id=lease.binding.run_id))
                self.assertEqual(read.delivery_status, "cancelled")
                self.assertFalse(read.delivery_complete)
                self.assertFalse(read.complete)
                ledger = ledger_entries(runtime / "ledger.jsonl")
                self.assertEqual(len(ledger), 1)
                self.assertFalse(ledger[0]["spawned"])
                self.assertEqual(ledger[0]["gen_count"], 0)
                self.assertIsNone(ledger[0]["pid"])
                self.assertTrue(ledger[0]["reaped"])
                # The slot is free for a fresh arm and reservation without spawning for the cancelled one.
                arm2 = service.issue_arm(
                    "operator",
                    m.ChatArmRequest(
                        request_id="preheader-2",
                        profile_id=m.CHAT_PROFILE_ID,
                        profile_generation=m.CHAT_PROFILE_GENERATION,
                        capture_preset=m.CHAT_CAPTURE_PRESET,
                        payload_sha256=payload_digest(payload),
                    ),
                )
                self.assertNotEqual(arm2.arm_handle, arm.arm_handle)
                self.assertEqual(fake_iq_processes(), [])
            finally:
                manager.shutdown()
                store.close()

    def test_stale_profile_generation_rejects_arm_before_spawn(self) -> None:
        with temp_workdir("q166-stale-gen-") as td:
            runtime = td / "runtime"
            runtime.mkdir(mode=0o700)
            store = JournalStore(runtime)
            manager = RunManager(store, iq_profile=offline_fake_iq_profile(mode="normal"))
            try:
                from diagnostics.auth import AuthState

                auth = AuthState("cap-" + "x" * 24, "127.0.0.1:9999", "http://127.0.0.1:9999")
                auth.add_chat_token("chat-token-stale", "operator")
                service = ChatBindingService(
                    store,
                    manager,
                    offline_fake_iq_profile(mode="normal"),
                    auth=auth,
                    generation="gen-old",
                    worker_ledger_path=runtime / "ledger.jsonl",
                )
                payload = chat_payload("Stale generation", max_tokens=2)
                arm = service.issue_arm(
                    "operator",
                    m.ChatArmRequest(
                        request_id="stale-1",
                        profile_id=m.CHAT_PROFILE_ID,
                        profile_generation="gen-old",
                        capture_preset=m.CHAT_CAPTURE_PRESET,
                        payload_sha256=payload_digest(payload),
                    ),
                )
                new_profile = service.replace_profile_generation("gen-new")
                self.assertNotEqual(new_profile.profile_sha256, arm.profile_sha256)
                start = m.ChatStartRequest.model_validate(chat_start_body("stale-1", arm.arm_handle, payload))
                with self.assertRaises(ServiceError) as ctx:
                    service.start_typed_chat("operator", start)
                self.assertEqual(ctx.exception.status, 409)
                self.assertEqual(ctx.exception.code, "profile_generation_mismatch")
                self.assertEqual(store.list_runs(m.RunsListRequest()).items, [])
                self.assertEqual(ledger_entries(runtime / "ledger.jsonl"), [])
                self.assertEqual(fake_iq_processes(), [])
            finally:
                manager.shutdown()
                store.close()


class AdmissionAndExecutionTests(unittest.TestCase):
    def test_bind_before_http_success_hold_failure_no_premature_200_role_gen_or_fallback(self) -> None:
        with temp_workdir("q166-bind-") as td:
            runtime = td / "runtime"
            runtime.mkdir(mode=0o700)
            store = JournalStore(runtime)
            manager = RunManager(store, iq_profile=offline_fake_iq_profile(mode="normal"))
            auth = None
            try:
                from diagnostics.auth import AuthState

                expected_host = "127.0.0.1:9999"
                expected_origin = "http://127.0.0.1:9999"
                auth = AuthState("cap-" + "x" * 24, expected_host, expected_origin)
                auth.add_chat_token("chat-token-for-bind-test", "operator")
                service = ChatBindingService(
                    store,
                    manager,
                    offline_fake_iq_profile(mode="normal"),
                    auth=auth,
                    worker_ledger_path=runtime / "ledger.jsonl",
                )
                arm = service.issue_arm(
                    "operator",
                    m.ChatArmRequest(
                        request_id="bind-1",
                        profile_id=m.CHAT_PROFILE_ID,
                        profile_generation=m.CHAT_PROFILE_GENERATION,
                        capture_preset=m.CHAT_CAPTURE_PRESET,
                        payload_sha256=payload_digest(chat_payload("Bind me")),
                    ),
                )
                # A raw HTTP server around the real serializer with a holding seam wrapper.
                hold = threading.Event()
                observed: dict[str, Any] = {}

                class HoldingSeam:
                    def bind_http_chat(self, **kwargs: Any) -> Any:
                        observed["bind_called"] = True
                        observed["before_binding_count"] = len(store.list_runs(m.RunsListRequest()).items)
                        hold.wait(timeout=5.0)
                        lease = service.bind_http_chat(**kwargs)
                        observed["after_binding_count"] = len(store.list_runs(m.RunsListRequest()).items)
                        observed["binding_persisted_before_seam_return"] = observed["after_binding_count"] == 1
                        observed["no_child_before_seam_return"] = fake_iq_processes() == []
                        return lease

                class FailingSeam:
                    def bind_http_chat(self, **kwargs: Any) -> Any:
                        raise ServiceError(409, "busy", "forced binding failure before HTTP success")

                from http.server import ThreadingHTTPServer

                for label, seam, expect_seam in (
                    ("held-success", HoldingSeam(), True),
                    ("failed-binding", FailingSeam(), False),
                ):
                    if label == "failed-binding":
                        # already consumed arm; reissue a fresh one for the failure path
                        arm = service.issue_arm(
                            "operator",
                            m.ChatArmRequest(
                                request_id="bind-fail-1",
                                profile_id=m.CHAT_PROFILE_ID,
                                profile_generation=m.CHAT_PROFILE_GENERATION,
                                capture_preset=m.CHAT_CAPTURE_PRESET,
                                payload_sha256=payload_digest(chat_payload("Bind me")),
                            ),
                        )
                    ctx = ChatFixtureContext(chat_token="chat-token-for-bind-test")
                    handler_cls = serve.make_handler(ctx, binding_seam=seam)
                    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
                    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
                    thread.start()
                    port = httpd.server_address[1]
                    try:
                        payload = chat_payload("Bind me")
                        body = json.dumps(payload, separators=(",", ":")).encode()
                        headers = {
                            "Content-Type": "application/json",
                            "Authorization": "Bearer chat-token-for-bind-test",
                            "X-Q4SM-Chat-Arm": arm.arm_handle,
                        }
                        result: dict[str, Any] = {}

                        def do_request() -> None:
                            try:
                                with httpx.Client(trust_env=False, timeout=10.0) as raw:
                                    r = raw.post(
                                        f"http://127.0.0.1:{port}/v1/chat/completions",
                                        headers=headers,
                                        content=body,
                                    )
                                    result["status"] = r.status_code
                                    result["headers"] = {k.lower(): v for k, v in r.headers.items()}
                                    result["body"] = r.content
                            except BaseException as exc:  # pragma: no cover
                                result["exc"] = repr(exc)

                        t = threading.Thread(target=do_request)
                        t.start()
                        if expect_seam:
                            # While admission is held, no HTTP 200, no SSE role, no GEN/child exists yet.
                            wait_until(lambda: observed.get("bind_called"), timeout=4.0, label="seam entered")
                            time.sleep(0.25)
                            self.assertTrue(t.is_alive())
                            self.assertNotIn("status", result)
                            self.assertEqual(fake_iq_processes(), [])
                            self.assertEqual(len(store.list_runs(m.RunsListRequest()).items), 0)
                            hold.set()
                        t.join(timeout=8.0)
                        self.assertFalse(t.is_alive())
                        if expect_seam:
                            self.assertEqual(result["status"], 200)
                            run_id = result["headers"]["x-q4sm-run-id"]
                            chat_id = result["headers"]["x-q4sm-chat-id"]
                            self.assertIn(chat_id.encode(), result["body"])
                            self.assertIn(b'"role": "assistant"', result["body"])
                            self.assertIn(b"data: [DONE]", result["body"])
                            self.assertTrue(observed["binding_persisted_before_seam_return"])
                            self.assertTrue(observed["no_child_before_seam_return"])
                            binding = store.get_chat_binding(run_id)
                            self.assertEqual(binding.request_id, "bind-1")
                            self.assertEqual(binding.chat_completion_id, chat_id)
                            self.assertEqual(binding.binding_adapter, "http_chat")
                            wait_until(
                                lambda: store.get_snapshot(run_id).terminal and not fake_iq_processes(),
                                timeout=6.0,
                                label="held binding run terminal",
                            )
                        else:
                            self.assertEqual(result["status"], 409)
                            self.assertNotIn(b"data:", result["body"])
                            self.assertNotIn(b"Fixture reply.", result["body"])
                            self.assertNotIn("x-q4sm-run-id", result["headers"])
                            self.assertEqual(fake_iq_processes(), [])
                            # no chat run/binding was created for the failed commit
                            self.assertEqual(len(store.list_runs(m.RunsListRequest()).items), 1)
                    finally:
                        httpd.shutdown()
                        httpd.server_close()
                        thread.join(timeout=2.0)
                ledger = ledger_entries(runtime / "ledger.jsonl")
                self.assertEqual(len(ledger), 1)
                self.assertEqual(ledger[0]["gen_count"], 1)
                self.assertEqual(ledger[0]["sent_lines"][0], "GEN nospec 2 - 101,102,103")
                self.assertTrue(ledger[0]["reaped"])
            finally:
                manager.shutdown()
                store.close()

    def test_busy_slot_and_foreign_binding_rejection_before_spawn_then_recovery(self) -> None:
        with temp_workdir("q166-busy-") as td:
            with start_chat_fixture(td, iq_fake_mode="barrier_pre") as fixture:
                client, csrf = _session_client(fixture)
                try:
                    # Occupy the single active slot with an explicit ordinary IQ run.
                    occupant = post_json(
                        client,
                        fixture.base_url + "/runs",
                        {
                            "request_id": "occupant-1",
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
                    occ_rid = occupant.json()["run_id"]
                    payload = chat_payload("Busy slot")
                    arm = _arm_session(client, fixture, csrf, "busy-chat-1", payload)
                    self.assertEqual(arm.status_code, 200)
                    status, headers, raw = _proxy_chat(client, fixture, arm.json()["arm_handle"], payload)
                    self.assertEqual(status, 409, raw[:300])
                    self.assertIn(b"busy", raw)
                    self.assertNotIn("x-q4sm-run-id", headers)
                    self.assertNotIn(b"data:", raw)
                    self.assertNotIn(b"Fixture reply.", raw)
                    # arm was consumed/attempted, so a fresh arm must be issued for retry.
                    fresh_arm = _arm_session(client, fixture, csrf, "busy-chat-2", payload)
                    self.assertEqual(fresh_arm.status_code, 200)
                    # No chat run was created and no child spawned for the rejected attempt.
                    runs = client.get(fixture.base_url + "/runs", headers=fixture.headers()).json()["items"]
                    self.assertEqual([r["run_id"] for r in runs], [occ_rid])
                    self.assertEqual(ledger_entries(fixture.ledger_path), [])
                    # Only the occupant's own child exists; the rejected chat attempt spawned none.
                    self.assertEqual(len(fake_iq_processes()), 1)
                    # Cancel occupant, release its barrier, then retry with the fresh arm.
                    cancel = post_json(
                        client,
                        fixture.base_url + f"/runs/{occ_rid}/cancel",
                        {"request_id": "occupant-cancel-1"},
                        headers=fixture.headers(**{"Content-Type": "application/json"}),
                    )
                    self.assertEqual(cancel.status_code, 200)
                    (fixture.runtime_dir / "iq-test-barrier").write_text("release\n", encoding="utf-8")
                    wait_until(
                        lambda: client.get(fixture.base_url + f"/runs/{occ_rid}", headers=fixture.headers()).json()["terminal"],
                        timeout=8.0,
                        label="occupant terminal",
                    )
                    wait_until(lambda: not fake_iq_processes(), timeout=4.0, label="occupant child reaped")
                    status2, headers2, raw2 = _proxy_chat(client, fixture, fresh_arm.json()["arm_handle"], payload)
                    self.assertEqual(status2, 200, raw2[:300])
                    wait_until(
                        lambda: _chat_read(client, fixture, headers2["x-q4sm-run-id"])["complete"],
                        timeout=6.0,
                        label="retry complete",
                    )
                    self.assertEqual(len(ledger_entries(fixture.ledger_path)), 1)
                finally:
                    client.close()

    def test_concurrent_same_and_different_attempts_single_execution_and_authorized_recovery(self) -> None:
        with temp_workdir("q166-race-") as td:
            with start_chat_fixture(td, iq_fake_mode="barrier_pre") as fixture:
                client, csrf = _session_client(fixture)
                try:
                    payload = chat_payload("Race attempt A", max_tokens=2)
                    arm_a = _arm_session(client, fixture, csrf, "race-a", payload)
                    self.assertEqual(arm_a.status_code, 200)
                    handle_a = arm_a.json()["arm_handle"]
                    headers_a = {
                        **fixture.chat_headers(),
                        "Content-Type": "application/json",
                        "X-Q4SM-Chat-Arm": handle_a,
                    }
                    raw_body = json.dumps(payload, separators=(",", ":")).encode()

                    def send_http() -> tuple[int, dict[str, str], bytes]:
                        with httpx.Client(base_url=fixture.origin, trust_env=False, timeout=15.0) as c:
                            with c.stream("POST", "/v1/chat/completions", headers=headers_a, content=raw_body) as r:
                                return r.status_code, {k.lower(): v for k, v in r.headers.items()}, b"".join(r.iter_bytes())

                    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                        futures = [pool.submit(send_http) for _ in range(2)]
                        # Wait until one stream holds at barrier_pre (role chunk) so we can release later.
                        def released_after_first() -> bool:
                            return True

                        time.sleep(0.5)
                        (fixture.runtime_dir / "iq-test-barrier").write_text("release\n", encoding="utf-8")
                        results = [f.result(timeout=10.0) for f in futures]
                    statuses = sorted(r[0] for r in results)
                    self.assertEqual(statuses, [200, 409])
                    ok = next(r for r in results if r[0] == 200)
                    conflict = next(r for r in results if r[0] == 409)
                    self.assertTrue(
                        b"attempt_already_bound" in conflict[2] or b"idempotency_conflict" in conflict[2],
                        conflict[2],
                    )
                    rid_a = ok[1]["x-q4sm-run-id"]
                    wait_until(lambda: _chat_read(client, fixture, rid_a)["complete"], timeout=6.0, label="A complete")
                    self.assertEqual(len(ledger_entries(fixture.ledger_path)), 1)
                    self.assertEqual(fake_iq_processes(), [])

                    # Typed duplicate same attempt: concurrent submissions return the same binding, one execution.
                    (fixture.runtime_dir / "iq-test-barrier").unlink(missing_ok=True)
                    payload_b = chat_payload("Race attempt B", max_tokens=2)
                    arm_b = _arm_session(client, fixture, csrf, "race-b", payload_b)
                    self.assertEqual(arm_b.status_code, 200)
                    handle_b = arm_b.json()["arm_handle"]
                    body_b = chat_start_body("race-b", handle_b, payload_b)
                    start_headers = {
                        **fixture.headers(),
                        "Authorization": f"Bearer {fixture.chat_token}",
                        "Content-Type": "application/json",
                    }

                    def start_typed() -> httpx.Response:
                        with httpx.Client(base_url=fixture.origin, trust_env=False, timeout=15.0) as c:
                            return post_json(c, fixture.base_url + "/chat/runs", body_b, headers=start_headers)

                    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                        futs = [pool.submit(start_typed) for _ in range(2)]
                        time.sleep(0.2)
                        (fixture.runtime_dir / "iq-test-barrier").write_text("release\n", encoding="utf-8")
                        responses = [f.result(timeout=10.0) for f in futs]
                    self.assertEqual([r.status_code for r in responses], [202, 202])
                    run_ids = {r.json()["binding"]["run_id"] for r in responses}
                    self.assertEqual(len(run_ids), 1)
                    rid_b = next(iter(run_ids))
                    wait_until(lambda: _chat_read(client, fixture, rid_b)["complete"], timeout=6.0, label="B typed complete")
                    ledger = ledger_entries(fixture.ledger_path)
                    self.assertEqual(len(ledger), 2)
                    self.assertTrue(all(e["gen_count"] == 1 for e in ledger))

                    # Different attempt while B-like slot occupied -> busy; delayed A result remains readable by A binding.
                    payload_c = chat_payload("Race attempt C", max_tokens=2)
                    arm_c = _arm_session(client, fixture, csrf, "race-c", payload_c)
                    self.assertEqual(arm_c.status_code, 200)
                    (fixture.runtime_dir / "iq-test-barrier").unlink(missing_ok=True)
                    start_d = post_json(
                        client,
                        fixture.base_url + "/chat/runs",
                        chat_start_body("race-c", arm_c.json()["arm_handle"], payload_c),
                        headers={
                            "X-Q4SM-Diag-Capability": fixture.capability,
                            "Authorization": f"Bearer {fixture.chat_token}",
                        },
                    )
                    self.assertEqual(start_d.status_code, 202, start_d.text)
                    rid_d = start_d.json()["run"]["run_id"]
                    wait_until(
                        lambda: client.get(fixture.base_url + f"/runs/{rid_d}", headers=fixture.headers()).json()["state"] == "running",
                        timeout=5.0,
                        label="D running",
                    )
                    arm_e = _arm_session(client, fixture, csrf, "race-e", chat_payload("Race attempt E", max_tokens=2))
                    self.assertEqual(arm_e.status_code, 200)
                    busy_e = post_json(
                        client,
                        fixture.base_url + "/chat/runs",
                        chat_start_body("race-e", arm_e.json()["arm_handle"], chat_payload("Race attempt E", max_tokens=2)),
                        headers={
                            "X-Q4SM-Diag-Capability": fixture.capability,
                            "Authorization": f"Bearer {fixture.chat_token}",
                        },
                    )
                    self.assertEqual(busy_e.status_code, 409)
                    self.assertEqual(busy_e.json()["error"]["code"], "busy")
                    self.assertEqual(len(ledger_entries(fixture.ledger_path)), 2)
                    # A remains readable by exact binding while B/D exist.
                    read_a_paged = _chat_read(client, fixture, rid_a, after="1", limit=1)
                    self.assertEqual([d["seq"] for d in read_a_paged["deltas"]], ["2"])
                    self.assertEqual(read_a_paged["next_cursor"], "2")
                    self.assertEqual(read_a_paged["binding"]["request_id"], "race-a")
                    # Cancel D and recover slot.
                    cancel_d = post_json(
                        client,
                        fixture.base_url + f"/runs/{rid_d}/cancel",
                        {"request_id": "race-d-cancel"},
                        headers=fixture.headers(**{"Content-Type": "application/json"}),
                    )
                    self.assertEqual(cancel_d.status_code, 200)
                    (fixture.runtime_dir / "iq-test-barrier").write_text("release\n", encoding="utf-8")
                    wait_until(lambda: not fake_iq_processes(), timeout=6.0, label="all race children reaped")
                finally:
                    client.close()

    def test_grouped_and_split_bursts_monotonic_host_observation_and_no_fabricated_evidence(self) -> None:
        for mode in ("grouped", "split", "normal"):
            with self.subTest(mode=mode), temp_workdir(f"q166-{mode}-") as td:
                with start_chat_fixture(td, iq_fake_mode=mode) as fixture:
                    client, csrf = _session_client(fixture)
                    try:
                        payload = chat_payload(f"{mode} parity", max_tokens=2)
                        rid, chat_id, raw = _arm_and_stream(client, fixture, csrf, f"{mode}-1", payload)
                        objs, has_done = parse_sse_objects(raw)
                        self.assertTrue(has_done)
                        content_chunks = [
                            "".join(
                                (c.get("delta") or {}).get("content", "")
                                for c in obj.get("choices", [])
                            )
                            for obj in objs
                            if obj.get("choices") and any((c.get("delta") or {}).get("content") for c in obj["choices"])
                        ]
                        final = wait_chat_read(client, fixture, rid, lambda v: v["complete"], timeout=8.0)
                        self.assertEqual(final["state"], "succeeded")
                        self.assertEqual(final["delivery_status"], "complete")
                        self.assertTrue(final["delivery_complete"])
                        events = _events(client, fixture, rid, after="0", limit="64")["items"]
                        kinds = [e["kind"] for e in events]
                        self.assertEqual(kinds, ["state", "state", "token", "token", "state"])
                        tokens = [e for e in events if e["kind"] == "token"]
                        self.assertEqual([t["payload"]["token_id"] for t in tokens], [201, 202])
                        self.assertEqual([t["payload"]["position"] for t in tokens], [3, 4])
                        self.assertTrue(all(int(t["observed_ns"]) > 0 for t in tokens))
                        self.assertFalse(any(k in {"layer_begin", "layer_end", "cpu", "copy", "kernel", "wait"} for k in kinds))
                        if mode in ("grouped", "split"):
                            self.assertEqual(tokens[0]["observed_ns"], tokens[1]["observed_ns"])
                            self.assertEqual(tokens[0]["producer_seq"], tokens[1]["producer_seq"])
                            self.assertEqual(len(final["deltas"]), 1)
                            self.assertEqual(final["deltas"][0]["text"], "Hello world")
                            self.assertEqual(final["deltas"][0]["token_ids"], [201, 202])
                            self.assertEqual(final["deltas"][0]["burst_index"], 0)
                            self.assertEqual(final["deltas"][0]["observed_ns"], tokens[0]["observed_ns"])
                            self.assertEqual(len(content_chunks), 1)
                        else:
                            self.assertEqual(len(final["deltas"]), 2)
                            self.assertEqual([d["text"] for d in final["deltas"]], ["Hello", " world"])
                            self.assertEqual([d["token_ids"] for d in final["deltas"]], [[201], [202]])
                            self.assertEqual([d["burst_index"] for d in final["deltas"]], [0, 1])
                            self.assertEqual([d["observed_ns"] for d in final["deltas"]], [tokens[0]["observed_ns"], tokens[1]["observed_ns"]])
                            self.assertEqual(len(content_chunks), 2)
                        # Visible delta count can differ from token count (grouped/split 1 vs 2) while token IDs match.
                        self.assertEqual(len(final["deltas"]), 1 if mode in ("grouped", "split") else 2)
                        result = client.get(fixture.base_url + f"/runs/{rid}/result", headers=fixture.headers()).json()
                        self.assertEqual(result["result"]["output_ids"], [201, 202])
                        self.assertEqual(result["result"]["state"], "succeeded")
                        descriptor = client.get(fixture.base_url + f"/runs/{rid}", headers=fixture.headers()).json()["descriptor"]
                        self.assertEqual(descriptor["adapter"], "iq_stdio")
                        self.assertEqual(descriptor["mode"], "fake_cpu")
                        self.assertTrue(any("device_timing" in miss["field"] and miss["reason"] == "unsupported" for miss in descriptor["missing"]))
                        self.assertTrue(any("layer_timing" in miss["field"] and miss["reason"] == "unsupported" for miss in descriptor["missing"]))
                        ledger = ledger_entries(fixture.ledger_path)
                        self.assertEqual(len(ledger), 1)
                        self.assertEqual(ledger[0]["gen_count"], 1)
                        self.assertEqual(ledger[0]["sent_lines"], ["GEN nospec 2 - 101,102,103", "QUIT"])
                        self.assertEqual(ledger[0]["received_lines"][:2], ["CAPS cancel_sigusr1 delta_prompt", "READY"])
                        self.assertTrue(ledger[0]["reaped"])
                        self.assertEqual(ledger[0]["exit_code"], 0)
                    finally:
                        client.close()

    def test_worker_error_crash_and_deadline_bounded_cleanup(self) -> None:
        for mode, expected_state in (("err", "failed"), ("crash", "failed"), ("malformed", "failed")):
            with self.subTest(mode=mode), temp_workdir(f"q166-{mode}-") as td:
                with start_chat_fixture(td, iq_fake_mode=mode) as fixture:
                    client, csrf = _session_client(fixture)
                    try:
                        payload = chat_payload(f"{mode} failure", max_tokens=2)
                        rid, _chat_id, raw = _arm_and_stream(client, fixture, csrf, f"{mode}-1", payload)
                        self.assertNotIn(b"data: [DONE]", raw)
                        final = wait_chat_read(
                            client,
                            fixture,
                            rid,
                            lambda v: v["terminal"],
                            timeout=8.0,
                        )
                        self.assertEqual(final["state"], expected_state)
                        self.assertIsNot(final["delivery_complete"], True)
                        self.assertFalse(final["complete"])
                        self.assertIn(final["delivery_status"], ("incomplete", "failed", "cancelled"))
                        result = client.get(fixture.base_url + f"/runs/{rid}/result", headers=fixture.headers()).json()
                        self.assertEqual(result["result"]["state"], expected_state)
                        self.assertEqual(result["result"]["output_ids"], [201] if mode == "crash" else [])
                        ledger = ledger_entries(fixture.ledger_path)
                        self.assertEqual(len(ledger), 1)
                        self.assertEqual(ledger[0]["gen_count"], 1)
                        self.assertTrue(ledger[0]["reaped"])
                        self.assertEqual(len(fake_iq_processes()), 0)
                    finally:
                        client.close()
        # Deadline with a silent pre-token worker must terminate bounded and reap.
        with temp_workdir("q166-deadline-") as td:
            with start_chat_fixture(td, iq_fake_mode="barrier_pre", deadline_ms=350) as fixture:
                client, csrf = _session_client(fixture)
                try:
                    payload = chat_payload("Deadline hold", max_tokens=2)
                    arm = _arm_session(client, fixture, csrf, "deadline-1", payload)
                    self.assertEqual(arm.status_code, 200)
                    started_at = time.monotonic()
                    status, headers, raw = _proxy_chat(client, fixture, arm.json()["arm_handle"], payload)
                    elapsed = time.monotonic() - started_at
                    self.assertEqual(status, 200)
                    self.assertNotIn(b"data: [DONE]", raw)
                    rid = headers["x-q4sm-run-id"]
                    final = wait_chat_read(client, fixture, rid, lambda v: v["terminal"], timeout=8.0)
                    self.assertEqual(final["state"], "timed_out")
                    self.assertFalse(final["delivery_complete"])
                    self.assertFalse(final["complete"])
                    self.assertEqual(final["delivery_status"], "incomplete")
                    self.assertLess(elapsed, 8.0)
                    ledger = ledger_entries(fixture.ledger_path)
                    self.assertEqual(len(ledger), 1)
                    self.assertTrue(ledger[0]["reaped"])
                    self.assertEqual(len(fake_iq_processes()), 0)
                finally:
                    client.close()


class DeliveryAndCancellationTests(unittest.TestCase):
    def test_delivery_faults_overflow_sink_truncation_foreign_and_drop_done_never_certify_complete(self) -> None:
        checks = [
            ("foreign_chunk_id", {"chat_fault": "foreign_chunk_id"}),
            ("drop_done_after_compute", {"chat_fault": "drop_done_after_compute"}),
            ("truncate", {"chat_fault": "truncate"}),
            ("overflow", {"queue_capacity": 1, "delivery_stall_ms": 150}),
            ("sink", {"sink_fail_after": 0}),
        ]
        for label, kwargs in checks:
            with self.subTest(label=label), temp_workdir(f"q166-fault-{label}-") as td:
                with start_chat_fixture(td, **kwargs) as fixture:
                    client, csrf = _session_client(fixture)
                    try:
                        payload = chat_payload(f"Fault {label}", max_tokens=2)
                        rid, chat_id, raw = _arm_and_stream(client, fixture, csrf, f"fault-{label}-1", payload)
                        objs, has_done = parse_sse_objects(raw)
                        final = wait_chat_read(client, fixture, rid, lambda v: v["terminal"], timeout=8.0)
                        # Compute outcome remains successful and separate from assistant delivery.
                        self.assertEqual(final["state"], "succeeded", label)
                        self.assertEqual(final["generation_state"], "succeeded", label)
                        self.assertFalse(final["delivery_complete"], label)
                        self.assertFalse(final["complete"], label)
                        self.assertEqual(final["delivery_status"], "incomplete", label)
                        result = client.get(fixture.base_url + f"/runs/{rid}/result", headers=fixture.headers()).json()
                        self.assertEqual(result["result"]["state"], "succeeded", label)
                        self.assertEqual(result["result"]["output_ids"], [201, 202], label)
                        if label == "foreign_chunk_id":
                            self.assertTrue(has_done)
                            self.assertTrue(any(obj.get("id") == "chatcmpl-foreign-substituted" for obj in objs))
                            self.assertEqual(final["delivery_reason"], "edge_delivery_fault:foreign_chunk_id")
                        elif label == "drop_done_after_compute":
                            self.assertFalse(has_done)
                            self.assertFalse(any((obj.get("choices") or [{}])[0].get("finish_reason") for obj in objs if obj.get("choices")))
                            self.assertEqual(final["delivery_reason"], "edge_delivery_fault:drop_done_after_compute")
                        elif label == "truncate":
                            self.assertFalse(has_done)
                            self.assertTrue(raw.strip())
                            self.assertEqual(final["delivery_reason"], "edge_delivery_fault:truncate")
                        elif label == "overflow":
                            self.assertFalse(has_done)
                            self.assertEqual(final["delivery_reason"], "queue_overflow")
                        elif label == "sink":
                            self.assertTrue(has_done)
                            self.assertEqual(final["delivery_reason"], "delta_sink_failed")
                            self.assertEqual(final["deltas"], [])
                        self.assertEqual(len(final["deltas"]), len([d for d in final["deltas"] if d["seq"]]))
                        wait_until(lambda: not fake_iq_processes(), timeout=5.0, label=f"{label} children reaped")
                        ledger = ledger_entries(fixture.ledger_path)
                        self.assertEqual(len(ledger), 1, label)
                        self.assertEqual(ledger[0]["gen_count"], 1, label)
                        self.assertTrue(ledger[0]["reaped"], label)
                        self.assertEqual(len(fake_iq_processes()), 0)
                    finally:
                        client.close()

    def test_silent_stop_disconnect_both_cancel_directions_detach_and_subsequent_admission(self) -> None:
        # Silent pre-token client disconnect (browser Stop closes fetch) -> bounded cancel/reap/fresh admission.
        with temp_workdir("q166-silent-stop-") as td:
            with start_chat_fixture(td, iq_fake_mode="barrier_pre") as fixture:
                client, csrf = _session_client(fixture)
                try:
                    payload = chat_payload("Stop before T", max_tokens=2)
                    arm = _arm_session(client, fixture, csrf, "stop-silent-1", payload)
                    self.assertEqual(arm.status_code, 200)
                    headers = {
                        **fixture.chat_headers(),
                        "Content-Type": "application/json",
                        "X-Q4SM-Chat-Arm": arm.json()["arm_handle"],
                    }
                    body = json.dumps(payload, separators=(",", ":")).encode()
                    with client.stream("POST", "/v1/chat/completions", headers=headers, content=body) as response:
                        self.assertEqual(response.status_code, 200)
                        rid = response.headers["x-q4sm-run-id"]
                        it = response.iter_bytes()
                        first = next(it)
                        self.assertIn(b'"role": "assistant"', first)
                        # Exit closes the fetch/client connection; no token T was emitted.
                        self.assertEqual(_chat_read(client, fixture, rid)["deltas"], [])
                    final = wait_chat_read(
                        client,
                        fixture,
                        rid,
                        lambda v: v["terminal"] and v["delivery_status"] in ("cancelled", "incomplete", "failed"),
                        timeout=8.0,
                    )
                    self.assertEqual(final["state"], "cancelled")
                    self.assertFalse(final["delivery_complete"])
                    self.assertFalse(final["complete"])
                    self.assertEqual(final["finish_reason"], "cancelled")
                    ledger = ledger_entries(fixture.ledger_path)
                    self.assertEqual(len(ledger), 1)
                    self.assertEqual(ledger[0]["gen_count"], 1)
                    self.assertTrue(ledger[0]["reaped"])
                    self.assertEqual(len(fake_iq_processes()), 0)
                    # Subsequent admission works once barrier file is released.
                    (fixture.runtime_dir / "iq-test-barrier").write_text("release\n", encoding="utf-8")
                    payload2 = chat_payload("Fresh admission", max_tokens=2)
                    arm2 = _arm_session(client, fixture, csrf, "stop-silent-2", payload2)
                    self.assertEqual(arm2.status_code, 200)
                    status, hdrs2, raw2 = _proxy_chat(client, fixture, arm2.json()["arm_handle"], payload2)
                    self.assertEqual(status, 200, raw2[:300])
                    self.assertIn(b"data: [DONE]", raw2)
                    wait_until(
                        lambda: _chat_read(client, fixture, hdrs2["x-q4sm-run-id"])["complete"],
                        timeout=6.0,
                        label="fresh admission complete",
                    )
                    self.assertEqual(len(ledger_entries(fixture.ledger_path)), 2)
                    # Detach observation via SSE/read while held must not cancel the worker.
                    (fixture.runtime_dir / "iq-test-barrier").unlink(missing_ok=True)
                    payload3 = chat_payload("Detach is read-only", max_tokens=2)
                    arm3 = _arm_session(client, fixture, csrf, "detach-1", payload3)
                    started = post_json(
                        client,
                        fixture.base_url + "/chat/runs",
                        chat_start_body("detach-1", arm3.json()["arm_handle"], payload3),
                        headers={
                            "X-Q4SM-Diag-Capability": fixture.capability,
                            "Authorization": f"Bearer {fixture.chat_token}",
                        },
                    )
                    self.assertEqual(started.status_code, 202, started.text)
                    rid3 = started.json()["run"]["run_id"]
                    wait_until(
                        lambda: client.get(fixture.base_url + f"/runs/{rid3}", headers=fixture.headers()).json()["state"] == "running",
                        timeout=5.0,
                        label="detach run running",
                    )
                    with client.stream("GET", fixture.base_url + f"/runs/{rid3}/stream", headers=fixture.headers()) as sse:
                        self.assertEqual(sse.status_code, 200)
                        # Read some data then detach.
                        for chunk in sse.iter_bytes():
                            if chunk:
                                break
                    # Give detach a moment; must stay running and not be cancelled.
                    time.sleep(0.3)
                    snap = client.get(fixture.base_url + f"/runs/{rid3}", headers=fixture.headers()).json()
                    self.assertEqual(snap["state"], "running")
                    self.assertFalse(snap["terminal"])
                    # Reverse cancel via diagnostics cancel request (MCP-style) while held after token 201.
                    cancel = post_json(
                        client,
                        fixture.base_url + f"/runs/{rid3}/cancel",
                        {"request_id": "detach-cancel-1"},
                        headers=fixture.headers(**{"Content-Type": "application/json"}),
                    )
                    self.assertEqual(cancel.status_code, 200)
                    final3 = wait_chat_read(client, fixture, rid3, lambda v: v["terminal"], timeout=8.0)
                    self.assertEqual(final3["state"], "cancelled")
                    self.assertEqual(final3["deltas"], [])
                    self.assertFalse(final3["delivery_complete"])
                    self.assertTrue(any(e["kind"] == "state" and e["payload"]["state"] == "cancelled" for e in _events(client, fixture, rid3, after="0")["items"]))
                    time.sleep(0.4)
                    self.assertEqual(_chat_read(client, fixture, rid3)["state"], "cancelled")
                    self.assertEqual(len(fake_iq_processes()), 0)
                    ledger = ledger_entries(fixture.ledger_path)
                    self.assertEqual(len(ledger), 3)
                    self.assertTrue(all(entry["gen_count"] == 1 for entry in ledger))
                    self.assertTrue(all(entry["reaped"] for entry in ledger))
                finally:
                    client.close()


        # Held after token 201: detach read/SSE must not cancel; cancel targets exactly that generation.
        with temp_workdir("q166-after-201-cancel-") as td:
            with start_chat_fixture(td, iq_fake_mode="barrier") as fixture:
                client, csrf = _session_client(fixture)
                try:
                    payload = chat_payload("Cancel after 201", max_tokens=2)
                    arm = _arm_session(client, fixture, csrf, "after-201-1", payload)
                    self.assertEqual(arm.status_code, 200)
                    started = post_json(
                        client,
                        fixture.base_url + "/chat/runs",
                        chat_start_body("after-201-1", arm.json()["arm_handle"], payload),
                        headers={
                            "X-Q4SM-Diag-Capability": fixture.capability,
                            "Authorization": f"Bearer {fixture.chat_token}",
                        },
                    )
                    self.assertEqual(started.status_code, 202, started.text)
                    rid = started.json()["run"]["run_id"]
                    held = wait_chat_read(
                        client,
                        fixture,
                        rid,
                        lambda v: bool(v["deltas"]) and v["deltas"][0]["token_ids"] == [201],
                        timeout=6.0,
                    )
                    self.assertFalse(held["terminal"])
                    self.assertFalse(held["delivery_complete"])
                    # Reading/SSE detach does not cancel.
                    with client.stream("GET", fixture.base_url + f"/runs/{rid}/stream", headers=fixture.headers()) as sse:
                        self.assertEqual(sse.status_code, 200)
                        for chunk in sse.iter_bytes():
                            if chunk:
                                break
                    time.sleep(0.25)
                    snap = client.get(fixture.base_url + f"/runs/{rid}", headers=fixture.headers()).json()
                    self.assertFalse(snap["terminal"])
                    # Cancel while after-201 held; no 202 may ever appear.
                    cancel = post_json(
                        client,
                        fixture.base_url + f"/runs/{rid}/cancel",
                        {"request_id": "after-201-cancel-1"},
                        headers=fixture.headers(**{"Content-Type": "application/json"}),
                    )
                    self.assertEqual(cancel.status_code, 200)
                    final = wait_chat_read(client, fixture, rid, lambda v: v["terminal"], timeout=8.0)
                    self.assertEqual(final["state"], "cancelled")
                    self.assertEqual([d["token_ids"] for d in final["deltas"]], [[201]])
                    self.assertFalse(final["delivery_complete"])
                    self.assertFalse(final["complete"])
                    self.assertEqual(final["finish_reason"], "cancelled")
                    result = client.get(fixture.base_url + f"/runs/{rid}/result", headers=fixture.headers()).json()
                    self.assertEqual(result["result"]["state"], "cancelled")
                    self.assertEqual(result["result"]["output_ids"], [201])
                    time.sleep(0.3)
                    self.assertEqual(_chat_read(client, fixture, rid)["state"], "cancelled")
                    wait_until(lambda: not fake_iq_processes(), timeout=5.0, label="after-201 child reaped")
                    ledger = ledger_entries(fixture.ledger_path)
                    self.assertEqual(len(ledger), 1)
                    self.assertEqual(ledger[0]["gen_count"], 1)
                    self.assertTrue(ledger[0]["reaped"])
                finally:
                    client.close()


class ClientParityTests(unittest.TestCase):
    def test_actual_sdk_mcp_cli_http_binding_parity_cursor_replay_and_live_observation(self) -> None:
        with temp_workdir("q166-mcp-") as td:
            with start_chat_fixture(td, iq_fake_mode="barrier") as fixture:
                client, csrf = _session_client(fixture)
                try:
                    payload = chat_payload("MCP parity prompt", max_tokens=2)
                    args_arm = {
                        **chat_arm_body("mcp-1", payload),
                    }

                    async def scenario() -> dict[str, Any]:
                        out: dict[str, Any] = {}
                        async with stdio_client(mcp_params(fixture)) as (read_stream, write_stream):
                            async with ClientSession(read_stream, write_stream) as mcp:
                                await mcp.initialize()
                                tools = await mcp.list_tools()
                                names = [t.name for t in tools.tools]
                                self.assertEqual(
                                    names,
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
                                out["tool_names"] = names
                                caps = await mcp.call_tool("diag_v1_capabilities", {})
                                self.assertFalse(caps.isError)
                                http_caps = client.get(fixture.base_url + "/capabilities", headers=fixture.headers()).json()
                                self.assertEqual(canonical_digest(caps.structuredContent), canonical_digest(http_caps))
                                arm_res = await mcp.call_tool("diag_v1_chat_arm", args_arm)
                                self.assertFalse(arm_res.isError, arm_res.structuredContent)
                                arm = arm_res.structuredContent
                                self.assertEqual(arm["profile_id"], m.CHAT_PROFILE_ID)
                                self.assertEqual(arm["payload_sha256"], payload_digest(payload))
                                start_args = chat_start_body("mcp-1", arm["arm_handle"], payload)
                                start_res = await mcp.call_tool("diag_v1_chat_start", start_args)
                                self.assertFalse(start_res.isError, start_res.structuredContent)
                                started = start_res.structuredContent
                                rid = started["binding"]["run_id"]
                                out["started"] = started
                                # Wait for token 201 position 3 while held before DONE.
                                def held_events() -> dict[str, Any] | None:
                                    page = client.get(
                                        fixture.base_url + f"/runs/{rid}/events",
                                        headers=fixture.headers(),
                                        params={"after": "0", "limit": "64", "wait_ms": "50"},
                                    ).json()
                                    tokens = [e for e in page["items"] if e["kind"] == "token"]
                                    return page if tokens and tokens[0]["payload"]["position"] == 3 else None

                                page = wait_until(held_events, timeout=6.0, label="MCP held token 201")
                                self.assertFalse(any(e["kind"] == "state" and e["payload"]["terminal"] for e in page["items"]))
                                mcp_events = await mcp.call_tool(
                                    "diag_v1_events_read",
                                    {"run_id": rid, "after": "0", "limit": 64, "wait_ms": 0},
                                )
                                self.assertFalse(mcp_events.isError)
                                self.assertEqual(canonical_digest(mcp_events.structuredContent), canonical_digest(page))
                                mcp_read_held = await mcp.call_tool(
                                    "diag_v1_chat_read",
                                    {"run_id": rid, "after": "0", "limit": 64},
                                )
                                self.assertFalse(mcp_read_held.isError)
                                self.assertEqual(mcp_read_held.structuredContent["deltas"][0]["token_ids"], [201])
                                self.assertFalse(mcp_read_held.structuredContent["terminal"])
                                self.assertFalse(mcp_read_held.structuredContent["delivery_complete"])
                                http_read_held = _chat_read(client, fixture, rid)
                                self.assertEqual(canonical_digest(http_read_held), canonical_digest(mcp_read_held.structuredContent))
                                cli_read_held = run_cli(fixture, "chat-read", rid)
                                self.assertEqual(cli_read_held.returncode, 0, cli_read_held.stderr)
                                self.assertEqual(canonical_digest(json.loads(cli_read_held.stdout)), canonical_digest(http_read_held))
                                out["held_events"] = page
                                out["held_read"] = http_read_held
                                # Release barrier; await terminal through MCP and CLI/HTTP parity.
                                (fixture.runtime_dir / "iq-test-barrier").write_text("release\n", encoding="utf-8")

                                def complete_read() -> dict[str, Any] | None:
                                    r = client.get(fixture.base_url + f"/chat/runs/{rid}", headers=fixture.headers())
                                    data = r.json()
                                    return data if data.get("complete") else None

                                final_http = wait_until(complete_read, timeout=8.0, label="MCP run complete")
                                final_mcp = await mcp.call_tool("diag_v1_chat_read", {"run_id": rid, "after": "0", "limit": 64})
                                self.assertFalse(final_mcp.isError)
                                self.assertEqual(canonical_digest(final_mcp.structuredContent), canonical_digest(final_http))
                                # Cursor replay pages parity over HTTP/CLI/MCP.
                                paged_http = _chat_read(client, fixture, rid, after="1", limit="1")
                                self.assertEqual([d["seq"] for d in paged_http["deltas"]], ["2"])
                                paged_mcp = await mcp.call_tool("diag_v1_chat_read", {"run_id": rid, "after": "1", "limit": 1})
                                self.assertFalse(paged_mcp.isError)
                                self.assertEqual(canonical_digest(paged_mcp.structuredContent), canonical_digest(paged_http))
                                paged_cli = run_cli(fixture, "chat-read", rid, "--after", "1", "--limit", "1")
                                self.assertEqual(paged_cli.returncode, 0, paged_cli.stderr)
                                self.assertEqual(canonical_digest(json.loads(paged_cli.stdout)), canonical_digest(paged_http))
                                final_events_mcp = await mcp.call_tool(
                                    "diag_v1_events_read",
                                    {"run_id": rid, "after": "0", "limit": 64, "wait_ms": 0},
                                )
                                final_events_http = _events(client, fixture, rid, after="0", limit="64")
                                self.assertEqual(canonical_digest(final_events_mcp.structuredContent), canonical_digest(final_events_http))
                                final_result_mcp = await mcp.call_tool("diag_v1_result_read", {"run_id": rid})
                                final_result_http = client.get(fixture.base_url + f"/runs/{rid}/result", headers=fixture.headers()).json()
                                self.assertEqual(canonical_digest(final_result_mcp.structuredContent), canonical_digest(final_result_http))
                                out["final_http"] = final_http
                                out["final_events"] = final_events_http
                                out["final_result"] = final_result_http
                                # CLI arm/start path with separate runtime chat credential.
                                cli_arm = run_cli(
                                    fixture,
                                    "chat-arm",
                                    "--request-id",
                                    "cli-1",
                                    "--text",
                                    "CLI prompt",
                                    "--max-tokens",
                                    "2",
                                )
                                self.assertEqual(cli_arm.returncode, 0, cli_arm.stderr)
                                cli_arm_data = json.loads(cli_arm.stdout)
                                cli_start = run_cli(
                                    fixture,
                                    "chat-start",
                                    "--request-id",
                                    "cli-1",
                                    "--arm-handle",
                                    cli_arm_data["arm_handle"],
                                    "--text",
                                    "CLI prompt",
                                    "--max-tokens",
                                    "2",
                                )
                                self.assertEqual(cli_start.returncode, 0, cli_start.stderr)
                                cli_start_data = json.loads(cli_start.stdout)
                                self.assertEqual(cli_start_data["binding"]["request_id"], "cli-1")
                                cli_rid = cli_start_data["run"]["run_id"]
                                final_cli = wait_until(
                                    lambda: (
                                        lambda d: d if d.get("complete") else None
                                    )(_chat_read(client, fixture, cli_rid)),
                                    timeout=8.0,
                                    label="CLI run complete",
                                )
                                self.assertEqual(final_cli["binding"]["binding_adapter"], "typed_start")
                                self.assertEqual(final_cli["deltas"][0]["token_ids"], [201])
                                return out

                    result = anyio.run(scenario)
                    self.assertEqual(result["final_http"]["state"], "succeeded")
                    self.assertEqual(result["final_http"]["delivery_status"], "complete")
                    self.assertTrue(result["final_http"]["delivery_complete"])
                    self.assertTrue(result["final_http"]["complete"])
                    self.assertEqual(result["final_result"]["result"]["output_ids"], [201, 202])
                    self.assertEqual(
                        [e["kind"] for e in result["final_events"]["items"]],
                        ["state", "state", "token", "token", "state"],
                    )
                    # One real child GEN for the MCP run plus one for the later CLI run; no extra launches.
                    ledger = ledger_entries(fixture.ledger_path)
                    self.assertEqual(len(ledger), 2)
                    self.assertTrue(all(entry["gen_count"] == 1 and entry["reaped"] for entry in ledger))
                    self.assertEqual(len(fake_iq_processes()), 0)
                finally:
                    client.close()


    def test_actual_sdk_mcp_cancel_of_browser_started_held_run_and_fresh_admission(self) -> None:
        with temp_workdir("q166-mcp-cancel-") as td:
            with start_chat_fixture(td, iq_fake_mode="barrier") as fixture:
                client, csrf = _session_client(fixture)
                try:
                    payload = chat_payload("Browser start MCP cancel", max_tokens=2)
                    arm = _arm_session(client, fixture, csrf, "browser-mcp-cancel-1", payload)
                    self.assertEqual(arm.status_code, 200)
                    handle = arm.json()["arm_handle"]
                    headers = {
                        **fixture.chat_headers(),
                        "Content-Type": "application/json",
                        "X-Q4SM-Chat-Arm": handle,
                    }
                    body = json.dumps(payload, separators=(",", ":")).encode()
                    result: dict[str, Any] = {}

                    def stream_request() -> None:
                        with httpx.Client(base_url=fixture.origin, trust_env=False, timeout=15.0) as c:
                            with c.stream("POST", "/v1/chat/completions", headers=headers, content=body) as r:
                                result["status"] = r.status_code
                                result["headers"] = {k.lower(): v for k, v in r.headers.items()}
                                result["raw"] = b"".join(r.iter_bytes())

                    thread = threading.Thread(target=stream_request)
                    thread.start()
                    rid = None
                    deadline = time.monotonic() + 8.0
                    while time.monotonic() < deadline:
                        runs = client.get(fixture.base_url + "/runs", headers=fixture.headers()).json()["items"]
                        if runs:
                            candidate = runs[0]["run_id"]
                            read = _chat_read(client, fixture, candidate)
                            if read["deltas"] and read["deltas"][0]["token_ids"] == [201]:
                                rid = candidate
                                break
                        time.sleep(0.04)
                    self.assertIsNotNone(rid, "browser-like HTTP stream held after token 201")

                    async def mcp_cancel() -> dict[str, Any]:
                        async with stdio_client(mcp_params(fixture)) as (read_stream, write_stream):
                            async with ClientSession(read_stream, write_stream) as session:
                                await session.initialize()
                                cancel_args = {"run_id": rid, "request_id": "mcp-cancel-browser-1"}
                                cancelled = await session.call_tool("diag_v1_run_cancel", cancel_args)
                                self.assertFalse(cancelled.isError, cancelled.structuredContent)
                                deadline2 = time.monotonic() + 8.0
                                snap = cancelled.structuredContent
                                while time.monotonic() < deadline2:
                                    st = await session.call_tool("diag_v1_run_status", {"run_id": rid})
                                    snap = st.structuredContent
                                    if snap["terminal"]:
                                        break
                                    await anyio.sleep(0.05)
                                self.assertTrue(snap["terminal"])
                                self.assertEqual(snap["state"], "cancelled")
                                res = await session.call_tool("diag_v1_result_read", {"run_id": rid})
                                self.assertFalse(res.isError)
                                self.assertEqual(res.structuredContent["result"]["state"], "cancelled")
                                self.assertEqual(res.structuredContent["result"]["output_ids"], [201])
                                ev = await session.call_tool(
                                    "diag_v1_events_read",
                                    {"run_id": rid, "after": "0", "limit": 64, "wait_ms": 0},
                                )
                                items = ev.structuredContent["items"]
                                self.assertEqual([e["payload"]["token_id"] for e in items if e["kind"] == "token"], [201])
                                terminals = [e for e in items if e["kind"] == "state" and e["payload"]["terminal"]]
                                self.assertEqual(len(terminals), 1)
                                self.assertEqual(terminals[0]["payload"]["state"], "cancelled")
                                return {"snapshot": snap, "result": res.structuredContent}

                    mcp_result = anyio.run(mcp_cancel)
                    thread.join(timeout=8.0)
                    self.assertFalse(thread.is_alive())
                    self.assertEqual(result["status"], 200)
                    self.assertNotIn(b" world", result["raw"])
                    self.assertNotIn(b"data: [DONE]", result["raw"])
                    final = wait_chat_read(client, fixture, rid, lambda v: v["terminal"], timeout=8.0)
                    self.assertEqual(final["state"], "cancelled")
                    self.assertEqual(final["deltas"][0]["token_ids"], [201])
                    self.assertFalse(final["delivery_complete"])
                    self.assertFalse(final["complete"])
                    wait_until(lambda: not fake_iq_processes(), timeout=5.0, label="MCP cancelled child reaped")
                    self.assertEqual(mcp_result["snapshot"]["state"], "cancelled")
                    ledger = ledger_entries(fixture.ledger_path)
                    self.assertEqual(len(ledger), 1)
                    self.assertEqual(ledger[0]["gen_count"], 1)
                    self.assertTrue(ledger[0]["reaped"])
                    # Fresh admission after cancellation.
                    (fixture.runtime_dir / "iq-test-barrier").write_text("release\n", encoding="utf-8")
                    payload2 = chat_payload("Fresh after MCP cancel", max_tokens=2)
                    arm2 = _arm_session(client, fixture, csrf, "browser-mcp-cancel-2", payload2)
                    self.assertEqual(arm2.status_code, 200)
                    status2, headers2, raw2 = _proxy_chat(client, fixture, arm2.json()["arm_handle"], payload2)
                    self.assertEqual(status2, 200, raw2[:300])
                    self.assertIn(b"data: [DONE]", raw2)
                    wait_until(
                        lambda: _chat_read(client, fixture, headers2["x-q4sm-run-id"])["complete"],
                        timeout=6.0,
                        label="fresh admission after MCP cancel complete",
                    )
                    self.assertEqual(len(ledger_entries(fixture.ledger_path)), 2)
                finally:
                    client.close()


if __name__ == "__main__":
    unittest.main()
