"""Browser orchestration for Fox blocker 1 entry-point regressions.

Covers delayed binding lookup fail-closed, restored saved reply against a fresh
journal (missing binding, reused run id with mismatched immutable binding), and
intentional direct selection/cancel of the new run B. Headless Chromium at
390 px only; disposable loopback fixtures; no model, GPU or external network.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx

from diagnostics.tests.harness.support import (
    PREVIEW_PORTS,
    free_loopback_port,
    node_binary,
    start_chrome,
    stop_chrome,
)
from diagnostics.tests.q166.support import (
    chat_payload,
    chat_start_body,
    issue_arm_http,
    ledger_entries,
    post_json,
    start_chat_fixture,
    wait_chat_read,
)
from diagnostics.tests.slice.support import (
    REPO_ROOT,
    fake_iq_processes,
    temp_workdir,
    wait_until,
)

SCRIPT = REPO_ROOT / "web/tests/diagnostics/chat_binding_fox_regression_cdp.mjs"


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _node_args(
    *,
    mode: str,
    debug_port: int,
    origin: str,
    sync_dir: Path,
    chat_token: str,
    barrier_file: Path | None = None,
) -> list[str]:
    args = [
        node_binary(),
        str(SCRIPT),
        "--mode",
        mode,
        "--cdp-port",
        str(debug_port),
        "--url",
        origin,
        "--sync-dir",
        str(sync_dir),
        "--chat-token",
        chat_token,
    ]
    if barrier_file is not None:
        args.extend(["--barrier-file", str(barrier_file)])
    return args


def _run_node_sync(args: list[str], *, label: str, timeout: float = 45.0) -> tuple[dict[str, Any], str]:
    proc = subprocess.run(
        args,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"{label} CDP failed rc={proc.returncode}: {proc.stderr[-2500:]} {proc.stdout[-2000:]}"
        )
    if "FOX_BROWSER_MODE_PASS:" not in proc.stdout:
        raise AssertionError(f"{label} CDP missing pass marker: {proc.stdout[-2000:]}")
    return {}, proc.stdout


def run_fox_browser_regression(evidence_dir: Path | None = None) -> dict[str, Any]:
    if evidence_dir is not None:
        evidence_dir.mkdir(parents=True, exist_ok=True)
    delayed_summary: dict[str, Any] = {}
    replacement_summary: dict[str, Any] = {}
    delayed_stdout = ""
    send_stdout = ""
    replacement_stdout = ""
    cleanup_delayed: dict[str, Any] = {}
    cleanup_replacement: dict[str, Any] = {}
    with temp_workdir("q166-fox-entry-") as td:
        # ---------------------------------------------------------- delayed lookup
        delayed_dir = td / "delayed"
        delayed_dir.mkdir()
        sync_delayed = delayed_dir / "sync"
        sync_delayed.mkdir()
        debug_port = free_loopback_port(PREVIEW_PORTS)
        with start_chat_fixture(delayed_dir, iq_fake_mode="barrier") as fixture:
            chrome = start_chrome(delayed_dir / "chrome-profile", debug_port)
            cp: subprocess.CompletedProcess[str] | None = None
            try:
                _, delayed_stdout = _run_node_sync(
                    _node_args(
                        mode="delayed",
                        debug_port=debug_port,
                        origin=fixture.origin,
                        sync_dir=sync_delayed,
                        chat_token=fixture.chat_token,
                        barrier_file=fixture.iq_barrier_file,
                    ),
                    label="delayed lookup",
                )
                delayed = json.loads((sync_delayed / "delayed.json").read_text(encoding="utf-8"))
                binding = delayed["binding"]
                pending = delayed["pending"]
                still_pending = delayed["still_pending"]
                verified = delayed["verified"]
                assert pending["gate"] == "pending"
                assert still_pending["gate"] == "pending"
                assert pending["cancelDisabled"] is True
                assert still_pending["cancelDisabled"] is True
                assert not pending["hasSnapshot"] and not still_pending["hasSnapshot"]
                assert not pending["hasChatBinding"] and not still_pending["hasChatBinding"]
                assert not pending["token3"] and not still_pending["token3"]
                assert not pending["hasEventsTable"] and not still_pending["hasEventsTable"]
                assert not pending["hasResultState"] and not still_pending["hasResultState"]
                assert verified["gate"] is None
                assert verified["snapshotRunId"] == binding["runId"]
                assert verified["chatBindingId"] == binding["chatId"]
                assert "201" in verified["token3"]
                assert verified["cancelDisabled"] is False
                for marker in (
                    "request=true",
                    "chat=true",
                    "profile_generation=true",
                    "profile_digest=true",
                ):
                    assert marker in verified["match"]
                assert delayed["verified"]["layout"] == "sheet"
                cancel_capture = delayed["cancel_capture"]
                assert cancel_capture["status"] == 200
                expected_headers = {
                    "x-q4sm-expected-chat-id": "chat_completion_id",
                    "x-q4sm-expected-request-id": "request_id",
                    "x-q4sm-expected-profile-id": "profile_id",
                    "x-q4sm-expected-profile-generation": "profile_generation",
                    "x-q4sm-expected-profile-sha256": "profile_sha256",
                    "x-q4sm-expected-capture-preset": "capture_preset",
                    "x-q4sm-expected-payload-sha256": "payload_sha256",
                }
                ledger = ledger_entries(fixture.ledger_path)
                with httpx.Client(base_url=fixture.origin, trust_env=False, timeout=10) as client:
                    final = wait_chat_read(
                        client,
                        fixture,
                        binding["runId"],
                        lambda v: v["terminal"]
                        and v["delivery_status"] in ("cancelled", "incomplete", "failed"),
                        timeout=6.0,
                    )
                    assert final["state"] == "cancelled"
                    assert final["generation_state"] == "cancelled"
                    assert final["delivery_status"] in ("cancelled", "incomplete")
                    assert not final["delivery_complete"]
                    for header, field in expected_headers.items():
                        assert cancel_capture["headers"].get(header) == final["binding"][field], (
                            header,
                            cancel_capture["headers"].get(header),
                            final["binding"][field],
                        )
                    result = client.get(
                        fixture.base_url + f"/runs/{binding['runId']}/result",
                        headers=fixture.headers(),
                    ).json()
                    assert result["result"]["state"] == "cancelled"
                    assert result["result"]["output_ids"] == [201]
                    events = client.get(
                        fixture.base_url + f"/runs/{binding['runId']}/events",
                        headers=fixture.headers(),
                        params={"after": "0", "limit": 64, "wait_ms": 0},
                    ).json()
                    terminal_events = [
                        e
                        for e in events["items"]
                        if e["kind"] == "state" and e["payload"]["terminal"]
                    ]
                    assert len(terminal_events) == 1
                    assert terminal_events[0]["payload"]["state"] == "cancelled"
                wait_until(
                    lambda: len(ledger_entries(fixture.ledger_path)) == 1,
                    timeout=4.0,
                    label="delayed ledger",
                )
                ledger = ledger_entries(fixture.ledger_path)
                assert len(ledger) == 1, ledger
                assert ledger[0]["gen_count"] == 1 and ledger[0]["reaped"] is True
                delayed_summary = {
                    "binding": binding,
                    "pending": pending,
                    "still_pending": still_pending,
                    "verified": verified,
                    "cancel_capture": cancel_capture,
                    "final": final,
                    "result": result,
                    "ledger": ledger,
                }
                if evidence_dir is not None:
                    (evidence_dir / "delayed-cdp.log").write_text(delayed_stdout, encoding="utf-8")
                    _write_json(evidence_dir / "delayed-result.json", delayed_summary)
            finally:
                cleanup_delayed = stop_chrome(chrome, delayed_dir / "chrome-profile")
        wait_until(
            lambda: not fake_iq_processes(), timeout=4.0, label="delayed fake child reaped"
        )

        # ------------------------------------- restored reply + replacement journal
        replacement_dir = td / "replacement"
        replacement_dir.mkdir()
        a_dir = replacement_dir / "a"
        b_dir = replacement_dir / "b"
        a_dir.mkdir()
        b_dir.mkdir()
        sync_replace = replacement_dir / "sync"
        sync_replace.mkdir()
        debug_port2 = free_loopback_port(PREVIEW_PORTS)
        chrome_profile = replacement_dir / "chrome-profile"
        chrome2 = start_chrome(chrome_profile, debug_port2)
        try:
            with start_chat_fixture(a_dir, iq_fake_mode="normal") as fixture_a:
                a_port = fixture_a.port
                _, send_stdout = _run_node_sync(
                    _node_args(
                        mode="send-restored",
                        debug_port=debug_port2,
                        origin=fixture_a.origin,
                        sync_dir=sync_replace,
                        chat_token=fixture_a.chat_token,
                    ),
                    label="send restored reply",
                )
                assistant = json.loads(
                    (sync_replace / "assistant.json").read_text(encoding="utf-8")
                )
                assert assistant["runId"] == "run_000000000001"
                assert assistant["chatId"].startswith("chatcmpl-")
            wait_until(
                lambda: not fake_iq_processes(),
                timeout=4.0,
                label="fixture A child reaped",
            )
            with start_chat_fixture(
                b_dir,
                port=a_port,
                iq_fake_mode="barrier",
                profile_generation="other-gen",
            ) as fixture_b:
                proc = subprocess.Popen(
                    _node_args(
                        mode="replacement",
                        debug_port=debug_port2,
                        origin=fixture_b.origin,
                        sync_dir=sync_replace,
                        chat_token=fixture_b.chat_token,
                    ),
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                try:
                    try:
                        wait_until(
                            lambda: (sync_replace / "missing_verified.json").is_file(),
                            timeout=25.0,
                            label="missing binding verified",
                        )
                    except Exception:
                        if proc.poll() is not None:
                            out, err = proc.communicate(timeout=5)
                            raise AssertionError(
                                f"replacement CDP exited early rc={proc.returncode}: {err[-2500:]} {out[-1800:]}"
                            )
                        raise
                    if proc.poll() is not None:
                        out, err = proc.communicate(timeout=5)
                        raise AssertionError(
                            f"replacement CDP exited before B start rc={proc.returncode}: {err[-2500:]} {out[-1800:]}"
                        )
                    with httpx.Client(
                        base_url=fixture_b.origin, trust_env=False, timeout=12.0
                    ) as client:
                        payload_b = chat_payload("separate turn")
                        arm_b = issue_arm_http(
                            client,
                            fixture_b,
                            "run-on-new-fixture",
                            payload_b,
                            arm_overrides={"profile_generation": "other-gen"},
                        )
                        assert arm_b.status_code == 200, arm_b.text
                        start_b = post_json(
                            client,
                            fixture_b.base_url + "/chat/runs",
                            chat_start_body(
                                "run-on-new-fixture", arm_b.json()["arm_handle"], payload_b
                            ),
                            headers=fixture_b.headers(
                                **{
                                    "X-Q4SM-Chat-Authorization": "Bearer "
                                    + fixture_b.chat_token
                                }
                            ),
                        )
                        assert start_b.status_code == 202, start_b.text
                        binding_b = start_b.json()["binding"]
                        rid_b = binding_b["run_id"]
                        chat_b = binding_b["chat_completion_id"]
                        req_b = binding_b["request_id"]
                        assert rid_b == assistant["runId"]
                        assert chat_b != assistant["chatId"]
                        assert req_b != assistant["requestId"]
                        assert binding_b["profile_generation"] == "other-gen"
                        wait_chat_read(
                            client,
                            fixture_b,
                            rid_b,
                            lambda d: len(d["deltas"]) > 0,
                            timeout=8.0,
                        )
                        _write_json(
                            sync_replace / "b_started.json",
                            {
                                "run_id": rid_b,
                                "chat_id": chat_b,
                                "request_id": req_b,
                                "profile_generation": binding_b["profile_generation"],
                                "profile_sha256": binding_b["profile_sha256"],
                                "capture_preset": binding_b["capture_preset"],
                                "payload_sha256": binding_b["payload_sha256"],
                            },
                        )
                        try:
                            wait_until(
                                lambda: (sync_replace / "stale_locked.json").is_file(),
                                timeout=25.0,
                                label="stale inspect locked",
                            )
                        except Exception:
                            if proc.poll() is not None:
                                out, err = proc.communicate(timeout=5)
                                raise AssertionError(
                                    f"replacement CDP exited during stale check rc={proc.returncode}: {err[-2500:]} {out[-1800:]}"
                                )
                            raise
                        if proc.poll() is not None:
                            out, err = proc.communicate(timeout=5)
                            raise AssertionError(
                                f"replacement CDP exited before direct B rc={proc.returncode}: {err[-2500:]} {out[-1800:]}"
                            )
                        # Stale saved-reply Inspect must leave B running and untouched.
                        snap_b = client.get(
                            fixture_b.base_url + f"/runs/{rid_b}",
                            headers=fixture_b.headers(),
                        )
                        assert snap_b.status_code == 200
                        assert snap_b.json()["state"] == "running"
                        assert snap_b.json()["terminal"] is False
                        chat_b_live = client.get(
                            fixture_b.base_url + f"/chat/runs/{rid_b}",
                            headers=fixture_b.headers(),
                        )
                        assert chat_b_live.status_code == 200
                        live_b = chat_b_live.json()
                        assert live_b["state"] == "running"
                        assert live_b["terminal"] is False
                        assert [d["token_ids"] for d in live_b["deltas"]] == [[201]]
                        _write_json(
                            sync_replace / "stale_continue.json",
                            {"confirmed_running": True},
                        )
                        # Wait for node to finish direct selection/cancel.
                        try:
                            out, err = proc.communicate(timeout=45)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            out, err = proc.communicate(timeout=5)
                            raise AssertionError(
                                f"replacement CDP timeout: {err[-2500:]} {out[-1800:]}"
                            )
                        if proc.returncode != 0:
                            raise AssertionError(
                                f"replacement CDP failed rc={proc.returncode}: {err[-2500:]} {out[-1800:]}"
                            )
                        if "FOX_BROWSER_MODE_PASS:replacement" not in out:
                            raise AssertionError(
                                f"replacement CDP missing pass marker: {out[-2000:]}"
                            )
                        replacement_stdout = out
                        replacement = json.loads(
                            (sync_replace / "replacement.json").read_text(encoding="utf-8")
                        )
                        missing = replacement["missing"]
                        stale = replacement["stale"]
                        stale_recheck = replacement["stale_recheck"]
                        for label, state in (
                            ("missing", missing),
                            ("stale", stale),
                            ("stale recheck", stale_recheck),
                        ):
                            assert state["gate"] == "mismatch", (label, state)
                            assert state["cancelDisabled"] is True, (label, state)
                            for hidden in (
                                "hasSnapshot",
                                "token3",
                                "hasChatBinding",
                                "hasEventsTable",
                                "hasResultState",
                            ):
                                assert not state[hidden], (label, hidden, state)
                        assert "could not be verified" in missing["gateText"]
                        assert replacement["restored"]["runId"] == assistant["runId"]
                        assert replacement["restored"]["chatId"] == assistant["chatId"]
                        assert replacement["restored"]["requestId"] == assistant["requestId"]
                        meta = replacement["restored_meta"]
                        assert meta["profileId"] and meta["profileGeneration"]
                        assert len(meta["profileSha256"]) == 64
                        assert meta["capturePreset"] and len(meta["payloadSha256"]) == 64
                        direct_before = replacement["direct_before"]
                        direct_after = replacement["direct_after"]
                        assert direct_before["gate"] is None
                        assert direct_before["snapshotRunId"] == rid_b
                        assert "201" in direct_before["token3"]
                        assert direct_before["chatBindingId"] == chat_b
                        assert direct_before["chatBindingRequestId"] == req_b
                        assert direct_before["cancelDisabled"] is False
                        assert direct_after["state"] == "cancelled"
                        assert direct_after["terminal"] == "true"
                        assert direct_after["resultState"] == "cancelled"
                        assert "201" in direct_after["resultOutputIds"]
                        assert "202" not in direct_after["resultOutputIds"]
                        # Node's intentional direct selection cancelled B exactly once.
                        final_b = wait_chat_read(
                            client,
                            fixture_b,
                            rid_b,
                            lambda v: v["terminal"],
                            timeout=8.0,
                        )
                        assert final_b["state"] == "cancelled"
                        assert final_b["generation_state"] == "cancelled"
                        assert final_b["delivery_status"] == "cancelled"
                        assert not final_b["delivery_complete"]
                        assert [d["token_ids"] for d in final_b["deltas"]] == [[201]]
                        result_b = client.get(
                            fixture_b.base_url + f"/runs/{rid_b}/result",
                            headers=fixture_b.headers(),
                        ).json()
                        assert result_b["result"]["state"] == "cancelled"
                        assert result_b["result"]["output_ids"] == [201]
                        events_b = client.get(
                            fixture_b.base_url + f"/runs/{rid_b}/events",
                            headers=fixture_b.headers(),
                            params={"after": "0", "limit": 64, "wait_ms": 0},
                        ).json()
                        terminal_events = [
                            e
                            for e in events_b["items"]
                            if e["kind"] == "state" and e["payload"]["terminal"]
                        ]
                        assert len(terminal_events) == 1
                        assert terminal_events[0]["payload"]["state"] == "cancelled"
                        ledger_b = ledger_entries(fixture_b.ledger_path)
                        assert len(ledger_b) == 1, ledger_b
                        assert ledger_b[0]["gen_count"] == 1
                        assert ledger_b[0]["reaped"] is True
                        replacement_summary = {
                            "assistant": assistant,
                            "missing": missing,
                            "stale": stale,
                            "stale_recheck": stale_recheck,
                            "b_started": replacement["b_started"],
                            "direct_before": direct_before,
                            "direct_after": direct_after,
                            "ledger": ledger_b,
                        }
                        if evidence_dir is not None:
                            (evidence_dir / "replacement-send-cdp.log").write_text(
                                send_stdout, encoding="utf-8"
                            )
                            (evidence_dir / "replacement-cdp.log").write_text(
                                replacement_stdout, encoding="utf-8"
                            )
                            _write_json(
                                evidence_dir / "replacement-result.json",
                                replacement_summary,
                            )
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        try:
                            proc.communicate(timeout=5)
                        except Exception:
                            pass
                    try:
                        fixture_b.iq_barrier_file.write_text("release\n", encoding="utf-8")
                    except Exception:
                        pass
        finally:
            cleanup_replacement = stop_chrome(chrome2, chrome_profile)
        wait_until(
            lambda: not fake_iq_processes(), timeout=4.0, label="replacement fake child reaped"
        )
    if evidence_dir is not None:
        _write_json(
            evidence_dir / "browser-fox-regression.json",
            {
                "delayed": delayed_summary,
                "replacement": replacement_summary,
                "cleanup_delayed": cleanup_delayed,
                "cleanup_replacement": cleanup_replacement,
            },
        )
    return {
        "delayed": delayed_summary,
        "replacement": replacement_summary,
        "delayed_stdout": delayed_stdout,
        "replacement_stdout": replacement_stdout,
        "cleanup_delayed": cleanup_delayed,
        "cleanup_replacement": cleanup_replacement,
    }
