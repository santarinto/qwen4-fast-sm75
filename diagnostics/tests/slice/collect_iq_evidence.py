"""Collect real-pipe IQ fake-child wire transcripts, lifecycle and browser/MCP evidence."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from diagnostics import models as m
from diagnostics.adapters.iq_stdio.profile import (
    IQ_PROTOCOL_SOURCE,
    offline_fake_iq_profile,
)
from diagnostics.adapters.iq_stdio.protocol import (
    CapsMessage,
    DoneMessage,
    ErrMessage,
    ReadyMessage,
    TokensMessage,
    format_gen,
)
from diagnostics.adapters.iq_stdio.transport import (
    IqFailure,
    IqStdioTransport,
)
from diagnostics.adapters.iq_stdio.worker import IqStdioWorker
from diagnostics.simulator import RunManager
from diagnostics.store import JournalStore
from diagnostics.tests.slice.browser_iq_handshake import run_browser_iq_handshake
from diagnostics.tests.slice.scripted_iq_harness import run_scripted_case
from diagnostics.tests.slice.support import temp_workdir, wait_until


def message_record(message: Any) -> dict[str, Any]:
    if isinstance(message, CapsMessage):
        return {"type": "CAPS", "caps": list(message.caps)}
    if isinstance(message, ReadyMessage):
        return {"type": "READY"}
    if isinstance(message, TokensMessage):
        return {"type": "T", "token_ids": list(message.token_ids)}
    if isinstance(message, DoneMessage):
        return {
            "type": "DONE",
            "completion_tokens": message.completion_tokens,
            "prefill_tps": message.prefill_tps,
            "decode_tps": message.decode_tps,
            "avg_accept": message.avg_accept,
        }
    if isinstance(message, ErrMessage):
        return {"type": "ERR", "message": message.message}
    return {"type": type(message).__name__}


def pid_gone(pid: int | None) -> bool:
    return bool(pid is None or not Path(f"/proc/{pid}").exists())


def wire_case(mode: str) -> dict[str, Any]:
    with temp_workdir(f"iq-evidence-wire-{mode}-") as td:
        transport = IqStdioTransport(offline_fake_iq_profile(mode=mode), td)
        messages: list[dict[str, Any]] = []
        error: dict[str, str] | None = None
        caps: list[str] = []
        pid: int | None = None
        try:
            transport.start()
            pid = transport.pid
            deadline = time.monotonic() + 3.0
            ready = False
            while not ready:
                message = transport.next_message(deadline, threading.Event(), threading.Event())
                messages.append(message_record(message))
                if isinstance(message, CapsMessage):
                    caps = list(message.caps)
                    transport.capabilities = message.caps
                elif isinstance(message, ReadyMessage):
                    ready = True
                elif isinstance(message, ErrMessage):
                    raise IqFailure("engine_err", message.message)
                else:
                    raise IqFailure("engine_protocol_error", "output before READY")
            command = format_gen([101, 102, 103], 2)
            transport.send_line(command)
            deadline = time.monotonic() + 3.0
            received_ids: list[int] = []
            while True:
                message = transport.next_message(deadline, threading.Event(), threading.Event())
                messages.append(message_record(message))
                if isinstance(message, TokensMessage):
                    received_ids.extend(message.token_ids)
                if isinstance(message, DoneMessage):
                    if message.completion_tokens != len(received_ids):
                        raise IqFailure(
                            "engine_count_mismatch",
                            f"DONE completion_tokens={message.completion_tokens} does not match received T IDs={len(received_ids)}",
                        )
                    break
                if isinstance(message, ErrMessage):
                    raise IqFailure("engine_err", message.message)
        except IqFailure as exc:
            error = {"code": exc.code, "message": exc.message}
        cleanup = transport.stop_and_reap(0.5)
        transcript = transport.transcript()
        wait_until(lambda: pid_gone(pid), timeout=2.0, label=f"wire cleanup {mode}")
        return {
            "mode": mode,
            "pid": pid,
            "caps": caps,
            "exception": error,
            "messages": messages,
            "cleanup": cleanup,
            "pid_gone": pid_gone(pid),
            "transcript": transcript,
        }


def make_request(request_id: str, ids: list[int], max_new: int, **limits: object) -> m.RunStartRequest:
    body: dict[str, Any] = {
        "request_id": request_id,
        "source": {
            "kind": "engine",
            "engine": "iq_stdio",
            "input_ids": ids,
            "max_new_tokens": max_new,
        },
        "preset": "raw_ids_v1",
    }
    if limits:
        body["limits"] = limits
    return m.RunStartRequest.model_validate(body)


def wait_terminal(store: JournalStore, run_id: str, timeout: float = 5.0) -> m.RunSnapshot:
    return wait_until(
        lambda: (snap if (snap := store.get_snapshot(run_id)).terminal else None),
        timeout=timeout,
        label=f"terminal {run_id}",
    )


def wait_token(store: JournalStore, run_id: str, token_id: int = 201, timeout: float = 4.0) -> None:
    def has_token() -> bool:
        page = store.get_events(m.EventsReadRequest(run_id=run_id, after="0", limit=64, wait_ms=0))
        return any(event.kind == "token" and event.payload.token_id == token_id for event in page.items)

    wait_until(has_token, timeout=timeout, label=f"token {token_id}")


def snapshot_record(store: JournalStore, run_id: str) -> dict[str, Any]:
    snapshot = store.get_snapshot(run_id)
    result = store.get_result(run_id)
    page = store.get_events(m.EventsReadRequest(run_id=run_id, after="0", limit=64, wait_ms=0))
    event_items = [event.model_dump(mode="json") for event in page.items]
    tokens = [event for event in event_items if event["kind"] == "token"]
    return {
        "run_id": run_id,
        "state": snapshot.state,
        "terminal": snapshot.terminal,
        "terminal_reason": snapshot.terminal_reason,
        "adapter": snapshot.descriptor.adapter,
        "mode": snapshot.descriptor.mode,
        "input_ids": snapshot.descriptor.input_ids,
        "coverage": snapshot.coverage.model_dump(mode="json"),
        "event_kinds": [event["kind"] for event in event_items],
        "token_ids": [event["payload"]["token_id"] for event in tokens],
        "token_positions": [event["payload"]["position"] for event in tokens],
        "token_observed_ns": [event["observed_ns"] for event in tokens],
        "result_state": getattr(result, "result", None).state if hasattr(result, "result") else None,
        "result_output_ids": getattr(result, "result", None).output_ids if hasattr(result, "result") else None,
        "result_tokens": [
            token.model_dump(mode="json") for token in getattr(result, "result", None).tokens
        ]
        if hasattr(result, "result")
        else [],
    }


def lifecycle_case(name: str, mode: str, *, ids: list[int], max_new: int, action: str, **limits: object) -> dict[str, Any]:
    with temp_workdir(f"iq-evidence-life-{name}-") as td:
        store = JournalStore(td)
        manager = RunManager(store, iq_profile=offline_fake_iq_profile(mode=mode))
        try:
            ref, _ = manager.start_run(make_request(f"life-{name}", ids, max_new, **limits))
            worker = manager._workers[ref.run_id]
            if action in ("cancel_ready", "cancel_generation", "cancel_drain", "cancel_no_caps", "cancel_deadline"):
                if action == "cancel_ready":
                    wait_until(
                        lambda: getattr(worker, "transport", None) is not None and worker.transport.pid is not None,
                        timeout=3.0,
                        label="spawn",
                    )
                else:
                    wait_token(store, ref.run_id, 201)
                pid = int(worker.transport.pid)
                started = time.monotonic()
                if action == "cancel_deadline":
                    final = wait_terminal(store, ref.run_id, timeout=4.0)
                else:
                    manager.cancel_run(m.RunCancelRequest(run_id=ref.run_id, request_id=f"cancel-{name}"))
                    final = wait_terminal(store, ref.run_id, timeout=4.0)
                elapsed = round(time.monotonic() - started, 3)
                worker.thread.join(timeout=2.0)
                if action == "shutdown":
                    pass
            elif action == "shutdown":
                wait_token(store, ref.run_id, 201)
                pid = int(worker.transport.pid)
                started = time.monotonic()
                manager.shutdown()
                elapsed = round(time.monotonic() - started, 3)
                final_state = store.get_snapshot(ref.run_id).state
                final = store.get_snapshot(ref.run_id)
            elif action == "release":
                wait_token(store, ref.run_id, 201)
                pid = int(worker.transport.pid)
                before = store.get_snapshot(ref.run_id)
                assert not before.terminal
                barrier = store.runtime_dir / "iq-test-barrier"
                barrier.write_text("release\n", encoding="utf-8")
                started = time.monotonic()
                final = wait_terminal(store, ref.run_id, timeout=5.0)
                elapsed = round(time.monotonic() - started, 3)
                worker.thread.join(timeout=2.0)
                pre_release = {
                    "state": before.state,
                    "terminal": before.terminal,
                    "high_seq": before.cursors.high_seq,
                }
            else:
                final = wait_terminal(store, ref.run_id, timeout=5.0)
                elapsed = 0.0
                pid = int(worker.transport.pid) if worker.transport and worker.transport.pid else None
                worker.thread.join(timeout=2.0)
            record = snapshot_record(store, ref.run_id)
            record.update(
                {
                    "case": name,
                    "action": action,
                    "elapsed_s": elapsed,
                    "child_pid": pid,
                    "child_pid_gone": pid_gone(pid),
                    "worker_thread_alive": bool(worker.thread and worker.thread.is_alive()),
                    "observations": worker.observations,
                }
            )
            if action == "release":
                record["before_release"] = pre_release
            if action == "shutdown":
                store.close()
                reopened = JournalStore(td)
                manager2 = RunManager(reopened)
                try:
                    interrupted = reopened.recover_interrupted()
                    record["shutdown_state_before_restart"] = final_state
                    record["recovered_interrupted"] = interrupted
                    record["after_restart"] = snapshot_record(reopened, ref.run_id)
                finally:
                    manager2.shutdown()
                    reopened.close()
            return record
        finally:
            manager.shutdown()
            try:
                store.close()
            except Exception:
                pass


def collect(evidence_dir: Path) -> dict[str, Any]:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    wire_modes = ["normal", "grouped", "split", "err", "crash", "malformed", "count_mismatch", "stderr_pressure"]
    wire = {mode: wire_case(mode) for mode in wire_modes}
    lifecycle = {
        "grouped_run": lifecycle_case("grouped", "grouped", ids=[101, 102, 103], max_new=2, action="complete"),
        "barrier_complete": lifecycle_case(
            "barrier-ok", "barrier", ids=[101, 102, 103], max_new=2, action="release"
        ),
        "cancel_ready": lifecycle_case("ready-cancel", "ready_stall", ids=[101], max_new=1, action="cancel_ready"),
        "cancel_generation": lifecycle_case(
            "generation-cancel", "barrier", ids=[101, 102, 103], max_new=2, action="cancel_generation"
        ),
        "timed_drain": lifecycle_case(
            "timed-drain",
            "drain_stall",
            ids=[101, 102, 103],
            max_new=2,
            action="cancel_drain",
            cleanup_grace_ms=100,
            deadline_ms=4000,
        ),
        "no_cancel_caps": lifecycle_case(
            "no-cancel",
            "no_cancel",
            ids=[101, 102],
            max_new=1,
            action="cancel_no_caps",
            cleanup_grace_ms=100,
            deadline_ms=4000,
        ),
        "deadline": lifecycle_case(
            "deadline",
            "barrier",
            ids=[101, 102, 103],
            max_new=2,
            action="cancel_deadline",
            deadline_ms=250,
            cleanup_grace_ms=100,
        ),
        "shutdown_restart": lifecycle_case(
            "shutdown",
            "barrier",
            ids=[101, 102, 103],
            max_new=2,
            action="shutdown",
        ),
    }
    scripted_cases = {
        "precommand_full": run_scripted_case("precommand_full", fresh_clean_start=True),
        "precommand_partial": run_scripted_case("precommand_partial", fresh_clean_start=True),
        "suffix_token": run_scripted_case("suffix_token", fresh_clean_start=True),
        "suffix_err": run_scripted_case("suffix_err", fresh_clean_start=True),
        "suffix_partial": run_scripted_case("suffix_partial", fresh_clean_start=True),
        "late_token": run_scripted_case("late_token", fresh_clean_start=True),
        "late_err": run_scripted_case("late_err", fresh_clean_start=True),
        "late_stderr_4096": run_scripted_case("late_stderr_4096"),
        "late_stderr_4097": run_scripted_case("late_stderr_4097", fresh_clean_start=True),
        "done_count2": run_scripted_case("done_count2"),
        "eof_inside_done": run_scripted_case("eof_inside_done"),
        "exit7_after_quit": run_scripted_case("exit7_after_quit", fresh_clean_start=True),
        "clean": run_scripted_case("clean"),
        "ignore_quit_after_done": run_scripted_case(
            "ignore_quit_after_done", cleanup_grace_ms=100, fresh_clean_start=True
        ),
    }
    browser = run_browser_iq_handshake(evidence_dir)
    result = {
        "protocol_source": IQ_PROTOCOL_SOURCE,
        "fake_profile": {
            "profile_id": offline_fake_iq_profile(mode="normal").profile_id,
            "profile_sha256": offline_fake_iq_profile(mode="normal").profile_sha256,
            "fixed_argv": list(offline_fake_iq_profile(mode="normal").fixed_argv),
        },
        "wire_cases": wire,
        "lifecycle_cases": lifecycle,
        "scripted_protocol_boundary_cases": scripted_cases,
        "browser_mcp": {
            "returncode": browser["returncode"],
            "cleanup": browser["cleanup"],
            "mcp_before_done": browser["transcript"].get("mcp_before_done"),
            "mcp_final": browser["transcript"].get("mcp_final"),
            "transcript_file": "iq-browser-mcp-handshake.json",
            "log_file": "iq-browser-cdp.log",
            "screenshot_file": "iq-ui-desktop.png",
        },
    }
    (evidence_dir / "iq-evidence.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir", required=True)
    args = parser.parse_args()
    result = collect(Path(args.evidence_dir))
    print(
        json.dumps(
            {
                "wire_cases": list(result["wire_cases"]),
                "lifecycle_cases": list(result["lifecycle_cases"]),
                "scripted_protocol_boundary_cases": list(result["scripted_protocol_boundary_cases"]),
                "browser_mcp_rc": result["browser_mcp"]["returncode"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
