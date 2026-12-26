"""Real-pipe scripted-child harness for Q4SM-157 protocol boundary probes."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest import mock

from diagnostics import models as m
from diagnostics.adapters.iq_stdio.profile import FAKE_WORKER_ARGV, offline_fake_iq_profile
from diagnostics.simulator import RunManager
from diagnostics.store import JournalStore
from diagnostics.tests.slice.support import temp_workdir, wait_until

_ORIGINAL_POPEN = subprocess.Popen


def _request(request_id: str, input_ids: list[int], max_new_tokens: int, **limits: object) -> m.RunStartRequest:
    body: dict[str, Any] = {
        "request_id": request_id,
        "source": {
            "kind": "engine",
            "engine": "iq_stdio",
            "input_ids": input_ids,
            "max_new_tokens": max_new_tokens,
        },
        "preset": "raw_ids_v1",
    }
    if limits:
        body["limits"] = limits
    return m.RunStartRequest.model_validate(body)


def _snapshot_record(store: JournalStore, run_id: str, worker: Any) -> dict[str, Any]:
    snapshot = store.get_snapshot(run_id)
    result = store.get_result(run_id)
    page = store.get_events(m.EventsReadRequest(run_id=run_id, after="0", limit=64, wait_ms=0))
    events = [event.model_dump(mode="json") for event in page.items]
    tokens = [event for event in events if event["kind"] == "token"]
    errors = [event for event in events if event["kind"] == "error"]
    terminals = [
        event
        for event in events
        if event["kind"] == "state" and event["payload"]["terminal"]
    ]
    observations = worker.observations if worker is not None else {}
    transcript = observations.get("transcript", {}) if isinstance(observations, dict) else {}
    pid = transcript.get("pid")
    if isinstance(pid, int):
        wait_until(lambda: not Path(f"/proc/{pid}").exists(), timeout=2.0, label=f"pid {pid} gone")
    cleanup = observations.get("cleanup_info", {}) if isinstance(observations, dict) else {}
    return {
        "run_id": run_id,
        "state": snapshot.state,
        "terminal": snapshot.terminal,
        "terminal_reason": snapshot.terminal_reason,
        "result_state": getattr(getattr(result, "result", None), "state", None),
        "output_ids": getattr(getattr(result, "result", None), "output_ids", None),
        "token_ids": [event["payload"]["token_id"] for event in tokens],
        "event_kinds": [event["kind"] for event in events],
        "terminal_count": len(terminals),
        "terminal_states": [event["payload"]["state"] for event in terminals],
        "error_count": len(errors),
        "error_codes": [event["payload"]["code"] for event in errors],
        "error_messages": [event["payload"]["message"] for event in errors],
        "complete": page.complete,
        "worker_outcome_state": observations.get("outcome_state"),
        "worker_outcome_reason": observations.get("outcome_reason"),
        "worker_error_code": observations.get("error_code"),
        "worker_error_message": observations.get("error_message"),
        "wire_emitted_ids": observations.get("wire_emitted_ids"),
        "sent_lines": transcript.get("sent_lines", []),
        "received_lines": transcript.get("received_lines", []),
        "child_pid": pid,
        "child_pid_gone": True if not isinstance(pid, int) else not Path(f"/proc/{pid}").exists(),
        "exit_code": transcript.get("exit_code"),
        "reaped": transcript.get("reaped"),
        "stderr_bytes": transcript.get("stderr_bytes"),
        "stderr_overflow": transcript.get("stderr_overflow"),
        "cleanup_actions": transcript.get("cleanup_actions", []),
        "cleanup_failed": observations.get("cleanup_failed"),
        "drain_info": observations.get("drain_info"),
        "thread_alive": bool(worker is not None and worker.thread is not None and worker.thread.is_alive()),
    }


def run_scripted_case(
    case: str,
    *,
    input_ids: list[int] | None = None,
    max_new_tokens: int = 1,
    cleanup_grace_ms: int = 2000,
    fresh_clean_start: bool = False,
) -> dict[str, Any]:
    """Substitute only a fixed scripted CPU child at Popen over original OS pipes.

    Asserts the production transport passed the fixed fake-worker argv and real
    pipe/session flags before substituting the test scripted worker.
    """
    ids = input_ids or [101]
    with temp_workdir(f"iq-scripted-{case}-") as td:
        store = JournalStore(td)
        manager = RunManager(store, iq_profile=offline_fake_iq_profile(mode="normal"))
        holder = {"case": case}

        def scripted_popen_fixed(cmd: list[str], **kwargs: Any) -> Any:
            assert list(cmd[1:]) == list(FAKE_WORKER_ARGV), f"unexpected fixed argv: {cmd}"
            assert kwargs.get("stdin") == subprocess.PIPE
            assert kwargs.get("stdout") == subprocess.PIPE
            assert kwargs.get("stderr") == subprocess.PIPE
            assert kwargs.get("start_new_session") is True
            assert kwargs.get("close_fds") is True
            env = dict(kwargs["env"])
            env["Q4SM_SCRIPTED_IQ_CASE"] = holder["case"]
            new_kwargs = dict(kwargs)
            new_kwargs["env"] = env
            return _ORIGINAL_POPEN(
                [sys.executable, "-B", "-m", "diagnostics.tests.fake_iq.scripted_boundary_worker"],
                **new_kwargs,
            )

        try:
            with mock.patch("diagnostics.adapters.iq_stdio.transport.subprocess.Popen", side_effect=scripted_popen_fixed):
                ref, _ = manager.start_run(
                    _request(
                        f"scripted-{case}",
                        ids,
                        max_new_tokens,
                        cleanup_grace_ms=cleanup_grace_ms,
                        deadline_ms=5000,
                    )
                )
                worker = manager._workers[ref.run_id]
                wait_until(
                    lambda: (snap if (snap := store.get_snapshot(ref.run_id)).terminal else None),
                    timeout=5.0,
                    label=f"terminal {case}",
                )
                worker.thread.join(timeout=2.0)
                record = _snapshot_record(store, ref.run_id, worker)
                record["case"] = case
                record["fresh_start"] = None
                if fresh_clean_start:
                    holder["case"] = "clean"
                    ref2, _ = manager.start_run(
                        _request("scripted-clean-after", ids, max_new_tokens, cleanup_grace_ms=cleanup_grace_ms)
                    )
                    worker2 = manager._workers[ref2.run_id]
                    wait_until(
                        lambda: (snap if (snap := store.get_snapshot(ref2.run_id)).terminal else None),
                        timeout=5.0,
                        label="fresh clean terminal",
                    )
                    worker2.thread.join(timeout=2.0)
                    record["fresh_start"] = _snapshot_record(store, ref2.run_id, worker2)
                return record
        finally:
            manager.shutdown()
            store.close()
