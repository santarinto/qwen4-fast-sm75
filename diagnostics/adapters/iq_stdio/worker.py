"""Owned IQ stdio run worker (offline fake CPU child only).

Drives the pinned protocol over real pipes, stamps each grouped T CSV burst
once on receipt, commits only state/token/error lifecycle events to the same
journal, and performs bounded drain/teardown of only its owned child group.
"""
from __future__ import annotations

import threading
import time
from typing import Any

from ... import models as m
from ...store import JournalStore
from . import events as iq_events
from .profile import IqStdioProfile
from .protocol import (
    CapsMessage,
    DoneMessage,
    ErrMessage,
    IqProtocolError,
    ReadyMessage,
    TokensMessage,
    format_gen,
    parse_protocol_line,
)
from .transport import (
    IqCancelled,
    IqFailure,
    IqStopped,
    IqStdioTransport,
    IqTimeout,
)

HANDSHAKE_TIMEOUT_S = 5.0
READ_IDLE_TIMEOUT_S = 10.0


class IqStdioWorker:
    def __init__(
        self,
        store: JournalStore,
        run_id: str,
        request_id: str,
        limits: m.RunLimits,
        *,
        input_ids: list[int],
        max_new_tokens: int,
        profile: IqStdioProfile,
        stop_event: threading.Event | None = None,
        created_monotonic: float | None = None,
        deadline_monotonic: float | None = None,
        gate_lock: threading.RLock | None = None,
        observer: Any | None = None,
    ):
        self.store = store
        self.observer = observer
        self.run_id = run_id
        self.request_id = request_id
        self.limits = limits
        self.input_ids = list(input_ids)
        self.max_new_tokens = int(max_new_tokens)
        self.profile = profile
        self.stop_event = stop_event or threading.Event()
        self.gate_lock = gate_lock or threading.RLock()
        self.created_monotonic = created_monotonic if created_monotonic is not None else time.monotonic()
        self.deadline_monotonic = (
            float(deadline_monotonic)
            if deadline_monotonic is not None
            else self.created_monotonic + limits.deadline_ms / 1000.0
        )
        self.cancel_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.transport: IqStdioTransport | None = None
        self.observations: dict[str, Any] = {}

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, name=f"diag-iq-{self.run_id}", daemon=True)
        self.thread.start()

    def join(self, timeout: float | None = None) -> None:
        if self.thread is not None:
            self.thread.join(timeout=timeout)

    def request_cancel(self) -> None:
        with self.gate_lock:
            self.cancel_event.set()

    @staticmethod
    def _now_ns() -> int:
        return time.monotonic_ns()

    def _commit(self, event: m.AnyEvent) -> m.AnyEvent | None:
        return self.store.append_event(self.run_id, event)

    def _commit_error(self, code: str, message: str) -> None:
        try:
            ev = iq_events.error_event(
                self.run_id,
                self.request_id,
                code=code,
                message=message,
                observed_ns=self._now_ns(),
            )
            self._commit(ev)
        except Exception:
            pass

    def _commit_terminal(self, state: str, reason: str) -> tuple[bool, str | None]:
        try:
            snap = self.store.get_snapshot(self.run_id)
            if snap.terminal:
                return True, snap.state
            ev = iq_events.terminal_event(
                self.run_id,
                self.request_id,
                state=state,
                reason=reason,
                previous_state=snap.state,
                observed_ns=self._now_ns(),
            )
            updated = self._commit(ev)
            snap2 = self.store.get_snapshot(self.run_id)
            if snap2.terminal:
                actual = updated.payload.state if isinstance(updated, m.StateEvent) else snap2.state
                return True, actual
            self.store.quarantine("iq_terminal_not_committed")
            return False, None
        except Exception as exc:
            try:
                self.store.quarantine(f"iq_terminal_failed:{type(exc).__name__}")
            except Exception:
                pass
            return False, None

    def _drain_child(
        self,
        transport: IqStdioTransport,
        *,
        cancel_signal: bool,
    ) -> dict[str, Any]:
        """Bounded cancel/drain of the owned child after cancel or deadline."""
        grace = max(0.05, self.limits.cleanup_grace_ms / 1000.0)
        drain_deadline = time.monotonic() + grace
        sent_cancel = False
        if cancel_signal:
            sent_cancel = transport.request_protocol_cancel()
        drain_timed_out = False
        drained = False
        while True:
            if self.stop_event.is_set():
                break
            try:
                message = transport.next_message(
                    drain_deadline,
                    self.cancel_event,
                    self.stop_event,
                    check_cancel=False,
                )
            except IqTimeout:
                drain_timed_out = True
                break
            except IqStopped:
                break
            except (IqFailure, IqCancelled):
                break
            except Exception:
                break
            if isinstance(message, (DoneMessage, ErrMessage)):
                drained = True
                break
            # Tokens/caps/ready received while cancelling are deliberately not committed;
            # store arbitration also drops non-terminal events once cancelling/deadline wins.
        return {
            "cancel_signal_sent": sent_cancel,
            "drain_timed_out": drain_timed_out,
            "drained_terminal": drained,
        }

    def _run(self) -> None:
        transport: IqStdioTransport | None = None
        outcome_state: str | None = None
        outcome_reason: str = "child_done"
        error_code: str | None = None
        error_message: str = ""
        wire_emitted_ids: list[int] = []
        stop_requested = False
        gen_sent = False
        drain_info: dict[str, Any] = {}
        cleanup_failed = False
        cleanup_info: dict[str, Any] = {}
        burst_index = 0
        handshake_done = False
        done_seen = False
        provisional_cleanup_done = False

        def commit_running() -> bool:
            updated = self._commit(
                iq_events.running_event(
                    self.run_id,
                    self.request_id,
                    observed_ns=self._now_ns(),
                )
            )
            return bool(
                updated is not None
                and isinstance(updated, m.StateEvent)
                and updated.payload.state == "running"
            )

        def classify_blocked_commit() -> None:
            nonlocal outcome_state, outcome_reason, error_code, error_message
            try:
                snap2 = self.store.get_snapshot(self.run_id)
            except Exception:
                outcome_state = "failed"
                outcome_reason = "engine_running_not_committed"
                error_code = outcome_reason
                error_message = "could not verify run state before worker spawn"
                return
            if snap2.terminal:
                outcome_state = snap2.state
                outcome_reason = snap2.terminal_reason or snap2.state
            elif snap2.state in ("cancelling", "cancelled"):
                outcome_state = "cancelled"
                outcome_reason = "cancelled"
            elif self.cancel_event.is_set():
                outcome_state = "cancelled"
                outcome_reason = "cancelled"
            elif time.monotonic() >= self.deadline_monotonic:
                outcome_state = "timed_out"
                outcome_reason = "deadline_exceeded"
            else:
                outcome_state = "failed"
                outcome_reason = "engine_running_not_committed"
                error_code = outcome_reason
                error_message = "running state event was not committed before worker spawn"

        try:
            # Serialize spawn/commit with cancellation and absolute expiry. The
            # manager cancellation path holds the same gate_lock across the store
            # cancellation commit and cancel signal.
            with self.gate_lock:
                if self.stop_event.is_set():
                    stop_requested = True
                elif self.cancel_event.is_set():
                    outcome_state = "cancelled"
                    outcome_reason = "cancelled"
                elif time.monotonic() >= self.deadline_monotonic:
                    outcome_state = "timed_out"
                    outcome_reason = "deadline_exceeded"
                else:
                    try:
                        start_snap = self.store.get_snapshot(self.run_id)
                    except Exception as exc:
                        start_snap = None
                        outcome_state = "failed"
                        outcome_reason = "engine_worker_error"
                        error_code = outcome_reason
                        error_message = f"snapshot before spawn failed: {type(exc).__name__}"
                    if outcome_state is None and start_snap is not None:
                        if start_snap.terminal:
                            outcome_state = start_snap.state
                            outcome_reason = start_snap.terminal_reason or start_snap.state
                        elif start_snap.state in ("cancelling", "cancelled"):
                            outcome_state = "cancelled"
                            outcome_reason = "cancelled"
                    if outcome_state is None:
                        if not commit_running():
                            classify_blocked_commit()
                        elif self.stop_event.is_set():
                            stop_requested = True
                        elif self.cancel_event.is_set():
                            outcome_state = "cancelled"
                            outcome_reason = "cancelled"
                        elif time.monotonic() >= self.deadline_monotonic:
                            outcome_state = "timed_out"
                            outcome_reason = "deadline_exceeded"
                        else:
                            transport = IqStdioTransport(self.profile, self.store.runtime_dir)
                            self.transport = transport
                            try:
                                transport.start()
                            except IqFailure as exc:
                                outcome_state = "failed"
                                outcome_reason = exc.code
                                error_code = exc.code
                                error_message = exc.message

            if transport is not None and transport.proc is not None and outcome_state is None:
                handshake_deadline = min(self.deadline_monotonic, time.monotonic() + HANDSHAKE_TIMEOUT_S)
                while True:
                    if self.stop_event.is_set():
                        stop_requested = True
                        break
                    if self.cancel_event.is_set():
                        outcome_state = "cancelled"
                        outcome_reason = "cancelled"
                        break
                    if time.monotonic() >= self.deadline_monotonic:
                        outcome_state = "timed_out"
                        outcome_reason = "deadline_exceeded"
                        break
                    try:
                        message = transport.next_message(
                            min(handshake_deadline, self.deadline_monotonic),
                            self.cancel_event,
                            self.stop_event,
                        )
                    except IqCancelled:
                        outcome_state = "cancelled"
                        outcome_reason = "cancelled"
                        break
                    except IqStopped:
                        stop_requested = True
                        break
                    except IqTimeout:
                        if time.monotonic() >= self.deadline_monotonic:
                            outcome_state = "timed_out"
                            outcome_reason = "deadline_exceeded"
                        else:
                            outcome_state = "failed"
                            outcome_reason = "engine_ready_timeout"
                            error_code = "engine_ready_timeout"
                            error_message = f"child did not emit READY within {HANDSHAKE_TIMEOUT_S:.1f}s"
                        break
                    except IqFailure as exc:
                        outcome_state = "failed"
                        outcome_reason = exc.code
                        error_code = exc.code
                        error_message = exc.message
                        break
                    if isinstance(message, CapsMessage):
                        transport.capabilities = message.caps
                        continue
                    if isinstance(message, ReadyMessage):
                        handshake_done = True
                        break
                    if isinstance(message, ErrMessage):
                        outcome_state = "failed"
                        outcome_reason = "engine_err"
                        error_code = "engine_err"
                        error_message = message.message
                        break
                    # T/DONE before READY is outside the pinned handshake order.
                    outcome_state = "failed"
                    outcome_reason = "engine_protocol_error"
                    error_code = "engine_protocol_error"
                    error_message = "child emitted generation output before READY"
                    break

            if outcome_state is None and handshake_done and transport is not None:
                # Serialize the GEN command write with cancellation/expiry: a
                # cancellation committed before this gate check wins with zero GEN.
                with self.gate_lock:
                    if stop_requested or self.stop_event.is_set():
                        stop_requested = True
                    elif self.cancel_event.is_set():
                        outcome_state = "cancelled"
                        outcome_reason = "cancelled"
                    elif time.monotonic() >= self.deadline_monotonic:
                        outcome_state = "timed_out"
                        outcome_reason = "deadline_exceeded"
                    else:
                        try:
                            dispatch_snap = self.store.get_snapshot(self.run_id)
                        except Exception as exc:
                            dispatch_snap = None
                            outcome_state = "failed"
                            outcome_reason = "engine_worker_error"
                            error_code = outcome_reason
                            error_message = f"snapshot before GEN failed: {type(exc).__name__}"
                        if outcome_state is None and dispatch_snap is not None:
                            if dispatch_snap.terminal:
                                outcome_state = dispatch_snap.state
                                outcome_reason = dispatch_snap.terminal_reason or dispatch_snap.state
                            elif dispatch_snap.state in ("cancelling", "cancelled"):
                                outcome_state = "cancelled"
                                outcome_reason = "cancelled"
                        buffered = None
                        if outcome_state is None:
                            try:
                                buffered = transport.buffered_stdout_summary()
                            except IqFailure as exc:
                                outcome_state = "failed"
                                outcome_reason = exc.code
                                error_code = exc.code
                                error_message = exc.message
                                buffered = None
                        if outcome_state is None and buffered is not None and buffered["has_buffered"]:
                            outcome_state = "failed"
                            outcome_reason = "engine_protocol_error"
                            error_code = "engine_protocol_error"
                            parts: list[str] = []
                            if buffered["pending_line_count"]:
                                parts.append(f"{buffered['pending_line_count']} buffered line(s)")
                            if buffered["partial_bytes"]:
                                parts.append(
                                    f"{buffered['partial_bytes']} buffered partial byte(s): {buffered['partial_excerpt']!r}"
                                )
                            error_message = ("child emitted buffered output before GEN: " + "; ".join(parts))[:512]
                        # Recheck the original absolute monotonic deadline,
                        # cancellation and service shutdown immediately before
                        # GEN dispatch. The journal snapshot above can block on
                        # a competing journal holder past the deadline, and the
                        # cancellation lock alone cannot stop time.
                        if outcome_state is None:
                            if self.stop_event.is_set():
                                stop_requested = True
                            elif self.cancel_event.is_set():
                                outcome_state = "cancelled"
                                outcome_reason = "cancelled"
                            elif time.monotonic() >= self.deadline_monotonic:
                                outcome_state = "timed_out"
                                outcome_reason = "deadline_exceeded"
                        if outcome_state is None:
                            try:
                                line = format_gen(self.input_ids, self.max_new_tokens)
                                transport.send_line(line)
                                gen_sent = True
                            except (ValueError, IqFailure) as exc:
                                outcome_state = "failed"
                                if isinstance(exc, IqFailure):
                                    outcome_reason = exc.code
                                    error_code = exc.code
                                    error_message = exc.message
                                else:
                                    outcome_reason = "engine_protocol_error"
                                    error_code = "engine_protocol_error"
                                    error_message = str(exc)[:512]

            while outcome_state is None and not stop_requested and transport is not None:
                if self.stop_event.is_set():
                    stop_requested = True
                    break
                if self.cancel_event.is_set():
                    outcome_state = "cancelled"
                    outcome_reason = "cancelled"
                    break
                if time.monotonic() >= self.deadline_monotonic:
                    outcome_state = "timed_out"
                    outcome_reason = "deadline_exceeded"
                    break
                read_deadline = min(self.deadline_monotonic, time.monotonic() + READ_IDLE_TIMEOUT_S)
                try:
                    message = transport.next_message(read_deadline, self.cancel_event, self.stop_event)
                except IqCancelled:
                    outcome_state = "cancelled"
                    outcome_reason = "cancelled"
                    break
                except IqStopped:
                    stop_requested = True
                    break
                except IqTimeout:
                    if time.monotonic() >= self.deadline_monotonic:
                        outcome_state = "timed_out"
                        outcome_reason = "deadline_exceeded"
                    else:
                        outcome_state = "failed"
                        outcome_reason = "engine_read_timeout"
                        error_code = "engine_read_timeout"
                        error_message = "child produced no stdout line within the bounded read deadline"
                    break
                except IqFailure as exc:
                    outcome_state = "failed"
                    outcome_reason = exc.code
                    error_code = exc.code
                    error_message = exc.message
                    break
                except Exception as exc:
                    outcome_state = "failed"
                    outcome_reason = "engine_worker_error"
                    error_code = "engine_worker_error"
                    error_message = f"unexpected worker error: {type(exc).__name__}"
                    break

                if isinstance(message, TokensMessage):
                    ids = list(message.token_ids)
                    if len(wire_emitted_ids) + len(ids) > self.max_new_tokens:
                        outcome_state = "failed"
                        outcome_reason = "engine_count_mismatch"
                        error_code = "engine_count_mismatch"
                        error_message = (
                            f"child emitted {len(wire_emitted_ids) + len(ids)} tokens, "
                            f"requested max_new_tokens={self.max_new_tokens}"
                        )
                        break
                    observed_ns = self._now_ns()
                    committed_ids: list[int] = []
                    for token_id in ids:
                        output_index = len(wire_emitted_ids)
                        wire_emitted_ids.append(token_id)
                        ev = iq_events.token_event(
                            self.run_id,
                            self.request_id,
                            token_id=token_id,
                            output_index=output_index,
                            input_count=len(self.input_ids),
                            max_new_tokens=self.max_new_tokens,
                            burst_index=burst_index,
                            observed_ns=observed_ns,
                        )
                        if self._commit(ev) is not None:
                            committed_ids.append(token_id)
                    if committed_ids and self.observer is not None:
                        try:
                            self.observer.on_tokens(committed_ids, observed_ns, burst_index)
                        except Exception:
                            pass
                    burst_index += 1
                    continue
                if isinstance(message, DoneMessage):
                    if message.completion_tokens != len(wire_emitted_ids):
                        outcome_state = "failed"
                        outcome_reason = "engine_count_mismatch"
                        error_code = "engine_count_mismatch"
                        error_message = (
                            f"DONE completion_tokens={message.completion_tokens} does not match "
                            f"received T IDs={len(wire_emitted_ids)}"
                        )
                    else:
                        outcome_state = "succeeded"
                        outcome_reason = "child_done"
                        done_seen = True
                    break
                if isinstance(message, ErrMessage):
                    outcome_state = "failed"
                    outcome_reason = "engine_err"
                    error_code = "engine_err"
                    error_message = message.message
                    break
                if isinstance(message, (CapsMessage, ReadyMessage)):
                    outcome_state = "failed"
                    outcome_reason = "engine_protocol_error"
                    error_code = "engine_protocol_error"
                    error_message = "unexpected handshake message during generation"
                    break

            # A matching DONE is provisional success until the child is asked to QUIT,
            # stdout is drained through EOF, the final line frame is validated, the child
            # is reaped with exit code 0, and the final stderr cap is checked after join.
            if outcome_state == "succeeded" and not stop_requested:
                if self.stop_event.is_set():
                    stop_requested = True
                elif self.cancel_event.is_set():
                    outcome_state = "cancelled"
                    outcome_reason = "cancelled"
                elif time.monotonic() >= self.deadline_monotonic:
                    outcome_state = "timed_out"
                    outcome_reason = "deadline_exceeded"

            if (
                outcome_state == "succeeded"
                and transport is not None
                and transport.proc is not None
                and not stop_requested
                and not self.cancel_event.is_set()
                and not self.stop_event.is_set()
                and time.monotonic() < self.deadline_monotonic
            ):
                grace = max(0.05, self.limits.cleanup_grace_ms / 1000.0)
                try:
                    # Send QUIT before waiting EOF so a cooperative persistent worker exits.
                    transport.begin_quit()
                    drain_deadline = min(time.monotonic() + grace, self.deadline_monotonic)
                    leftover_lines = transport.drain_to_eof(
                        drain_deadline,
                        self.cancel_event,
                        self.stop_event,
                        check_cancel=True,
                    )
                    for line in leftover_lines:
                        try:
                            extra = parse_protocol_line(line)
                        except IqProtocolError as exc:
                            outcome_state = "failed"
                            outcome_reason = "engine_malformed_line"
                            error_code = "engine_malformed_line"
                            error_message = (
                                f"extra malformed line after DONE: {exc.message}: {exc.excerpt or ''}"
                            )[:512]
                            break
                        if isinstance(extra, TokensMessage):
                            outcome_state = "failed"
                            outcome_reason = "engine_count_mismatch"
                            error_code = "engine_count_mismatch"
                            error_message = (
                                f"extra token output after DONE: {list(extra.token_ids)} (not published)"
                            )[:512]
                        elif isinstance(extra, ErrMessage):
                            outcome_state = "failed"
                            outcome_reason = "engine_err"
                            error_code = "engine_err"
                            error_message = f"late child error after DONE: {extra.message}"[:512]
                        elif isinstance(extra, DoneMessage):
                            outcome_state = "failed"
                            outcome_reason = "engine_protocol_error"
                            error_code = "engine_protocol_error"
                            error_message = "duplicate DONE line after DONE"
                        else:
                            outcome_state = "failed"
                            outcome_reason = "engine_protocol_error"
                            error_code = "engine_protocol_error"
                            error_message = "unexpected protocol line after DONE"
                        break
                except IqCancelled:
                    outcome_state = "cancelled"
                    outcome_reason = "cancelled"
                except IqStopped:
                    stop_requested = True
                except IqTimeout:
                    if time.monotonic() >= self.deadline_monotonic:
                        outcome_state = "timed_out"
                        outcome_reason = "deadline_exceeded"
                    else:
                        outcome_state = "failed"
                        outcome_reason = "engine_cleanup_failed"
                        error_code = "engine_cleanup_failed"
                        error_message = "child did not close stdout within cleanup budget after DONE"
                except IqFailure as exc:
                    outcome_state = "failed"
                    outcome_reason = exc.code
                    error_code = exc.code
                    error_message = exc.message
                cleanup_info = transport.stop_and_reap(grace, send_quit=False)
                provisional_cleanup_done = True
                if outcome_state == "succeeded":
                    if not bool(cleanup_info.get("reaped")) or bool(cleanup_info.get("stderr_thread_alive")):
                        outcome_state = "failed"
                        outcome_reason = "engine_cleanup_failed"
                        error_code = "engine_cleanup_failed"
                        error_message = "owned child cleanup/reap or stderr drain failed"
                    elif (
                        bool(cleanup_info.get("stderr_overflow"))
                        or int(cleanup_info.get("stderr_bytes", 0)) > transport.max_stderr_bytes
                    ):
                        outcome_state = "failed"
                        outcome_reason = "engine_stderr_pressure"
                        error_code = "engine_stderr_pressure"
                        error_message = (
                            f"child stderr exceeded bounded cap of {transport.max_stderr_bytes} bytes "
                            f"after QUIT (observed {cleanup_info.get('stderr_bytes', 0)})"
                        )[:512]
                    elif cleanup_info.get("exit_code") != 0:
                        outcome_state = "failed"
                        outcome_reason = "engine_exit_nonzero"
                        error_code = "engine_exit_nonzero"
                        error_message = (
                            f"owned child exited with code {cleanup_info.get('exit_code')} after QUIT"
                        )
                    elif self.cancel_event.is_set():
                        outcome_state = "cancelled"
                        outcome_reason = "cancelled"
                    elif time.monotonic() >= self.deadline_monotonic:
                        outcome_state = "timed_out"
                        outcome_reason = "deadline_exceeded"

            # Generation cancellation/deadline gets a bounded protocol drain before teardown.
            # Cancel during READY has no accepted generation to drain; teardown follows directly.
            if (
                transport is not None
                and transport.proc is not None
                and outcome_state in ("cancelled", "timed_out")
                and not stop_requested
                and gen_sent
                and not done_seen
            ):
                drain_info = self._drain_child(transport, cancel_signal=True)
            if not provisional_cleanup_done:
                if stop_requested:
                    if transport is not None:
                        cleanup_info = transport.stop_and_reap(0.25, send_quit=False)
                elif transport is not None and transport.proc is not None:
                    cleanup_info = transport.stop_and_reap(
                        max(0.05, self.limits.cleanup_grace_ms / 1000.0),
                        send_quit=True,
                    )
                elif transport is not None:
                    cleanup_info = transport.cleanup_summary()

            if transport is not None and transport.proc is not None:
                cleanup_failed = not bool(cleanup_info.get("reaped")) or bool(cleanup_info.get("stderr_thread_alive"))
                if cleanup_failed and outcome_state in ("succeeded", "cancelled", "timed_out"):
                    outcome_state = "failed"
                    outcome_reason = "engine_cleanup_failed"
                    error_code = "engine_cleanup_failed"
                    error_message = "owned child cleanup/reap or stderr drain failed"

            if stop_requested or self.stop_event.is_set():
                # Service shutdown: leave unfinished record for restart -> interrupted.
                self.observations = self._observations(
                    wire_emitted_ids,
                    outcome_state=None,
                    outcome_reason="service_stopping",
                    error_code=None,
                    error_message="",
                    drain_info=drain_info,
                    cleanup_info=cleanup_info,
                    cleanup_failed=cleanup_failed,
                    transport=transport,
                    stop_requested=True,
                )
                return

            # Cancellation acknowledged or absolute deadline wins over late success/error.
            snap = self.store.get_snapshot(self.run_id)
            if not snap.terminal and snap.state == "cancelling" and outcome_state != "cancelled" and not cleanup_failed:
                outcome_state = "cancelled"
                outcome_reason = "cancelled"
                error_code = None
                error_message = ""

            if outcome_state == "failed":
                self._commit_error(error_code or outcome_reason, error_message or outcome_reason)
                committed, actual_state = self._commit_terminal("failed", outcome_reason)
                if cleanup_failed:
                    try:
                        self.store.quarantine("iq_child_cleanup_failed")
                    except Exception:
                        pass
            elif outcome_state == "cancelled":
                committed, actual_state = self._commit_terminal("cancelled", "cancelled")
            elif outcome_state == "timed_out":
                committed, actual_state = self._commit_terminal("timed_out", "deadline_exceeded")
            elif outcome_state == "succeeded":
                committed, actual_state = self._commit_terminal("succeeded", "child_done")
            else:
                committed, actual_state = self._commit_terminal("failed", "engine_worker_error")

            self.observations = self._observations(
                wire_emitted_ids,
                outcome_state=actual_state,
                outcome_reason=outcome_reason,
                error_code=error_code,
                error_message=error_message,
                drain_info=drain_info,
                cleanup_info=cleanup_info,
                cleanup_failed=cleanup_failed,
                transport=transport,
                stop_requested=False,
                terminal_committed=committed,
            )
        except Exception as exc:
            # Last-resort bounded cleanup and failure terminal; keep the slot honest.
            if transport is not None and transport.proc is not None and only_if_unreaped(transport):
                try:
                    cleanup_info = transport.stop_and_reap(0.2, send_quit=False)
                except Exception:
                    cleanup_info = transport.cleanup_summary()
            if not self.stop_event.is_set():
                try:
                    snap = self.store.get_snapshot(self.run_id)
                    if not snap.terminal:
                        self._commit_error("engine_worker_error", f"{type(exc).__name__}: {str(exc)[:400]}")
                        self._commit_terminal("failed", "engine_worker_error")
                except Exception:
                    try:
                        self.store.quarantine(f"iq_worker_failed:{type(exc).__name__}")
                    except Exception:
                        pass
            self.observations = self._observations(
                wire_emitted_ids,
                outcome_state="failed" if not self.stop_event.is_set() else None,
                outcome_reason="engine_worker_error",
                error_code="engine_worker_error",
                error_message=f"{type(exc).__name__}: {str(exc)[:400]}",
                drain_info=drain_info,
                cleanup_info=cleanup_info,
                cleanup_failed=cleanup_failed,
                transport=transport,
                stop_requested=self.stop_event.is_set(),
            )

    def _observations(
        self,
        wire_emitted_ids: list[int],
        *,
        outcome_state: str | None,
        outcome_reason: str,
        error_code: str | None,
        error_message: str,
        drain_info: dict[str, Any],
        cleanup_info: dict[str, Any],
        cleanup_failed: bool,
        transport: IqStdioTransport | None,
        stop_requested: bool,
        terminal_committed: bool = False,
    ) -> dict[str, Any]:
        transcript = transport.transcript() if transport is not None else {}
        return {
            "adapter": "iq_stdio",
            "profile_id": transport.profile.profile_id if transport is not None else None,
            "profile_sha256": transport.profile.profile_sha256 if transport is not None else None,
            "input_ids": list(self.input_ids),
            "max_new_tokens": self.max_new_tokens,
            "wire_emitted_ids": list(wire_emitted_ids),
            "outcome_state": outcome_state,
            "outcome_reason": outcome_reason,
            "error_code": error_code,
            "error_message": error_message,
            "drain_info": drain_info,
            "cleanup_info": cleanup_info,
            "cleanup_failed": cleanup_failed,
            "stop_requested": stop_requested,
            "terminal_committed": terminal_committed,
            "transcript": transcript,
        }


def only_if_unreaped(transport: IqStdioTransport) -> bool:
    proc = transport.proc
    return bool(proc is not None and proc.poll() is None)
