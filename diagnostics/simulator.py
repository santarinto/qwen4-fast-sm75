"""Deterministic simulated fixture and owned run worker (Q4SM-156).

No engine, GPU, subprocess or network process is launched here.  The fixture
is immutable and timing values are explicitly labelled simulated logical
ticks; kernel timing is intentionally missing rather than fabricated.
"""
from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from . import fixture as fx
from . import models as m
from .adapters.iq_stdio.profile import IqStdioProfile
from .errors import ServiceError
from .jsonutil import canonical_json_bytes
from .queues import BoundedProducerQueue
from .store import JournalStore


def build_descriptor(request: m.RunStartRequest) -> m.RunDescriptor:
    missing = [
        m.MissingField(
            field="model_id",
            reason="not_applicable",
            scope="run",
            evidence="offline simulated fixture has no model",
        ),
        m.MissingField(
            field="model_revision",
            reason="not_applicable",
            scope="run",
            evidence="offline simulated fixture has no model revision",
        ),
        m.MissingField(
            field="weights_sha256",
            reason="not_applicable",
            scope="run",
            evidence="offline simulated fixture has no weights",
        ),
        m.MissingField(
            field="binary_sha256",
            reason="not_applicable",
            scope="run",
            evidence="offline simulated fixture launches no binary",
        ),
        m.MissingField(
            field="template_sha256",
            reason="not_applicable",
            scope="run",
            evidence="offline simulated fixture has no chat template",
        ),
        m.MissingField(
            field="tokenizer_sha256",
            reason="not_applicable",
            scope="run",
            evidence="offline simulated fixture has no tokenizer",
        ),
        m.MissingField.model_validate(m.FIXTURE_MISSING_KERNEL),
    ]
    return m.RunDescriptor(
        run_id="run_000000000000",
        start_request_id=request.request_id,
        adapter="simulator",
        adapter_version=m.SIM_ADAPTER_VERSION,
        fixture_id=m.PRESET_ID,
        fixture_sha256=m.FIXTURE_SHA256,
        evidence_source="simulated",
        capture_class="plain",
        model_id=None,
        model_revision=None,
        weights_sha256=None,
        source_commit=None,
        source_patch_sha256=None,
        binary_sha256=None,
        quant=None,
        mode="simulated",
        template_sha256=None,
        tokenizer_sha256=None,
        input_ids=list(m.INPUT_IDS),
        input_digest_sha256=m.FIXTURE_INPUT_DIGEST,
        sampling_seed=0,
        device_map=[m.DeviceDescriptor(device_ref="sim-device-0", role="simulated logical device", rank=0)],
        clocks=[m.ClockDescriptor(clock_id=m.LOGICAL_CLOCK_ID)],
        limits=request.limits,
        coverage=m.Coverage(
            layers=list(m.FIXTURE_LAYERS),
            positions=[0, 1, 2, 3],
            expected_output_count=2,
            cpu_spans=1,
            copies=1,
            fixture_event_count=15,
            kernel_timing=m.KernelTimingCoverage(),
        ),
        missing=missing,
    )


def _timing(start_ns: int, end_ns: int) -> m.Timing:
    return m.Timing(
        clock_id=m.LOGICAL_CLOCK_ID,
        unit="ns",
        start_ns=str(start_ns),
        end_ns=str(end_ns),
        original_unit="logical_tick",
        resolution_ns="1",
        origin="simulation-logical-zero",
        calibration="none",
        uncertainty_ns="0",
        method="simulated",
    )


def _missing_layer(layer: int, phase: str) -> list[m.MissingField]:
    return [
        m.MissingField(
            field="kernel_timing",
            reason="unsupported",
            scope=f"layer:{layer}:{phase}",
            evidence="offline simulator has no kernel instrumentation; no kernel durations are fabricated",
        )
    ]


class SimulatorWorker:
    def __init__(
        self,
        store: JournalStore,
        run_id: str,
        request_id: str,
        limits: m.RunLimits,
        *,
        barrier_file: Path | None = None,
        writer_delay_ms: int = 0,
        writer_barrier_file: Path | None = None,
        writer_barrier_after_events: int | None = None,
        writer_fail_after_events: int | None = None,
        stop_event: threading.Event | None = None,
        created_monotonic: float | None = None,
    ):
        self.store = store
        self.run_id = run_id
        self.request_id = request_id
        self.limits = limits
        self.barrier_file = Path(barrier_file) if barrier_file else None
        self.writer_delay_ms = max(0, int(writer_delay_ms))
        self.writer_barrier_file = Path(writer_barrier_file) if writer_barrier_file else None
        self.writer_barrier_after_events = writer_barrier_after_events
        self.writer_fail_after_events = writer_fail_after_events
        self.cancel_event = threading.Event()
        self.stop_event = stop_event or threading.Event()
        self.created_monotonic = created_monotonic if created_monotonic is not None else time.monotonic()
        self.deadline_monotonic = self.created_monotonic + limits.deadline_ms / 1000.0
        self.thread: threading.Thread | None = None
        self.writer_error: Exception | None = None
        self.observations: dict[str, object] = {}

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, name=f"diag-sim-{self.run_id}", daemon=True)
        self.thread.start()

    def join(self, timeout: float | None = None) -> None:
        if self.thread is not None:
            self.thread.join(timeout=timeout)

    def request_cancel(self) -> None:
        self.cancel_event.set()

    # ------------------------------------------------------------------
    def _base_kwargs(self, *, producer_seq: int, step: int, phase: str, observed_ns: int, **extra: object) -> dict[str, object]:
        base: dict[str, object] = {
            "run_id": self.run_id,
            "request_id": self.request_id,
            "seq": "1",  # overwritten by JournalStore commit sequence
            "producer": "simulator",
            "producer_seq": str(producer_seq),
            "step": step,
            "phase": phase,
            "observed_ns": str(observed_ns),
            "missing": [],
        }
        base.update(extra)
        return base

    def _fixture_events(self) -> Iterable[tuple[m.AnyEvent, bool]]:
        return fx.fixture_events(self.run_id, self.request_id)

    def _wait_barrier(self) -> str:
        if self.barrier_file is None:
            return "ok"
        while True:
            if self.stop_event.is_set():
                return "stop"
            if self.cancel_event.is_set():
                return "cancel"
            if time.monotonic() >= self.deadline_monotonic:
                return "timeout"
            try:
                state = self.store.get_snapshot(self.run_id).state
            except ServiceError:
                return "stop"
            if state == "cancelling":
                return "cancel"
            if self.barrier_file.exists():
                return "ok"
            time.sleep(0.01)

    def _terminal_event(self, state: str, reason: str, previous_state: str, producer_seq: int, observed_ns: int) -> m.StateEvent:
        return fx.terminal_event(self.run_id, self.request_id, state, reason, previous_state, producer_seq, observed_ns)

    def _gap_event(self, producer_seq: int, observed_ns: int, dropped: list[tuple[int, str]]) -> m.GapEvent:
        return fx.gap_event(self.run_id, self.request_id, producer_seq, observed_ns, dropped)

    def _run(self) -> None:
        q = BoundedProducerQueue(self.limits.producer_queue_capacity)
        sentinel = object()
        writer_error: list[BaseException] = []
        writer_items_processed = 0
        writer_terminal_committed = False

        def writer() -> None:
            nonlocal writer_items_processed, writer_terminal_committed
            while True:
                item = q.get()
                if item is sentinel:
                    return
                if (
                    self.writer_barrier_file is not None
                    and self.writer_barrier_after_events is not None
                    and writer_items_processed >= self.writer_barrier_after_events
                ):
                    while not self.writer_barrier_file.exists():
                        if self.stop_event.is_set():
                            return
                        time.sleep(0.005)
                if self.writer_fail_after_events is not None and writer_items_processed >= self.writer_fail_after_events:
                    exc = RuntimeError("injected writer failure")
                    writer_error.append(exc)
                    self.writer_error = exc
                    return
                if self.writer_delay_ms:
                    try:
                        hurry = self.store.should_hurry(self.run_id)
                    except Exception:
                        hurry = False
                    if not hurry:
                        time.sleep(self.writer_delay_ms / 1000.0)
                try:
                    updated = self.store.append_event(self.run_id, item)
                except BaseException as exc:  # supervised below; writer exits and joins before terminal failure
                    writer_error.append(exc)
                    self.writer_error = exc
                    return
                writer_items_processed += 1
                if updated is not None and updated.kind == "state" and updated.payload.terminal:
                    writer_terminal_committed = True
                    return

        writer_thread = threading.Thread(target=writer, name=f"diag-writer-{self.run_id}", daemon=True)
        writer_thread.start()

        peak = 0
        dropped_optional = 0
        reported_dropped = 0
        dropped_list: list[tuple[int, str]] = []
        next_producer_seq = 2
        next_tick = 2

        def check_stop() -> str | None:
            if self.stop_event.is_set():
                return "stop"
            if self.cancel_event.is_set():
                return "cancel"
            if time.monotonic() >= self.deadline_monotonic:
                return "timeout"
            try:
                state = self.store.get_snapshot(self.run_id).state
            except ServiceError:
                return "stop"
            if state == "cancelling":
                return "cancel"
            if writer_error:
                return "writer_error"
            return None

        def push_control(event: m.AnyEvent, *, terminal: bool = False) -> str | None:
            nonlocal peak
            terminal_deadline = time.monotonic() + 0.5 if terminal else None
            while True:
                if self.stop_event.is_set():
                    return "stop"
                if writer_error:
                    return "writer_error"
                if not terminal:
                    if self.cancel_event.is_set():
                        return "cancel"
                    now = time.monotonic()
                    if now >= self.deadline_monotonic:
                        return "timeout"
                    try:
                        if self.store.get_snapshot(self.run_id).state == "cancelling":
                            return "cancel"
                    except ServiceError:
                        return "stop"
                    remaining = self.deadline_monotonic - now
                    wait = min(0.02, max(0.001, remaining))
                else:
                    if terminal_deadline is not None and time.monotonic() > terminal_deadline:
                        return "queue_timeout"
                    wait = 0.02
                if q.put_control(event, timeout=wait):
                    peak = max(peak, q.peak_depth)
                    return None

        def maybe_record_producer_stats() -> None:
            nonlocal reported_dropped
            delta = dropped_optional - reported_dropped
            if delta <= 0 and peak == 0:
                return
            reported_dropped = dropped_optional
            try:
                self.store.record_runtime_stats(
                    self.run_id,
                    producer_peak=max(peak, q.peak_depth),
                    producer_dropped=delta if delta > 0 else None,
                    optional_detail_dropped=delta if delta > 0 else None,
                )
            except Exception:
                pass

        terminal_emitted = False
        try:
            initial_state = self.store.get_snapshot(self.run_id).state
            if initial_state in ("cancelling", "cancelled"):
                ev = self._terminal_event("cancelled", "cancelled", initial_state, next_producer_seq, next_tick)
                if push_control(ev, terminal=True) is None:
                    terminal_emitted = True
            else:
                for event, control in self._fixture_events():
                    reason = check_stop()
                    if reason is not None:
                        if reason == "cancel":
                            ev = self._terminal_event("cancelled", "cancelled", "cancelling", next_producer_seq, next_tick)
                            if push_control(ev, terminal=True) is None:
                                terminal_emitted = True
                        elif reason == "timeout":
                            ev = self._terminal_event("timed_out", "deadline_exceeded", "running", next_producer_seq, next_tick)
                            if push_control(ev, terminal=True) is None:
                                terminal_emitted = True
                        break
                    if control:
                        reason = push_control(event)
                        if reason is not None:
                            if reason == "cancel":
                                ev = self._terminal_event("cancelled", "cancelled", "cancelling", next_producer_seq, next_tick)
                                if push_control(ev, terminal=True) is None:
                                    terminal_emitted = True
                            elif reason == "timeout":
                                ev = self._terminal_event("timed_out", "deadline_exceeded", "running", next_producer_seq, next_tick)
                                if push_control(ev, terminal=True) is None:
                                    terminal_emitted = True
                            break
                        if event.kind == "token" and event.payload.output_index == 0:
                            # Test-only barrier after first token is enqueued; absolute deadline applies.
                            barrier_result = self._wait_barrier()
                            if barrier_result == "cancel":
                                ev = self._terminal_event("cancelled", "cancelled", "cancelling", next_producer_seq + 1, next_tick + 1)
                                if push_control(ev, terminal=True) is None:
                                    terminal_emitted = True
                                break
                            if barrier_result == "timeout":
                                ev = self._terminal_event("timed_out", "deadline_exceeded", "running", next_producer_seq + 1, next_tick + 1)
                                if push_control(ev, terminal=True) is None:
                                    terminal_emitted = True
                                break
                            if barrier_result == "stop":
                                break
                        if event.kind == "state" and event.payload.state == "running":
                            next_producer_seq = 3
                        elif event.kind == "token" and event.payload.output_index == 0:
                            next_producer_seq = 9
                            next_tick = 31
                        elif event.kind == "token" and event.payload.output_index == 1:
                            next_producer_seq = 15
                            next_tick = 56
                        elif event.kind == "state" and event.payload.terminal:
                            next_producer_seq = 16
                            terminal_emitted = True
                    else:
                        if q.put_optional(event):
                            peak = max(peak, q.peak_depth)
                        else:
                            dropped_optional += 1
                            dropped_list.append((int(event.producer_seq or "0"), event.kind))
                            maybe_record_producer_stats()
                            gap_pos = event.producer_seq or "0"
                            gap_ev = self._gap_event(int(gap_pos), next_tick, dropped_list)
                            reason = push_control(gap_ev)
                            dropped_list.clear()
                            if reason is not None:
                                if reason == "cancel":
                                    ev = self._terminal_event("cancelled", "cancelled", "cancelling", next_producer_seq + 1, next_tick + 1)
                                    if push_control(ev, terminal=True) is None:
                                        terminal_emitted = True
                                elif reason == "timeout":
                                    ev = self._terminal_event("timed_out", "deadline_exceeded", "running", next_producer_seq + 1, next_tick + 1)
                                    if push_control(ev, terminal=True) is None:
                                        terminal_emitted = True
                                break
                    next_tick += 1
        finally:
            maybe_record_producer_stats()
            # Supervise and join the owned writer before any emergency terminal or slot release.
            # Phase 1 is the normal healthy drain: it may use the remaining run budget
            # (absolute deadline), not the much smaller failure cleanup grace. Delayed
            # writes are skipped by the writer once cancel/deadline wins.
            if writer_thread.is_alive():
                try:
                    q.put_control(sentinel, timeout=0.2)
                except Exception:
                    pass
                while writer_thread.is_alive():
                    if self.stop_event.is_set():
                        break
                    remaining = self.deadline_monotonic - time.monotonic()
                    if remaining <= 0:
                        break
                    writer_thread.join(timeout=min(0.05, remaining))
                # The writer records writer_error immediately before returning; allow that
                # tiny exit race without consuming cleanup grace or falsely quarantining.
                if writer_thread.is_alive() and writer_error:
                    writer_thread.join(timeout=0.05)
                # Phase 2 is bounded failure cleanup only if a healthy drain/failed join
                # did not finish. A truly unjoinable writer is explicitly quarantined.
                if writer_thread.is_alive():
                    cleanup_deadline = time.monotonic() + max(0.0, self.limits.cleanup_grace_ms / 1000.0)
                    while writer_thread.is_alive():
                        remaining = cleanup_deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        writer_thread.join(timeout=min(0.02, remaining))
            else:
                writer_thread.join(timeout=0.05)
            writer_joined = not writer_thread.is_alive()
            if not writer_joined:
                try:
                    self.store.quarantine("writer_join_timeout")
                except Exception:
                    pass
            terminal_committed = False
            if writer_joined:
                try:
                    snap = self.store.get_snapshot(self.run_id)
                    terminal_committed = snap.terminal
                except Exception as exc:
                    try:
                        self.store.quarantine(f"snapshot_failed:{type(exc).__name__}")
                    except Exception:
                        pass
                    snap = None
                if not terminal_committed and snap is not None and not self.stop_event.is_set():
                    try:
                        if writer_error:
                            state, reason = "failed", "writer_error"
                        elif snap.state == "cancelling" or self.cancel_event.is_set():
                            state, reason = "cancelled", "cancelled"
                        elif self.store.deadline_passed(self.run_id):
                            state, reason = "timed_out", "deadline_exceeded"
                        else:
                            state, reason = "failed", "worker_missing_terminal"
                        ev = self._terminal_event(state, reason, snap.state, next_producer_seq + 1, next_tick + 1)
                        self.store.append_event(self.run_id, ev)
                        snap2 = self.store.get_snapshot(self.run_id)
                        terminal_committed = snap2.terminal
                        if not terminal_committed:
                            self.store.quarantine("emergency_terminal_not_committed")
                    except Exception as exc:
                        try:
                            self.store.quarantine(f"emergency_terminal_failed:{type(exc).__name__}")
                        except Exception:
                            pass
            self.observations = {
                "peak_producer_queue_depth": max(peak, q.peak_depth),
                "producer_queue_capacity": q.capacity,
                "producer_dropped_optional": q.dropped_optional,
                "terminal_enqueued": terminal_emitted,
                "terminal_committed": terminal_committed,
                "writer_joined": writer_joined,
                "writer_terminal_committed": writer_terminal_committed,
                "quarantined": self.store.quarantined,
            }


class RunManager:
    """Owns explicit worker threads for one service process."""

    def __init__(
        self,
        store: JournalStore,
        *,
        test_barrier_file: Path | None = None,
        test_writer_delay_ms: int = 0,
        test_writer_barrier_file: Path | None = None,
        test_writer_barrier_after_events: int | None = None,
        test_writer_fail_after_events: int | None = None,
        iq_profile: IqStdioProfile | None = None,
    ):
        self.store = store
        self.test_barrier_file = Path(test_barrier_file) if test_barrier_file else None
        self.test_writer_delay_ms = test_writer_delay_ms
        self.test_writer_barrier_file = Path(test_writer_barrier_file) if test_writer_barrier_file else None
        self.test_writer_barrier_after_events = test_writer_barrier_after_events
        self._test_writer_fail_after_events = test_writer_fail_after_events
        self.iq_profile = iq_profile
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._workers: dict[str, Any] = {}

    def register_worker(self, run_id: str, worker: Any) -> None:
        with self._lock:
            self._workers[run_id] = worker

    def get_worker_observations(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            worker = self._workers.get(run_id)
        if worker is None:
            return {}
        inner = getattr(worker, "worker", worker)
        obs = getattr(inner, "observations", {})
        return dict(obs) if isinstance(obs, dict) else {}

    def _reap_finished_workers(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
        for worker in workers:
            if worker.thread is None or not worker.thread.is_alive():
                continue
            try:
                snap = self.store.get_snapshot(worker.run_id)
            except Exception:
                continue
            if snap.terminal:
                worker.join(timeout=2.0)

    def start_run(self, request: m.RunStartRequest, principal: str = "operator") -> tuple[m.RunRef, bool]:
        iq_input_ids: list[int] | None = None
        iq_max_new: int | None = None
        if request.source.kind == "engine":
            if self.iq_profile is None:
                raise ServiceError(
                    403,
                    "engine_start_denied",
                    "Offline slice denies engine/worker starts; only the immutable simulated fixture is available",
                    request_id=request.request_id,
                    details={
                        "source_kind": "engine",
                        "engine": request.source.engine,
                        "reason": "iq_stdio_adapter_default_disabled",
                    },
                )
            if request.preset != "raw_ids_v1":
                raise ServiceError(
                    400,
                    "invalid_request",
                    "engine iq_stdio source requires preset raw_ids_v1",
                    request_id=request.request_id,
                    details={"field": "preset"},
                )
            if request.source.input_ids is None or request.source.max_new_tokens is None:
                missing = []
                if request.source.input_ids is None:
                    missing.append("source.input_ids")
                if request.source.max_new_tokens is None:
                    missing.append("source.max_new_tokens")
                raise ServiceError(
                    400,
                    "invalid_request",
                    "engine iq_stdio source requires raw input_ids and max_new_tokens",
                    request_id=request.request_id,
                    details={"fields": ",".join(missing)},
                )
            iq_input_ids = list(request.source.input_ids)
            iq_max_new = int(request.source.max_new_tokens)
            from .adapters.iq_stdio.events import build_iq_descriptor

            descriptor = build_iq_descriptor("run_000000000000", request, self.iq_profile)
        else:
            if request.preset != "sim_two_token_v1":
                raise ServiceError(
                    400,
                    "invalid_request",
                    "simulated source requires preset sim_two_token_v1",
                    request_id=request.request_id,
                    details={"field": "preset"},
                )
            descriptor = build_descriptor(request)
        body_sha = hashlib.sha256(canonical_json_bytes(request.model_dump(mode="json"))).hexdigest()
        created_monotonic = time.monotonic()
        self._reap_finished_workers()
        ref, created = self.store.create_run(request, descriptor, body_sha, principal=principal)
        if created:
            if request.source.kind == "engine":
                assert self.iq_profile is not None and iq_input_ids is not None and iq_max_new is not None
                from .adapters.iq_stdio.worker import IqStdioWorker

                worker: Any = IqStdioWorker(
                    self.store,
                    ref.run_id,
                    request.request_id,
                    request.limits,
                    input_ids=iq_input_ids,
                    max_new_tokens=iq_max_new,
                    profile=self.iq_profile,
                    stop_event=self.stop_event,
                    created_monotonic=created_monotonic,
                )
            else:
                fail_after = self._test_writer_fail_after_events
                if fail_after is not None:
                    self._test_writer_fail_after_events = None
                worker = SimulatorWorker(
                    self.store,
                    ref.run_id,
                    request.request_id,
                    request.limits,
                    barrier_file=self.test_barrier_file,
                    writer_delay_ms=self.test_writer_delay_ms,
                    writer_barrier_file=self.test_writer_barrier_file,
                    writer_barrier_after_events=self.test_writer_barrier_after_events,
                    writer_fail_after_events=fail_after,
                    stop_event=self.stop_event,
                    created_monotonic=created_monotonic,
                )
            with self._lock:
                self._workers[ref.run_id] = worker
            worker.start()
        return ref, created

    def cancel_run(
        self,
        request: m.RunCancelRequest,
        principal: str = "operator",
        *,
        expected_binding: dict[str, str] | None = None,
    ) -> m.RunSnapshot:
        with self._lock:
            worker = self._workers.get(request.run_id)
        gate = getattr(worker, "gate_lock", None)
        if gate is not None:
            gate.acquire()
        try:
            snapshot, signal_worker = self.store.cancel_run(
                request,
                principal=principal,
                expected_binding=expected_binding,
            )
            if signal_worker and worker is not None:
                worker.request_cancel()
            return snapshot
        finally:
            if gate is not None:
                gate.release()

    def shutdown(self) -> None:
        self.stop_event.set()
        with self._lock:
            workers = list(self._workers.values())
        for worker in workers:
            worker.join(timeout=2.0)
