"""Immutable offline fixture event builders and admission preflight.

No engine, model, GPU or process is launched.  Event sizes are preflighted
before a run is admitted so a valid cap cannot strand the single run slot.
"""
from __future__ import annotations

from typing import Iterable

from . import models as m
from .errors import ServiceError
from .jsonutil import canonical_json_bytes


def _base_kwargs(
    run_id: str,
    request_id: str,
    *,
    producer_seq: int,
    step: int,
    phase: str,
    observed_ns: int,
    **extra: object,
) -> dict[str, object]:
    base: dict[str, object] = {
        "run_id": run_id,
        "request_id": request_id,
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


def accepted_event(run_id: str, request_id: str, *, producer: str = "simulator") -> m.StateEvent:
    return m.StateEvent(
        run_id=run_id,
        request_id=request_id,
        seq="1",
        producer=producer,
        producer_seq="1",
        step=0,
        phase="run",
        observed_ns="0",
        kind="state",
        payload=m.StatePayload(state="accepted", previous_state=None, reason="run_start", terminal=False),
        missing=[],
    )


def terminal_event(
    run_id: str,
    request_id: str,
    state: str,
    reason: str,
    previous_state: str,
    producer_seq: int,
    observed_ns: int,
) -> m.StateEvent:
    return m.StateEvent(
        **_base_kwargs(run_id, request_id, producer_seq=producer_seq, step=1, phase="terminal", observed_ns=observed_ns),
        kind="state",
        payload=m.StatePayload(state=state, previous_state=previous_state, reason=reason, terminal=True),
    )


def gap_event(run_id: str, request_id: str, producer_seq: int, observed_ns: int, dropped: list[tuple[int, str]]) -> m.GapEvent:
    kinds: list[str] = []
    for _, kind in dropped:
        if kind not in kinds:
            kinds.append(kind)
    return m.GapEvent(
        **_base_kwargs(run_id, request_id, producer_seq=producer_seq, step=0, phase="run", observed_ns=observed_ns),
        kind="gap",
        payload=m.GapPayload(
            scope="producer_queue",
            reason="producer_queue_overflow",
            dropped_count=len(dropped),
            dropped_kinds=kinds,  # type: ignore[arg-type]
            from_seq=str(dropped[0][0]),
            to_seq=str(dropped[-1][0]),
            recovery_cursor=None,
        ),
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

def fixture_events(run_id: str, request_id: str) -> Iterable[tuple[m.AnyEvent, bool]]:
    """Yield (event, is_control) for the 14 events after accepted.

    Control events are running/token/terminal; optional detail events are
    CPU/layer/copy records and may be dropped first if the test queue
    overflows, producing a durable gap event.
    """
    # producer_seq starts at 2 because accepted is producer_seq 1.
    yield (
        m.StateEvent(
            **_base_kwargs(run_id, request_id, producer_seq=2, step=0, phase="run", observed_ns=1),
            kind="state",
            payload=m.StatePayload(state="running", previous_state="accepted", reason="worker_started", terminal=False),
        ),
        True,
    )
    yield (
        m.CpuEvent(
            **_base_kwargs(run_id, request_id, producer_seq=3, step=0, phase="prefill", observed_ns=10),
            kind="cpu",
            payload=m.CpuPayload(timing=_timing(10, 30)),
        ),
        False,
    )
    for layer in (0, 1):
        started = 10 if layer == 0 else 18
        ended = 18 if layer == 0 else 29
        span = f"layer-{layer}-prefill"
        yield (
            m.LayerBeginEvent(
                **_base_kwargs(run_id, request_id,
                    producer_seq=4 + layer * 2,
                    step=0,
                    phase="prefill",
                    observed_ns=started,
                    layer=layer,
                    rank=0,
                    device_ref="sim-device-0",
                    span_id=span,
                    position_count=4,
                    missing=_missing_layer(layer, "prefill"),
                ),
                kind="layer_begin",
                payload=m.LayerBeginPayload(
                    semantic_operation="prefill_layer",
                    occurrence=0,
                    layer=layer,
                    rank=0,
                    position_start=0,
                    position_end=1,
                    started_at_ns=str(started),
                ),
            ),
            False,
        )
        yield (
            m.LayerEndEvent(
                **_base_kwargs(run_id, request_id,
                    producer_seq=5 + layer * 2,
                    step=0,
                    phase="prefill",
                    observed_ns=ended,
                    layer=layer,
                    rank=0,
                    device_ref="sim-device-0",
                    span_id=span,
                    position_count=4,
                    missing=_missing_layer(layer, "prefill"),
                ),
                kind="layer_end",
                payload=m.LayerEndPayload(
                    semantic_operation="prefill_layer",
                    occurrence=0,
                    layer=layer,
                    rank=0,
                    position_start=0,
                    position_end=1,
                    timing=_timing(started, ended),
                ),
            ),
            False,
        )
    yield (
        m.TokenEvent(
            **_base_kwargs(run_id, request_id,
                producer_seq=8,
                step=0,
                phase="prefill",
                observed_ns=30,
                position=2,
                position_count=4,
                token_id=m.OUTPUT_IDS[0],
                device_ref="sim-device-0",
            ),
            kind="token",
            payload=m.TokenPayload(token_id=m.OUTPUT_IDS[0], output_index=0, position=2),
        ),
        True,
    )
    # Barrier is applied by the worker after this first token event.
    yield (
        m.CopyEvent(
            **_base_kwargs(run_id, request_id,
                producer_seq=9,
                step=1,
                phase="decode",
                observed_ns=40,
                position=3,
                position_count=4,
                device_ref="sim-device-0",
                span_id="copy-decode-1",
            ),
            kind="copy",
            payload=m.CopyPayload(
                semantic_operation="decode_input_copy",
                direction="H2D",
                bytes=8,
                source="host",
                destination="sim-device-0",
                timing=_timing(40, 42),
            ),
        ),
        False,
    )
    for layer in (0, 1):
        started = 42 if layer == 0 else 48
        ended = 48 if layer == 0 else 55
        span = f"layer-{layer}-decode-1"
        yield (
            m.LayerBeginEvent(
                **_base_kwargs(run_id, request_id,
                    producer_seq=10 + layer * 2,
                    step=1,
                    phase="decode",
                    observed_ns=started,
                    position=3,
                    position_count=4,
                    layer=layer,
                    rank=0,
                    device_ref="sim-device-0",
                    span_id=span,
                    missing=_missing_layer(layer, "decode"),
                ),
                kind="layer_begin",
                payload=m.LayerBeginPayload(
                    semantic_operation="decode_layer",
                    occurrence=1,
                    layer=layer,
                    rank=0,
                    position_start=3,
                    position_end=3,
                    started_at_ns=str(started),
                ),
            ),
            False,
        )
        yield (
            m.LayerEndEvent(
                **_base_kwargs(run_id, request_id,
                    producer_seq=11 + layer * 2,
                    step=1,
                    phase="decode",
                    observed_ns=ended,
                    position=3,
                    position_count=4,
                    layer=layer,
                    rank=0,
                    device_ref="sim-device-0",
                    span_id=span,
                    missing=_missing_layer(layer, "decode"),
                ),
                kind="layer_end",
                payload=m.LayerEndPayload(
                    semantic_operation="decode_layer",
                    occurrence=1,
                    layer=layer,
                    rank=0,
                    position_start=3,
                    position_end=3,
                    timing=_timing(started, ended),
                ),
            ),
            False,
        )
    yield (
        m.TokenEvent(
            **_base_kwargs(run_id, request_id,
                producer_seq=14,
                step=1,
                phase="decode",
                observed_ns=55,
                position=3,
                position_count=4,
                token_id=m.OUTPUT_IDS[1],
                device_ref="sim-device-0",
            ),
            kind="token",
            payload=m.TokenPayload(token_id=m.OUTPUT_IDS[1], output_index=1, position=3),
        ),
        True,
    )
    yield (
        m.StateEvent(
            **_base_kwargs(run_id, request_id, producer_seq=15, step=1, phase="terminal", observed_ns=56),
            kind="state",
            payload=m.StatePayload(
                state="succeeded",
                previous_state="running",
                reason="fixture_completed",
                terminal=True,
            ),
        ),
        True,
    )

def preflight_limits(request_id: str, limits: m.RunLimits, service_limits: m.ServiceLimits) -> dict[str, int]:
    """Reject limits that cannot hold the frozen fixture before admission.

    Every normal fixture event plus terminal/cancellation/gap variants must fit
    max_event_bytes; the full fixture must fit the per-run journal byte cap.
    """
    placeholder_run = "run_000000000000"
    normal = [accepted_event(placeholder_run, request_id)]
    normal.extend(event for event, _control in fixture_events(placeholder_run, request_id))
    # Compute sizes with conservative 3-digit seq values (actual fixture seqs are < 100).
    def sized(event: m.AnyEvent, seq: str) -> int:
        return len(canonical_json_bytes(event.model_copy(update={"seq": seq}).model_dump(mode="json")))

    normal_sizes = [sized(event, str(i + 1)) for i, event in enumerate(normal)]
    total_bytes = sum(normal_sizes)
    candidates: list[tuple[str, int]] = [(f"normal[{i + 1}]", size) for i, size in enumerate(normal_sizes)]
    for state, reason, previous in (
        ("cancelled", "cancelled", "cancelling"),
        ("timed_out", "deadline_exceeded", "running"),
        ("failed", "writer_error", "running"),
        ("failed", "worker_missing_terminal", "running"),
        ("interrupted", "service_restart", "running"),
        ("succeeded", "fixture_completed", "running"),
    ):
        ev = terminal_event(placeholder_run, request_id, state, reason, previous, 99, 999)
        candidates.append((f"terminal:{state}:{reason}", sized(ev, "999")))
    cancel_state = m.StateEvent(
        run_id=placeholder_run,
        request_id=request_id,
        seq="4",
        producer="service",
        producer_seq="99",
        step=0,
        phase="run",
        observed_ns="99",
        kind="state",
        payload=m.StatePayload(state="cancelling", previous_state="running", reason="cancel_requested", terminal=False),
        missing=[],
    )
    candidates.append(("state:cancelling", sized(cancel_state, "999")))
    gap = gap_event(placeholder_run, request_id, 99, 999, [(99, "layer_begin")])
    candidates.append(("gap:producer", sized(gap, "999")))
    # A gap carrying every kind is a conservative upper bound for gap events.
    all_kinds = ["state", "token", "layer_begin", "layer_end", "cpu", "kernel", "copy", "wait", "counter", "tensor", "error", "gap", "result"]
    gap_all = gap_event(placeholder_run, request_id, 99, 999, [(99, k) for k in all_kinds])
    candidates.append(("gap:all_kinds", sized(gap_all, "999")))
    largest_kind, largest = max(candidates, key=lambda item: item[1])
    if largest > limits.max_event_bytes:
        raise ServiceError(
            400,
            "limits_infeasible",
            f"max_event_bytes={limits.max_event_bytes} cannot hold frozen fixture events; minimum is {largest}",
            request_id=request_id,
            details={
                "required_max_event_bytes": largest,
                "provided_max_event_bytes": limits.max_event_bytes,
                "largest_event": largest_kind,
            },
        )
    if largest > service_limits.max_event_bytes:
        raise ServiceError(
            400,
            "limits_infeasible",
            f"service max_event_bytes={service_limits.max_event_bytes} cannot hold frozen fixture events; minimum is {largest}",
            request_id=request_id,
            details={"required_max_event_bytes": largest, "service_max_event_bytes": service_limits.max_event_bytes},
        )
    if total_bytes > service_limits.max_run_bytes:
        raise ServiceError(
            400,
            "limits_infeasible",
            "frozen fixture exceeds service max_run_bytes",
            request_id=request_id,
            details={"fixture_bytes": total_bytes, "max_run_bytes": service_limits.max_run_bytes},
        )
    if len(normal) > service_limits.max_events_per_run:
        raise ServiceError(
            400,
            "limits_infeasible",
            "frozen fixture exceeds service max_events_per_run",
            request_id=request_id,
            details={"fixture_events": len(normal), "max_events_per_run": service_limits.max_events_per_run},
        )
    return {
        "required_max_event_bytes": largest,
        "largest_event": largest_kind,
        "fixture_bytes": total_bytes,
        "fixture_events": len(normal),
    }
