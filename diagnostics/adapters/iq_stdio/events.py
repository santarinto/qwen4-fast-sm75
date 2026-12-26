"""Typed descriptor/event builders for the offline fake IQ stdio worker.

No layer, copy, CPU, kernel or device timing events are fabricated.  Only
lifecycle state events, observed token events stamped once per received burst,
and bounded error records are emitted.
"""
from __future__ import annotations

import hashlib
from typing import Any

from ... import BASE_COMMIT
from ... import fixture as fx
from ... import models as m
from ...errors import ServiceError
from ...jsonutil import canonical_json_bytes
from .profile import IqStdioProfile

IQ_PRODUCER = "iq_stdio"
IQ_CLOCK_ID = "diag.monotonic.v1"
IQ_FIXTURE_ID = "raw_ids_v1"


def iq_clock_descriptor() -> m.ClockDescriptor:
    return m.ClockDescriptor(
        clock_id=IQ_CLOCK_ID,
        unit="ns",
        monotonic=True,
        resolution_ns="1",
        origin="service-monotonic",
        calibration="none",
        uncertainty_ns="0",
        method="measured",
        description=(
            "Service monotonic clock stamped once when a child stdout line/burst "
            "or terminal transition is observed; not device, GPU or model timing."
        ),
    )


def _raw_ids_and_count(request: m.RunStartRequest) -> tuple[list[int], int]:
    source = request.source
    if source.kind != "engine" or source.engine != "iq_stdio":
        raise ServiceError(400, "invalid_request", "IQ stdio descriptor requires engine iq_stdio source")
    if request.preset != IQ_FIXTURE_ID:
        raise ServiceError(
            400,
            "invalid_request",
            "engine iq_stdio source requires preset raw_ids_v1",
            request_id=request.request_id,
            details={"field": "preset"},
        )
    if source.input_ids is None or source.max_new_tokens is None:
        missing = []
        if source.input_ids is None:
            missing.append("source.input_ids")
        if source.max_new_tokens is None:
            missing.append("source.max_new_tokens")
        raise ServiceError(
            400,
            "invalid_request",
            "engine iq_stdio source requires raw input_ids and max_new_tokens",
            request_id=request.request_id,
            details={"fields": ",".join(missing)},
        )
    return list(source.input_ids), int(source.max_new_tokens)


def build_iq_descriptor(run_id: str, request: m.RunStartRequest, profile: IqStdioProfile) -> m.RunDescriptor:
    input_ids, max_new_tokens = _raw_ids_and_count(request)
    input_digest = hashlib.sha256(canonical_json_bytes({"input_ids": input_ids})).hexdigest()
    missing = [
        m.MissingField(
            field="model_id",
            reason="not_applicable",
            scope="run",
            evidence="owned offline fake CPU IQ stdio child; no model is loaded",
        ),
        m.MissingField(
            field="model_revision",
            reason="not_applicable",
            scope="run",
            evidence="owned offline fake CPU IQ stdio child; no model revision exists",
        ),
        m.MissingField(
            field="weights_sha256",
            reason="not_applicable",
            scope="run",
            evidence="owned offline fake CPU IQ stdio child; no model weights exist",
        ),
        m.MissingField(
            field="template_sha256",
            reason="not_applicable",
            scope="run",
            evidence="gen nospec raw IDs only; no chat template is applied",
        ),
        m.MissingField(
            field="tokenizer_sha256",
            reason="not_applicable",
            scope="run",
            evidence="gen nospec raw IDs only; no tokenizer/detokenization is applied",
        ),
        m.MissingField(
            field="layer_timing",
            reason="unsupported",
            scope="run",
            evidence="pinned IQ stdio protocol exposes no layer spans; none are fabricated",
        ),
        m.MissingField(
            field="device_timing",
            reason="unsupported",
            scope="run",
            evidence="pinned IQ stdio protocol exposes no device timestamps; none are fabricated",
        ),
        m.MissingField.model_validate(m.FIXTURE_MISSING_KERNEL),
    ]
    return m.RunDescriptor(
        run_id=run_id,
        start_request_id=request.request_id,
        adapter="iq_stdio",
        adapter_version=profile.adapter_version,
        fixture_id=IQ_FIXTURE_ID,
        fixture_sha256=profile.profile_sha256,
        evidence_source="simulated",
        capture_class="plain",
        model_id=None,
        model_revision=None,
        weights_sha256=None,
        source_commit=BASE_COMMIT,
        source_patch_sha256=None,
        binary_sha256=profile.fixed_worker_sha256,
        quant=None,
        mode="fake_cpu",
        template_sha256=None,
        tokenizer_sha256=None,
        input_ids=input_ids,
        input_digest_sha256=input_digest,
        sampling_seed=0,
        device_map=[
            m.DeviceDescriptor(
                device_ref="fake-iq-cpu-0",
                role="owned fixed fake CPU IQ stdio child; no model or GPU",
                rank=0,
            )
        ],
        clocks=[iq_clock_descriptor()],
        limits=request.limits,
        coverage=m.Coverage(
            layers=[],
            positions=list(range(len(input_ids) + max_new_tokens)),
            expected_output_count=max_new_tokens,
            cpu_spans=0,
            copies=0,
            fixture_event_count=0,
            kernel_timing=m.KernelTimingCoverage(),
        ),
        missing=missing,
    )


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
        "seq": "1",
        "producer": IQ_PRODUCER,
        "producer_seq": str(producer_seq),
        "step": step,
        "phase": phase,
        "observed_ns": str(observed_ns),
        "missing": [],
    }
    base.update(extra)
    return base


def accepted_event(run_id: str, request_id: str, observed_ns: int) -> m.StateEvent:
    return m.StateEvent(
        **_base_kwargs(run_id, request_id, producer_seq=1, step=0, phase="run", observed_ns=observed_ns),
        kind="state",
        payload=m.StatePayload(state="accepted", previous_state=None, reason="run_start", terminal=False),
    )


def running_event(run_id: str, request_id: str, observed_ns: int) -> m.StateEvent:
    return m.StateEvent(
        **_base_kwargs(run_id, request_id, producer_seq=2, step=0, phase="run", observed_ns=observed_ns),
        kind="state",
        payload=m.StatePayload(state="running", previous_state="accepted", reason="iq_child_started", terminal=False),
    )


def token_event(
    run_id: str,
    request_id: str,
    *,
    token_id: int,
    output_index: int,
    input_count: int,
    max_new_tokens: int,
    burst_index: int,
    observed_ns: int,
) -> m.TokenEvent:
    position = input_count + output_index
    return m.TokenEvent(
        **_base_kwargs(
            run_id,
            request_id,
            producer_seq=3 + burst_index,
            step=burst_index,
            phase="prefill" if output_index == 0 else "decode",
            observed_ns=observed_ns,
            position=position,
            position_count=input_count + max_new_tokens,
            token_id=token_id,
        ),
        kind="token",
        payload=m.TokenPayload(token_id=token_id, output_index=output_index, position=position),
    )


def error_event(
    run_id: str,
    request_id: str,
    *,
    code: str,
    message: str,
    observed_ns: int,
) -> m.ErrorEvent:
    app_code = code[:128]
    app_message = message[:512]
    return m.ErrorEvent(
        **_base_kwargs(run_id, request_id, producer_seq=99, step=0, phase="run", observed_ns=observed_ns),
        kind="error",
        payload=m.ErrorPayload(code=app_code, message=app_message, scope="iq_stdio_child"),
    )


def terminal_event(
    run_id: str,
    request_id: str,
    *,
    state: str,
    reason: str,
    previous_state: str,
    observed_ns: int,
    producer_seq: int = 999,
) -> m.StateEvent:
    return m.StateEvent(
        **_base_kwargs(
            run_id,
            request_id,
            producer_seq=producer_seq,
            step=0,
            phase="terminal",
            observed_ns=observed_ns,
        ),
        kind="state",
        payload=m.StatePayload(
            state=state,
            previous_state=previous_state,
            reason=reason[:256],
            terminal=True,
        ),
    )


def gap_event(run_id: str, request_id: str, observed_ns: int) -> m.GapEvent:
    return fx.gap_event(run_id, request_id, 99, observed_ns, [(99, "layer_begin")])


def preflight_iq_limits(request: m.RunStartRequest, limits: m.RunLimits, service_limits: m.ServiceLimits) -> dict[str, int]:
    """Reject impossible IQ event/run caps before admitting a run.

    Uses the actual request's input/output counts plus conservative terminal,
    error and gap event sizes so no valid IQ request can strand the slot.
    """
    input_ids, max_new_tokens = _raw_ids_and_count(request)
    placeholder_run = "run_000000000000"
    request_id = request.request_id
    # Conservative monotonic timestamp width (20 decimal digits) so actual measured
    # stamps cannot exceed the preflighted event size.
    observed_ns = 10**20 - 1
    candidates: list[tuple[str, m.AnyEvent]] = [
        ("accepted", accepted_event(placeholder_run, request_id, observed_ns)),
        ("running", running_event(placeholder_run, request_id, observed_ns)),
        ("gap", gap_event(placeholder_run, request_id, observed_ns)),
    ]
    for index in range(max_new_tokens):
        candidates.append(
            (
                f"token[{index}]",
                token_event(
                    placeholder_run,
                    request_id,
                    token_id=1_000_000_000,
                    output_index=index,
                    input_count=len(input_ids),
                    max_new_tokens=max_new_tokens,
                    burst_index=index,
                    observed_ns=observed_ns - index,
                ),
            )
        )
    candidates.append(
        (
            "error",
            error_event(
                placeholder_run,
                request_id,
                code="engine_stderr_pressure",
                message="x" * 512,
                observed_ns=observed_ns,
            ),
        )
    )
    for state, reason, previous in (
        ("succeeded", "child_done", "running"),
        ("failed", "engine_malformed_line", "running"),
        ("timed_out", "deadline_exceeded", "running"),
        ("cancelled", "cancelled", "cancelling"),
        ("interrupted", "service_restart", "running"),
    ):
        candidates.append(
            (
                f"terminal:{state}",
                terminal_event(
                    placeholder_run,
                    request_id,
                    state=state,
                    reason=reason,
                    previous_state=previous,
                    observed_ns=observed_ns,
                    producer_seq=999,
                ),
            )
        )

    def sized(event: m.AnyEvent, seq: str) -> int:
        return len(canonical_json_bytes(event.model_copy(update={"seq": seq}).model_dump(mode="json")))

    sizes = [sized(event, str(i + 1)) for i, event in enumerate([c[1] for c in candidates])]
    largest_label, largest = max(zip([c[0] for c in candidates], sizes), key=lambda item: item[1])
    # Conservative byte budget: accepted + running + tokens + error + terminal + gap.
    total_bytes = sum(sizes)
    if largest > limits.max_event_bytes:
        raise ServiceError(
            400,
            "limits_infeasible",
            f"max_event_bytes={limits.max_event_bytes} cannot hold IQ stdio events; minimum is {largest}",
            request_id=request_id,
            details={
                "required_max_event_bytes": largest,
                "provided_max_event_bytes": limits.max_event_bytes,
                "largest_event": largest_label,
            },
        )
    if largest > service_limits.max_event_bytes:
        raise ServiceError(
            400,
            "limits_infeasible",
            f"service max_event_bytes={service_limits.max_event_bytes} cannot hold IQ stdio events; minimum is {largest}",
            request_id=request_id,
            details={"required_max_event_bytes": largest, "service_max_event_bytes": service_limits.max_event_bytes},
        )
    if total_bytes > service_limits.max_run_bytes:
        raise ServiceError(
            400,
            "limits_infeasible",
            "conservative IQ stdio event budget exceeds service max_run_bytes",
            request_id=request_id,
            details={"required_run_bytes": total_bytes, "max_run_bytes": service_limits.max_run_bytes},
        )
    if len(candidates) > service_limits.max_events_per_run:
        raise ServiceError(
            400,
            "limits_infeasible",
            "conservative IQ stdio event count exceeds service max_events_per_run",
            request_id=request_id,
            details={"required_events": len(candidates), "max_events_per_run": service_limits.max_events_per_run},
        )
    return {
        "required_max_event_bytes": largest,
        "largest_event": largest_label,
        "fixture_bytes": total_bytes,
        "fixture_events": len(candidates),
    }
