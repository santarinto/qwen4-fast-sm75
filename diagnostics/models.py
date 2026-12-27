"""Typed wire contract for diagnostics API v1.

All schemas, OpenAPI, TypeScript bindings and MCP tool schemas are derived
from these models in diagnostics.registry.
"""
from __future__ import annotations

import hashlib
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from . import BASE_COMMIT, SCHEMA_VERSION, SERVICE_VERSION, SLICE_ID
from .jsonutil import canonical_json_bytes


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


NonNegIntStr = Annotated[str, StringConstraints(pattern=r"^(0|[1-9][0-9]*)$")]
PosIntStr = Annotated[str, StringConstraints(pattern=r"^[1-9][0-9]*$")]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
RunId = Annotated[str, StringConstraints(pattern=r"^run_[0-9a-f]{12}$")]
RequestId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")]

RunState = Literal[
    "accepted",
    "running",
    "succeeded",
    "failed",
    "timed_out",
    "cancelling",
    "cancelled",
    "interrupted",
]
TerminalState = Literal["succeeded", "failed", "timed_out", "cancelled", "interrupted"]
EventPhase = Literal["run", "prefill", "decode", "terminal"]
EventKind = Literal[
    "state",
    "token",
    "layer_begin",
    "layer_end",
    "cpu",
    "kernel",
    "copy",
    "wait",
    "counter",
    "tensor",
    "error",
    "gap",
    "result",
]
MissingReason = Literal[
    "unavailable",
    "unsupported",
    "not_applicable",
    "dropped",
    "redacted",
    "unaligned",
    "truncated",
    "invalid",
]

# ---------------------------------------------------------------------------
# Immutable simulated fixture
# ---------------------------------------------------------------------------

PRESET_ID = "sim_two_token_v1"
SIM_ADAPTER_VERSION = "1.0.0"
LOGICAL_CLOCK_ID = "sim.logical.v1"
INPUT_IDS = [101, 102]
OUTPUT_IDS = [201, 202]
FIXTURE_LAYERS = [0, 1]
FIXTURE_MISSING_KERNEL = {
    "field": "kernel_timing",
    "reason": "unsupported",
    "scope": "run",
    "evidence": "offline simulator has no kernel instrumentation; no kernel durations are fabricated",
}
FIXTURE_SPEC = {
    "preset": PRESET_ID,
    "input_ids": INPUT_IDS,
    "output_ids": OUTPUT_IDS,
    "layers": FIXTURE_LAYERS,
    "logical_ticks": True,
    "clock_id": LOGICAL_CLOCK_ID,
    "adapter": "simulator",
    "adapter_version": SIM_ADAPTER_VERSION,
}
FIXTURE_SHA256 = hashlib.sha256(canonical_json_bytes(FIXTURE_SPEC)).hexdigest()
FIXTURE_INPUT_DIGEST = hashlib.sha256(canonical_json_bytes({"input_ids": INPUT_IDS})).hexdigest()


class MissingField(StrictModel):
    field: str = Field(min_length=1, max_length=128)
    reason: MissingReason
    scope: str = Field(min_length=1, max_length=128)
    evidence: str | None = Field(default=None, max_length=256)


class ClockDescriptor(StrictModel):
    clock_id: str = Field(min_length=1, max_length=64)
    unit: Literal["ns"] = "ns"
    monotonic: bool = True
    resolution_ns: PosIntStr = "1"
    origin: str = "simulation-logical-zero"
    calibration: str = "none"
    uncertainty_ns: NonNegIntStr = "0"
    method: Literal["simulated", "measured"] = "simulated"
    description: str = (
        "Synthetic logical tick clock: 1 tick = 1 simulated ns, not wall time, "
        "not device time and not a performance measurement."
    )


class Timing(StrictModel):
    clock_id: str = Field(min_length=1, max_length=64)
    unit: Literal["ns"] = "ns"
    start_ns: NonNegIntStr
    end_ns: NonNegIntStr
    original_unit: Literal["logical_tick"] = "logical_tick"
    resolution_ns: PosIntStr = "1"
    origin: str = "simulation-logical-zero"
    calibration: str = "none"
    uncertainty_ns: NonNegIntStr = "0"
    method: Literal["measured", "derived", "estimated", "simulated"]

    @model_validator(mode="after")
    def _ordered_interval(self) -> "Timing":
        if int(self.end_ns) < int(self.start_ns):
            raise ValueError("end_ns must be >= start_ns on the same clock")
        return self


class DeviceDescriptor(StrictModel):
    device_ref: str = Field(min_length=1, max_length=128)
    role: str = Field(min_length=1, max_length=128)
    rank: int = Field(ge=0, le=1024)


class KernelTimingCoverage(StrictModel):
    available: Literal[False] = False
    reason: Literal["unsupported"] = "unsupported"
    note: str = (
        "Offline simulator marks kernel timing unavailable; no kernel events, "
        "durations or speed values are invented."
    )


class Coverage(StrictModel):
    layers: list[int]
    positions: list[int]
    expected_output_count: int = Field(ge=0, le=8)
    cpu_spans: int = Field(ge=0, le=16)
    copies: int = Field(ge=0, le=16)
    fixture_event_count: int = Field(ge=0, le=64)
    kernel_timing: KernelTimingCoverage


class FixtureDescriptor(StrictModel):
    preset: Literal["sim_two_token_v1"] = "sim_two_token_v1"
    fixture_id: Literal["sim_two_token_v1"] = "sim_two_token_v1"
    fixture_sha256: Sha256
    input_ids: list[int]
    output_ids: list[int]
    layers: list[int]
    logical_ticks: list[int] = [0, 1, 10, 30, 40, 55, 56]
    description: str = (
        "Immutable synthetic two-input/two-output fixture (layers 0 and 1, "
        "prefill CPU span, decode copy, simulated logical ticks only)."
    )


# ---------------------------------------------------------------------------
# Limits and requests
# ---------------------------------------------------------------------------


class ServiceLimits(StrictModel):
    max_active_runs: int = 1
    max_queued_runs: int = 0
    max_retained_runs: int = 8
    terminal_retention_ms: int = 900_000
    max_run_bytes: int = 16 * 1024 * 1024
    max_total_bytes: int = 128 * 1024 * 1024
    max_events_per_run: int = 4096
    max_event_bytes: int = 8192
    max_page_events: int = 64
    max_page_bytes: int = 256 * 1024
    max_wait_ms: int = 10_000
    max_stream_clients: int = 4
    subscriber_queue_records: int = 64
    subscriber_stall_timeout_ms: int = 2000
    heartbeat_ms: int = 5000
    max_request_bytes: int = 16 * 1024


class RunLimits(StrictModel):
    deadline_ms: int = Field(default=30_000, ge=100, le=30_000)
    cleanup_grace_ms: int = Field(default=2000, ge=0, le=2000)
    journal_event_limit: int = Field(default=4096, ge=8, le=4096)
    max_event_bytes: int = Field(default=8192, ge=512, le=8192)
    producer_queue_capacity: int = Field(default=64, ge=1, le=64)
    subscriber_queue_records: int = Field(default=64, ge=1, le=64)
    subscriber_stall_timeout_ms: int = Field(default=2000, ge=50, le=2000)


class SimulatedSource(StrictModel):
    kind: Literal["simulated"] = "simulated"
    adapter: Literal["simulator"] = "simulator"
    version: Literal["1.0.0"] = "1.0.0"


RawTokenId = Annotated[int, Field(ge=0, le=1_000_000_000)]
RawInputIds = Annotated[list[RawTokenId], Field(min_length=1, max_length=16)]


class EngineSource(StrictModel):
    kind: Literal["engine"]
    engine: Literal["iq_stdio"]
    input_ids: RawInputIds | None = None
    max_new_tokens: int | None = Field(default=None, ge=1, le=8)


StartSource = Annotated[Union[SimulatedSource, EngineSource], Field(discriminator="kind")]


class EmptyRequest(StrictModel):
    pass


class RunStartRequest(StrictModel):
    request_id: RequestId
    source: StartSource
    preset: Literal["sim_two_token_v1", "raw_ids_v1"]
    limits: RunLimits = Field(default_factory=RunLimits)


class RunRef(StrictModel):
    run_id: RunId
    request_id: RequestId
    state: RunState
    body_sha256: Sha256


class RunsListRequest(StrictModel):
    source: Literal["simulated", "engine"] | None = None
    state: RunState | None = None
    cursor: NonNegIntStr = "0"
    limit: int = Field(default=20, ge=1, le=100)


class RunSummary(StrictModel):
    run_id: RunId
    request_id: RequestId
    state: RunState
    terminal: bool
    source: Literal["simulated", "engine"] = "simulated"
    preset: Literal["sim_two_token_v1", "raw_ids_v1"] = "sim_two_token_v1"
    created_at: str


class RunPage(StrictModel):
    items: list[RunSummary]
    total: int = Field(ge=0)
    next_cursor: NonNegIntStr | None = None


class RunStatusRequest(StrictModel):
    run_id: RunId


class RunCancelRequest(StrictModel):
    run_id: RunId
    request_id: RequestId


class CancelRequestBody(StrictModel):
    request_id: RequestId


class EventsReadRequest(StrictModel):
    run_id: RunId
    after: NonNegIntStr = "0"
    limit: int = Field(default=64, ge=1, le=64)
    wait_ms: int = Field(default=0, ge=0, le=10_000)
    phase: EventPhase | None = None
    position: int | None = Field(default=None, ge=0, le=1_000_000)
    layer: int | None = Field(default=None, ge=0, le=1024)
    rank: int | None = Field(default=None, ge=0, le=1024)
    kind: EventKind | None = None


class ResultReadRequest(StrictModel):
    run_id: RunId


class StreamQuery(StrictModel):
    run_id: RunId
    after: NonNegIntStr = "0"
    phase: EventPhase | None = None
    position: int | None = Field(default=None, ge=0, le=1_000_000)
    layer: int | None = Field(default=None, ge=0, le=1024)
    rank: int | None = Field(default=None, ge=0, le=1024)
    kind: EventKind | None = None


# ---------------------------------------------------------------------------
# Events and payloads
# ---------------------------------------------------------------------------


class StatePayload(StrictModel):
    state: RunState
    previous_state: RunState | None = None
    reason: str | None = Field(default=None, max_length=256)
    terminal: bool = False


class TokenPayload(StrictModel):
    token_id: int = Field(ge=0, le=1_000_000_000)
    output_index: int = Field(ge=0, le=1_000_000)
    position: int = Field(ge=0, le=1_000_000)


class LayerBeginPayload(StrictModel):
    semantic_operation: str = Field(min_length=1, max_length=64)
    occurrence: int = Field(ge=0, le=1024)
    layer: int = Field(ge=0, le=1024)
    rank: int = Field(ge=0, le=1024)
    position_start: int = Field(ge=0, le=1_000_000)
    position_end: int = Field(ge=0, le=1_000_000)
    started_at_ns: NonNegIntStr


class LayerEndPayload(StrictModel):
    semantic_operation: str = Field(min_length=1, max_length=64)
    occurrence: int = Field(ge=0, le=1024)
    layer: int = Field(ge=0, le=1024)
    rank: int = Field(ge=0, le=1024)
    position_start: int = Field(ge=0, le=1_000_000)
    position_end: int = Field(ge=0, le=1_000_000)
    timing: Timing


class CpuPayload(StrictModel):
    semantic_operation: Literal["prefill_cpu"] = "prefill_cpu"
    position_start: int = Field(default=0, ge=0, le=1_000_000)
    position_end: int = Field(default=1, ge=0, le=1_000_000)
    timing: Timing


class CopyPayload(StrictModel):
    semantic_operation: str = Field(default="decode_input_copy", min_length=1, max_length=64)
    direction: Literal["H2D", "D2H", "D2D", "H2H"]
    bytes: int = Field(ge=0, le=1_000_000_000)
    source: str = Field(min_length=1, max_length=128)
    destination: str = Field(min_length=1, max_length=128)
    timing: Timing


class KernelPayload(StrictModel):
    semantic_operation: str = Field(min_length=1, max_length=64)
    timing: Timing | None = None


class WaitPayload(StrictModel):
    primitive: str = Field(min_length=1, max_length=64)
    target: str = Field(min_length=1, max_length=128)
    duration_ns: NonNegIntStr
    method: Literal["simulated", "measured", "derived", "estimated"] = "simulated"


class CounterPayload(StrictModel):
    name: str = Field(min_length=1, max_length=128)
    value: NonNegIntStr


class TensorPayload(StrictModel):
    semantic_name: str = Field(min_length=1, max_length=128)
    shape: list[int]
    axes: list[str]
    strides: list[int]
    dtype: str = Field(min_length=1, max_length=32)
    endian: Literal["little", "big"]
    stored_bytes: int = Field(ge=0, le=1_000_000_000)
    sha256: Sha256 | None = None
    reference_id: str | None = Field(default=None, max_length=128)


class ErrorPayload(StrictModel):
    code: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=512)
    scope: str = Field(min_length=1, max_length=128)


class GapPayload(StrictModel):
    scope: str = Field(min_length=1, max_length=128)
    reason: Literal[
        "producer_queue_overflow",
        "subscriber_slow",
        "journal_retention",
        "optional_detail_dropped",
    ]
    dropped_count: int = Field(ge=1, le=1_000_000)
    dropped_kinds: list[EventKind] = Field(default_factory=list)
    from_seq: NonNegIntStr | None = None
    to_seq: NonNegIntStr | None = None
    recovery_cursor: NonNegIntStr | None = None


class ResultPayload(StrictModel):
    state: TerminalState
    output_ids: list[int]


class EventBase(StrictModel):
    run_id: RunId
    request_id: RequestId
    seq: PosIntStr
    producer: str = Field(default="simulator", min_length=1, max_length=64)
    producer_seq: NonNegIntStr | None = None
    step: int = Field(ge=0, le=1_000_000)
    position: int | None = Field(default=None, ge=0, le=1_000_000)
    position_count: int | None = Field(default=None, ge=0, le=1_000_000)
    token_id: int | None = Field(default=None, ge=0, le=1_000_000_000)
    phase: EventPhase
    layer: int | None = Field(default=None, ge=0, le=1024)
    rank: int | None = Field(default=None, ge=0, le=1024)
    device_ref: str | None = Field(default=None, max_length=128)
    stream: str | None = Field(default=None, max_length=64)
    thread: str | None = Field(default=None, max_length=64)
    span_id: str | None = Field(default=None, max_length=128)
    parent_id: str | None = Field(default=None, max_length=128)
    correlation_id: str | None = Field(default=None, max_length=128)
    observed_ns: NonNegIntStr
    missing: list[MissingField] = Field(default_factory=list)


class StateEvent(EventBase):
    kind: Literal["state"]
    payload: StatePayload


class TokenEvent(EventBase):
    kind: Literal["token"]
    payload: TokenPayload


class LayerBeginEvent(EventBase):
    kind: Literal["layer_begin"]
    payload: LayerBeginPayload


class LayerEndEvent(EventBase):
    kind: Literal["layer_end"]
    payload: LayerEndPayload


class CpuEvent(EventBase):
    kind: Literal["cpu"]
    payload: CpuPayload


class KernelEvent(EventBase):
    kind: Literal["kernel"]
    payload: KernelPayload


class CopyEvent(EventBase):
    kind: Literal["copy"]
    payload: CopyPayload


class WaitEvent(EventBase):
    kind: Literal["wait"]
    payload: WaitPayload


class CounterEvent(EventBase):
    kind: Literal["counter"]
    payload: CounterPayload


class TensorEvent(EventBase):
    kind: Literal["tensor"]
    payload: TensorPayload


class ErrorEvent(EventBase):
    kind: Literal["error"]
    payload: ErrorPayload


class GapEvent(EventBase):
    kind: Literal["gap"]
    payload: GapPayload


class ResultEvent(EventBase):
    kind: Literal["result"]
    payload: ResultPayload


AnyEvent = Annotated[
    Union[
        StateEvent,
        TokenEvent,
        LayerBeginEvent,
        LayerEndEvent,
        CpuEvent,
        KernelEvent,
        CopyEvent,
        WaitEvent,
        CounterEvent,
        TensorEvent,
        ErrorEvent,
        GapEvent,
        ResultEvent,
    ],
    Field(discriminator="kind"),
]

# ---------------------------------------------------------------------------
# Snapshots, loss, results, capabilities
# ---------------------------------------------------------------------------


class GapInfo(StrictModel):
    scope: str
    reason: Literal[
        "producer_queue_overflow",
        "subscriber_slow",
        "journal_retention",
        "optional_detail_dropped",
    ]
    dropped_count: int = Field(ge=1, le=1_000_000)
    from_seq: NonNegIntStr | None = None
    to_seq: NonNegIntStr | None = None
    recovery_cursor: NonNegIntStr | None = None


class LossSummary(StrictModel):
    producer_queue_dropped: int = 0
    optional_detail_dropped: int = 0
    control_dropped: int = 0
    journal_retention_dropped: int = 0
    subscriber_overflow_disconnects: int = 0
    subscriber_stall_disconnects: int = 0
    subscriber_records_dropped: int = 0
    gaps: list[GapInfo] = Field(default_factory=list)


class EventPage(StrictModel):
    run_id: RunId
    items: list[AnyEvent]
    scanned_through: NonNegIntStr
    low_seq: NonNegIntStr
    high_seq: NonNegIntStr
    dropped: LossSummary
    complete: bool
    next_cursor: NonNegIntStr


class CursorState(StrictModel):
    low_seq: NonNegIntStr
    high_seq: NonNegIntStr
    next_after: NonNegIntStr
    terminal_seq: PosIntStr | None = None


class RunStats(StrictModel):
    event_count: int = Field(ge=0)
    total_events_committed: int = Field(ge=0)
    journal_bytes: int = Field(ge=0)
    producer_queue_capacity: int = Field(ge=1)
    peak_producer_queue_depth: int = Field(ge=0)
    producer_queue_dropped: int = Field(ge=0)
    optional_detail_dropped: int = Field(ge=0)
    control_dropped: int = Field(ge=0)
    journal_retention_dropped: int = Field(ge=0)
    subscriber_queue_records: int = Field(ge=1)
    peak_subscriber_queue_depth: int = Field(ge=0)
    subscriber_overflow_disconnects: int = Field(ge=0)
    subscriber_stall_disconnects: int = Field(ge=0)
    subscriber_records_dropped: int = Field(ge=0)
    memory_high_water_bytes: int = Field(ge=0)


class RunDescriptor(StrictModel):
    schema_version: Literal["diag.v1"] = "diag.v1"
    run_id: RunId
    start_request_id: RequestId
    adapter: Literal["simulator", "iq_stdio"] = "simulator"
    adapter_version: Literal["1.0.0"] = "1.0.0"
    fixture_id: Literal["sim_two_token_v1", "raw_ids_v1"] = "sim_two_token_v1"
    fixture_sha256: Sha256
    evidence_source: Literal["simulated"] = "simulated"
    capture_class: Literal["plain"] = "plain"
    model_id: str | None = None
    model_revision: str | None = None
    weights_sha256: Sha256 | None = None
    source_commit: str | None = None
    source_patch_sha256: Sha256 | None = None
    binary_sha256: Sha256 | None = None
    quant: str | None = None
    mode: Literal["simulated", "fake_cpu"] = "simulated"
    template_sha256: Sha256 | None = None
    tokenizer_sha256: Sha256 | None = None
    input_ids: list[int]
    input_digest_sha256: Sha256
    sampling_seed: int = 0
    device_map: list[DeviceDescriptor]
    clocks: list[ClockDescriptor]
    limits: RunLimits
    coverage: Coverage
    missing: list[MissingField]


class RunSnapshot(StrictModel):
    run_id: RunId
    request_id: RequestId
    state: RunState
    terminal: bool
    descriptor: RunDescriptor
    coverage: Coverage
    cursors: CursorState
    stats: RunStats
    loss: LossSummary
    result_ready: bool
    terminal_event_seq: PosIntStr | None = None
    terminal_reason: str | None = None
    created_at: str


class TokenResult(StrictModel):
    position: int = Field(ge=0, le=1_000_000)
    token_id: int = Field(ge=0, le=1_000_000_000)
    output_index: int = Field(ge=0, le=1_000_000)
    event_seq: PosIntStr


class RunResult(StrictModel):
    run_id: RunId
    request_id: RequestId
    state: TerminalState
    synthetic: Literal[True] = True
    evidence_source: Literal["simulated"] = "simulated"
    input_ids: list[int]
    output_ids: list[int]
    tokens: list[TokenResult]
    terminal_event_seq: PosIntStr
    event_count: int = Field(ge=1)
    final_cursor: NonNegIntStr
    coverage: Coverage
    loss: LossSummary


class ReadyResult(StrictModel):
    status: Literal["ready"] = "ready"
    result: RunResult


class NotReadyResult(StrictModel):
    status: Literal["not_ready"] = "not_ready"
    run_id: RunId
    state: RunState


ResultResponse = Annotated[Union[ReadyResult, NotReadyResult], Field(discriminator="status")]


class BuildInfo(StrictModel):
    service: str = "qwen4-diagnostics"
    service_version: str = SERVICE_VERSION
    slice_id: str = SLICE_ID
    base_commit: str = BASE_COMMIT
    schema_version: Literal["diag.v1"] = "diag.v1"
    runtime: str = "Python 3.13 + Pydantic 2 + Starlette/Uvicorn + MCP SDK 1.30"


class AdapterInfo(StrictModel):
    adapter: str
    version: str
    available: bool
    reason: str | None = None
    presets: list[str] = Field(default_factory=list)


class OperationInfo(StrictModel):
    name: str
    mcp_name: str
    http_method: Literal["GET", "POST"]
    http_path: str
    role: Literal["operator"] = "operator"
    stream: bool = False
    available: bool = True
    unavailable_reason: str | None = None


class UnavailableFeature(StrictModel):
    feature: str
    reason: str


class Capabilities(StrictModel):
    schema_version: Literal["diag.v1"] = SCHEMA_VERSION
    schema_digest: Sha256
    build: BuildInfo
    limits: ServiceLimits
    adapters: list[AdapterInfo]
    operations: list[OperationInfo]
    unavailable_features: list[UnavailableFeature]
    fixture: FixtureDescriptor
    clocks: list[ClockDescriptor]


class ErrorDetail(StrictModel):
    code: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=1024)
    request_id: RequestId | None = None
    details: dict[str, str | int | bool | None] = Field(default_factory=dict)


class ErrorResponse(StrictModel):
    error: ErrorDetail


# ---------------------------------------------------------------------------
# Q4SM-166 bound fixture chat invocation
# ---------------------------------------------------------------------------

CHAT_PROFILE_ID = "offline_fake_chat_cpu_v1"
CHAT_PROFILE_GENERATION = "chat-fixture-gen-1"
CHAT_CAPTURE_PRESET = "chat_two_token_v1"
CHAT_MODEL_ID = "qwen4-35b-a3b"
CHAT_INPUT_IDS = [101, 102, 103]
CHAT_OUTPUT_IDS = [201, 202]
CHAT_MAX_INPUT_IDS = 16
CHAT_MAX_OUTPUT_IDS = 8
CHAT_MAX_TEXT_CHARS = 4096
CHAT_DEADLINE_MS = 30_000
CHAT_ARM_TTL_MS = 30_000
CHAT_QUEUE_CAPACITY = 64

ArmHandle = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{24,128}$")]
ChatCompletionId = Annotated[str, StringConstraints(pattern=r"^chatcmpl-[A-Za-z0-9._-]{1,80}$")]
ChatDeliveryStatus = Literal["pending", "streaming", "complete", "incomplete", "cancelled", "failed"]


class ChatMessage(StrictModel):
    role: Literal["user"] = "user"
    content: str = Field(min_length=1, max_length=CHAT_MAX_TEXT_CHARS)


class ChatStreamOptions(StrictModel):
    include_usage: bool = False


class ChatPayload(StrictModel):
    model: str = Field(min_length=1, max_length=128)
    messages: list[ChatMessage] = Field(min_length=1, max_length=1)
    max_tokens: int | None = Field(default=None, ge=1, le=CHAT_MAX_OUTPUT_IDS)
    stream: bool = True
    stream_options: ChatStreamOptions | None = None
    reasoning_effort: str | None = Field(default=None, max_length=32)
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = Field(default=None, ge=0, le=1024)
    seed: int | None = None
    mode: str | None = Field(default=None, max_length=32)


class ChatCaptureLimits(StrictModel):
    max_input_ids: int = CHAT_MAX_INPUT_IDS
    max_output_ids: int = CHAT_MAX_OUTPUT_IDS
    max_text_turns: Literal[1] = 1
    deadline_ms: int = CHAT_DEADLINE_MS
    arm_ttl_ms: int = CHAT_ARM_TTL_MS


class ChatArmRequest(StrictModel):
    request_id: RequestId
    profile_id: str = Field(min_length=1, max_length=128)
    profile_generation: str = Field(min_length=1, max_length=128)
    capture_preset: str = Field(min_length=1, max_length=128)
    payload_sha256: Sha256


class ChatArmResponse(StrictModel):
    request_id: RequestId
    arm_handle: ArmHandle
    profile_id: str
    profile_generation: str
    profile_sha256: Sha256
    capture_preset: str
    payload_sha256: Sha256
    model_id: str
    limits: ChatCaptureLimits
    expires_in_ms: int = Field(ge=1, le=CHAT_ARM_TTL_MS)


class ChatEffectiveOptions(StrictModel):
    max_tokens: int = Field(ge=1, le=CHAT_MAX_OUTPUT_IDS)
    max_output_ids: int = CHAT_MAX_OUTPUT_IDS
    max_input_ids: int = CHAT_MAX_INPUT_IDS
    deadline_ms: int = CHAT_DEADLINE_MS
    decode_mode: Literal["nospec"] = "nospec"
    reasoning_effort: str | None = None
    greedy: Literal[True] = True


class ChatStartRequest(ChatPayload):
    request_id: RequestId
    arm_handle: ArmHandle


class ChatBinding(StrictModel):
    schema_version: Literal["diag.v1"] = SCHEMA_VERSION
    run_id: RunId
    request_id: RequestId
    chat_completion_id: ChatCompletionId
    profile_id: str
    profile_generation: str
    profile_sha256: Sha256
    capture_preset: str
    model_id: str
    payload_sha256: Sha256
    history_digest_sha256: Sha256
    worker_generation: int = Field(ge=1)
    invocation_ordinal: int = Field(ge=1)
    worker_incarnation: str = Field(min_length=1, max_length=128)
    effective_options: ChatEffectiveOptions
    binding_adapter: Literal["http_chat", "typed_start"]
    created_at: str


class ChatStartResponse(StrictModel):
    binding: ChatBinding
    run: RunRef


class ChatReplyDelta(StrictModel):
    seq: PosIntStr
    channel: Literal["content", "reasoning"] = "content"
    text: str = Field(min_length=1, max_length=CHAT_MAX_TEXT_CHARS)
    token_ids: list[int] = Field(default_factory=list, max_length=CHAT_MAX_OUTPUT_IDS)
    observed_ns: NonNegIntStr | None = None
    burst_index: int | None = Field(default=None, ge=0)


class ChatRunReadRequest(StrictModel):
    run_id: RunId
    after: NonNegIntStr = "0"
    limit: int = Field(default=64, ge=1, le=64)


class ChatRunReadResponse(StrictModel):
    schema_version: Literal["diag.v1"] = SCHEMA_VERSION
    run_id: RunId
    binding: ChatBinding
    state: RunState
    terminal: bool
    result_ready: bool
    generation_terminal: bool
    generation_state: TerminalState | None = None
    delivery_status: ChatDeliveryStatus
    delivery_complete: bool
    delivery_reason: str | None = None
    finish_reason: str | None = None
    reply_started: bool
    reply_finished: bool
    deltas: list[ChatReplyDelta] = Field(default_factory=list)
    next_cursor: NonNegIntStr
    complete: bool
