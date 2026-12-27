"""Q4SM-166 offline fixture chat invocation binding.

One explicit arm authorizes one attempt/payload/profile generation.  The same
admission path reserves the diagnostic run and binding before any HTTP success
or worker spawn, starts exactly one owned fixed CPU fake IQ child, and keeps the
chat streaming adapter and diagnostic journal on the actual pipe output.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from . import models as m
from .adapters.iq_stdio.events import build_iq_descriptor
from .adapters.iq_stdio.profile import IqStdioProfile
from .adapters.iq_stdio.worker import IqStdioWorker
from .errors import ServiceError
from .jsonutil import canonical_json_bytes, canonical_json_dumps

CHAT_DEFAULT_OUTPUT_IDS = 2
CHAT_DELIVERY_TERMINAL = frozenset({"complete", "incomplete", "cancelled", "failed"})
CHAT_FORBIDDEN_FIELDS = (
    "thinking_budget",
    "thinking_token_budget",
    "reasoning_budget_tokens",
    "chat_template_kwargs",
    "thinking",
    "reasoning",
    "tools",
)
CHAT_ALLOWED_EFFORTS = frozenset({"off", "low", "high", "xhigh", "none", "minimal", "medium"})


class ChatSeamError(Exception):
    """Error returned by the injected chat binding seam before HTTP 200/SSE/GEN."""

    def __init__(self, status: int, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.status = int(status)
        self.code = code
        self.message = message
        self.details = details or {}


@dataclass(frozen=True)
class ChatProfile:
    profile_id: str
    generation: str
    capture_preset: str
    profile_sha256: str
    model_id: str
    input_ids: tuple[int, ...]
    max_input_ids: int
    max_output_ids: int
    deadline_ms: int
    arm_ttl_ms: int
    queue_capacity: int
    iq_profile: IqStdioProfile


def _profile_digest(
    *,
    profile_id: str,
    generation: str,
    capture_preset: str,
    model_id: str,
    input_ids: list[int],
    max_input_ids: int,
    max_output_ids: int,
    deadline_ms: int,
    iq_profile: IqStdioProfile,
) -> str:
    descriptor = {
        "profile_id": profile_id,
        "profile_generation": generation,
        "capture_preset": capture_preset,
        "model_id": model_id,
        "fixed_input_ids": list(input_ids),
        "max_input_ids": max_input_ids,
        "max_output_ids": max_output_ids,
        "max_text_turns": 1,
        "deadline_ms": deadline_ms,
        "adapter": "iq_stdio",
        "mode": "fake_cpu",
        "protocol_source": iq_profile.protocol_source,
        "worker_sha256": iq_profile.fixed_worker_sha256,
        "worker_argv": list(iq_profile.fixed_argv),
        "worker_module": iq_profile.fixed_module,
        "worker_mode": iq_profile.test_mode,
        "synthetic": True,
    }
    return hashlib.sha256(canonical_json_bytes(descriptor)).hexdigest()


def make_chat_profile(
    iq_profile: IqStdioProfile,
    *,
    generation: str = m.CHAT_PROFILE_GENERATION,
    arm_ttl_ms: int = m.CHAT_ARM_TTL_MS,
    deadline_ms: int = m.CHAT_DEADLINE_MS,
    queue_capacity: int = m.CHAT_QUEUE_CAPACITY,
) -> ChatProfile:
    arm_ttl_ms = max(1, min(int(arm_ttl_ms), m.CHAT_ARM_TTL_MS))
    deadline_ms = max(100, min(int(deadline_ms), m.CHAT_DEADLINE_MS))
    queue_capacity = max(1, min(int(queue_capacity), 512))
    profile_id = m.CHAT_PROFILE_ID
    capture_preset = m.CHAT_CAPTURE_PRESET
    model_id = m.CHAT_MODEL_ID
    input_ids = list(m.CHAT_INPUT_IDS)
    digest = _profile_digest(
        profile_id=profile_id,
        generation=generation,
        capture_preset=capture_preset,
        model_id=model_id,
        input_ids=input_ids,
        max_input_ids=m.CHAT_MAX_INPUT_IDS,
        max_output_ids=m.CHAT_MAX_OUTPUT_IDS,
        deadline_ms=deadline_ms,
        iq_profile=iq_profile,
    )
    return ChatProfile(
        profile_id=profile_id,
        generation=generation,
        capture_preset=capture_preset,
        profile_sha256=digest,
        model_id=model_id,
        input_ids=tuple(input_ids),
        max_input_ids=m.CHAT_MAX_INPUT_IDS,
        max_output_ids=m.CHAT_MAX_OUTPUT_IDS,
        deadline_ms=deadline_ms,
        arm_ttl_ms=arm_ttl_ms,
        queue_capacity=queue_capacity,
        iq_profile=iq_profile,
    )


class FakeChatTokenizer:
    """Deterministic fixture tokenizer: one text turn -> [101,102,103]."""

    special = {
        "<|endoftext|>": 154810,
        "<|im_end|>": 154811,
        "<think>": 601,
        "</think>": 602,
        "<tool_call>": 501,
        "</tool_call>": 502,
        "<|user|>": 154812,
        "<|observation|>": 154813,
    }
    token_text = {201: "Hello", 202: " world"}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.special.get(token, 154818)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        if not ids:
            return ""
        pieces: list[str] = []
        for token in ids:
            if token in self.token_text:
                pieces.append(self.token_text[token])
            elif skip_special_tokens and token in self.special.values():
                continue
            else:
                pieces.append(f"<{token}>")
        return "".join(pieces)

    def encode_user(self, text: str, reasoning_effort: str = "low") -> list[int]:
        if not isinstance(text, str) or not text:
            raise ValueError("fixture user text must be a non-empty string")
        return list(m.CHAT_INPUT_IDS)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(m.CHAT_INPUT_IDS)

    def apply_chat_template(self, messages: list[dict[str, Any]], **kwargs: Any) -> list[int]:
        return list(m.CHAT_INPUT_IDS)


class ChatFixtureContext:
    """Offline fake ServerContext surface used only by make_handler(fake_ctx)."""

    def __init__(self, *, chat_token: str = ""):
        self.model_id = m.CHAT_MODEL_ID
        self.api_key = chat_token
        self.max_seq = 4096
        self.track = "fixture"
        self.backend_desc = "synthetic-fixture-cpu · no model"
        self.vision_enabled = False
        self.default_reasoning_effort = "high"
        self.default_max_tokens = CHAT_DEFAULT_OUTPUT_IDS
        self.default_temp = 0.0
        self.default_top_p = 1.0
        self.default_top_k = 0
        self._temp_explicit = False
        self.thinking_budget = 0
        self.thinking_answer_reserve = 0
        self.thinking_loop_guard = False
        self.thinking_loop_note = ""
        self.think_close_note_ids: list[int] = []
        self.think_loop_note_ids: list[int] = []
        self.tokenizer = FakeChatTokenizer()
        self.worker = type(
            "FakeWorkerState",
            (),
            {"default_mode": "nospec", "sampling_enabled": False},
        )()
        self.id_im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.id_eos = self.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        self.id_think_start = self.tokenizer.convert_tokens_to_ids("<think>")
        self.id_think_end = self.tokenizer.convert_tokens_to_ids("</think>")
        self.id_tc_start = self.tokenizer.convert_tokens_to_ids("<tool_call>")
        self.id_tc_end = self.tokenizer.convert_tokens_to_ids("</tool_call>")
        self.stop_ids = sorted({self.id_im_end, self.id_eos})
        self._lock = threading.Lock()
        self.start_time = time.monotonic()
        self.requests_total = 0
        self.active_requests = 0
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_finish_reason = ""

    def begin_request(self) -> None:
        with self._lock:
            self.requests_total += 1
            self.active_requests += 1

    def end_request(self, prompt_tokens: int = 0, stats: dict[str, Any] | None = None, finish_reason: str = "") -> None:
        with self._lock:
            self.active_requests = max(0, self.active_requests - 1)
            self.last_prompt_tokens = int(prompt_tokens)
            if stats is not None:
                self.last_completion_tokens = int(stats.get("completion_tokens", 0))
            if finish_reason:
                self.last_finish_reason = finish_reason

    def get_telemetry(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": "ok",
                "service": "qwen4_fast",
                "model": self.model_id,
                "backend": self.backend_desc,
                "track": self.track,
                "max_seq": self.max_seq,
                "mode": "nospec",
                "sampling_enabled": False,
                "default_temp": 0.0,
                "default_top_p": 1.0,
                "default_top_k": 0,
                "default_reasoning_effort": self.default_reasoning_effort,
                "pid": 0,
                "uptime_sec": round(time.monotonic() - self.start_time, 1),
                "requests_total": self.requests_total,
                "active_requests": self.active_requests,
                "last_prompt_tokens": self.last_prompt_tokens,
                "last_completion_tokens": self.last_completion_tokens,
                "last_prefill_tps": 0.0,
                "last_decode_tps": 0.0,
                "last_avg_accept": 0.0,
                "last_finish_reason": self.last_finish_reason,
                "vram_used_mb": None,
                "vram_total_mb": None,
                "gpu_vram_used_mb": None,
                "gpu_vram_total_mb": None,
                "gpu_name": "",
                "gpu_util_pct": None,
                "gpu_temp_c": None,
                "memory_type": "",
            }

    def extract_sampling(self, body: dict[str, Any], starts_in_think: bool | None = None) -> tuple[float, float, int, int | None]:
        return 0.0, 1.0, 0, None

    def extract_sampling_penalties(self, body: dict[str, Any]) -> tuple[float, float, float, float]:
        return 0.0, 0.0, 1.0, 0.0

    def extract_thinking_budget(self, body: dict[str, Any], starts_in_think: bool) -> None:
        return None

    def extract_mode(self, body: dict[str, Any]) -> str | None:
        return None

    def encode_chat(self, messages: list[dict[str, Any]], tools: Any, body: dict[str, Any]) -> tuple[list[int], bool]:
        if tools:
            raise ValueError("fixture chat does not support tools")
        if not isinstance(messages, list) or len(messages) != 1:
            raise ValueError("fixture chat accepts exactly one text turn")
        if not isinstance(messages[0], dict) or messages[0].get("role") != "user":
            raise ValueError("fixture chat accepts one user text turn")
        if not isinstance(messages[0].get("content"), str) or not messages[0]["content"]:
            raise ValueError("fixture chat requires non-empty text content")
        return list(m.CHAT_INPUT_IDS), False

    def stream_reply(self, *args: Any, **kwargs: Any) -> Iterable[tuple[str, Any]]:
        raise RuntimeError("bound chat seam is required for profiled fixture replies")


def chat_payload_dict(payload: m.ChatPayload) -> dict[str, Any]:
    return payload.model_dump(mode="json", exclude_none=True)


def chat_payload_sha256(payload: m.ChatPayload) -> str:
    return hashlib.sha256(canonical_json_bytes(chat_payload_dict(payload))).hexdigest()


def extract_payload_from_start(request: m.ChatStartRequest) -> m.ChatPayload:
    return m.ChatPayload.model_validate(request.model_dump(mode="json", exclude={"request_id", "arm_handle"}))


def reject_multigeneration_raw(body: Any) -> None:
    if not isinstance(body, dict):
        return
    for key in CHAT_FORBIDDEN_FIELDS:
        if key in body:
            raise ServiceError(
                400,
                "multigeneration_unsupported",
                f"profiled fixture rejects unsupported option: {key}",
                details={"field": key},
            )
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict) and any(k in reasoning for k in ("max_tokens", "budget_tokens")):
        raise ServiceError(
            400,
            "multigeneration_unsupported",
            "profiled fixture rejects multi-generation reasoning budgets",
            details={"field": "reasoning.max_tokens"},
        )
    ctk = body.get("chat_template_kwargs")
    if isinstance(ctk, dict) and any(k in ctk for k in ("thinking_budget", "reasoning_budget_tokens")):
        raise ServiceError(
            400,
            "multigeneration_unsupported",
            "profiled fixture rejects multi-generation thinking budgets",
            details={"field": "chat_template_kwargs.thinking_budget"},
        )
    thinking = body.get("thinking")
    if isinstance(thinking, dict) and "budget_tokens" in thinking:
        raise ServiceError(
            400,
            "multigeneration_unsupported",
            "profiled fixture rejects multi-generation thinking budgets",
            details={"field": "thinking.budget_tokens"},
        )
    body_size = body.get("stream_options")
    if body_size is not None and not isinstance(body_size, dict):
        raise ServiceError(400, "invalid_chat_request", "stream_options must be an object", details={"field": "stream_options"})


def validate_chat_payload(payload: m.ChatPayload, profile: ChatProfile) -> tuple[m.ChatEffectiveOptions, int]:
    if payload.model != profile.model_id:
        raise ServiceError(
            400,
            "model_alias_unsupported",
            f"profiled fixture requires exact configured model id {profile.model_id}",
            details={"field": "model", "expected": profile.model_id},
        )
    if not payload.stream:
        raise ServiceError(
            400,
            "stream_required",
            "profiled chat requires streaming chat completions",
            details={"field": "stream"},
        )
    if len(payload.messages) != 1 or payload.messages[0].role != "user":
        raise ServiceError(
            400,
            "invalid_chat_turn",
            "profiled fixture accepts exactly one foreground user text turn",
            details={"field": "messages"},
        )
    if payload.temperature is not None and float(payload.temperature) != 0.0:
        raise ServiceError(400, "unsupported_option", "profiled fixture is greedy-only", details={"field": "temperature"})
    if payload.top_p is not None and float(payload.top_p) != 1.0:
        raise ServiceError(400, "unsupported_option", "profiled fixture is greedy-only", details={"field": "top_p"})
    if payload.top_k is not None and int(payload.top_k) != 0:
        raise ServiceError(400, "unsupported_option", "profiled fixture is greedy-only", details={"field": "top_k"})
    if payload.seed is not None:
        raise ServiceError(400, "unsupported_option", "profiled fixture is greedy-only", details={"field": "seed"})
    if payload.mode not in (None, "", "nospec"):
        raise ServiceError(400, "unsupported_option", "profiled fixture supports nospec decode only", details={"field": "mode"})
    effort = payload.reasoning_effort
    if effort is not None and effort.strip().lower() not in CHAT_ALLOWED_EFFORTS:
        raise ServiceError(400, "unsupported_option", "unsupported reasoning effort", details={"field": "reasoning_effort"})
    max_tokens = CHAT_DEFAULT_OUTPUT_IDS if payload.max_tokens is None else int(payload.max_tokens)
    if not (1 <= max_tokens <= profile.max_output_ids):
        raise ServiceError(
            400,
            "invalid_chat_limits",
            f"max_tokens must be 1..{profile.max_output_ids}",
            details={"field": "max_tokens"},
        )
    if len(m.CHAT_INPUT_IDS) > profile.max_input_ids:
        raise ServiceError(400, "invalid_chat_limits", "fixture input mapping exceeds 16 IDs")
    options = m.ChatEffectiveOptions(
        max_tokens=max_tokens,
        max_output_ids=profile.max_output_ids,
        max_input_ids=profile.max_input_ids,
        deadline_ms=profile.deadline_ms,
        decode_mode="nospec",
        reasoning_effort=effort,
        greedy=True,
    )
    return options, max_tokens


@dataclass
class _ArmRecord:
    handle: str
    principal: str
    request_id: str
    payload_sha256: str
    profile: ChatProfile
    expires_at: float


@dataclass
class _ConsumedArm:
    principal: str
    request_id: str
    payload_sha256: str
    run_id: str
    chat_completion_id: str
    profile_generation: str
    profile_sha256: str
    capture_preset: str
    consumed_at: float


class ChatStreamBuffer:
    """Bounded nonblocking token-burst buffer for one HTTP chat adapter."""

    def __init__(self, capacity: int):
        self.capacity = max(1, int(capacity))
        self._cond = threading.Condition()
        self._items: deque[list[int]] = deque()
        self.overflow = False
        self.closed = False
        self.finished = False
        self.success = False
        self.failure: str | None = None
        self.stats: dict[str, Any] | None = None
        self.terminal_state: str | None = None

    def offer(self, ids: list[int]) -> bool:
        with self._cond:
            if self.closed or self.finished:
                return False
            if len(self._items) >= self.capacity:
                self.overflow = True
                self.closed = True
                self.finished = True
                self.failure = "queue_overflow"
                self._cond.notify_all()
                return False
            self._items.append(list(ids))
            self._cond.notify_all()
            return True

    def finish(
        self,
        *,
        success: bool,
        stats: dict[str, Any] | None = None,
        failure: str | None = None,
        terminal_state: str | None = None,
    ) -> None:
        with self._cond:
            if self.finished and self.failure == "queue_overflow":
                return
            self.finished = True
            self.success = bool(success)
            self.stats = stats
            self.failure = failure
            self.terminal_state = terminal_state
            self._cond.notify_all()

    def abort(self, reason: str) -> None:
        with self._cond:
            self.closed = True
            self.finished = True
            self.failure = reason
            self._cond.notify_all()

    def next_event(self, timeout: float = 0.02) -> tuple[str, Any]:
        with self._cond:
            if not self._items and not self.finished and not self.overflow:
                self._cond.wait(timeout=max(0.001, timeout))
            if self.overflow:
                return "failed", "queue_overflow"
            if self._items:
                return "tokens", self._items.popleft()
            if self.finished:
                if self.success:
                    return "done", self.stats or {}
                return "failed", self.failure or self.terminal_state or "worker_failed"
            return "empty", None


class ChatWorkerObserver:
    def __init__(self, service: "ChatBindingService", binding: m.ChatBinding, buffer: ChatStreamBuffer | None, tokenizer: FakeChatTokenizer):
        self.service = service
        self.binding = binding
        self.buffer = buffer
        self.tokenizer = tokenizer

    def on_tokens(self, ids: list[int], observed_ns: int, burst_index: int) -> None:
        try:
            text = self.tokenizer.decode(list(ids), skip_special_tokens=False)
            if text:
                self.service.record_chat_delta(
                    self.binding,
                    text,
                    list(ids),
                    observed_ns=str(observed_ns),
                    burst_index=burst_index,
                )
        except Exception:
            pass
        if self.buffer is not None:
            self.buffer.offer(list(ids))


class ChatWorkerHandle:
    """Cancellable ownership registered at reservation; lazily dispatches one child."""

    def __init__(
        self,
        service: "ChatBindingService",
        binding: m.ChatBinding,
        buffer: ChatStreamBuffer | None,
        *,
        adapter: str,
        max_tokens: int,
        created_monotonic: float,
        deadline_monotonic: float,
    ):
        self.service = service
        self.binding = binding
        self.buffer = buffer
        self.adapter = adapter
        self.max_tokens = max_tokens
        self.created_monotonic = created_monotonic
        self.deadline_monotonic = deadline_monotonic
        self.gate_lock = threading.RLock()
        self.worker: IqStdioWorker | None = None
        self.thread: threading.Thread | None = None
        self._started = False
        self._supervisor: threading.Thread | None = None
        self._cancel_requested = False
        self._unstarted_finalized = False
        self._unstarted_state: str | None = None
        self._unstarted_reason: str | None = None

    @property
    def has_worker(self) -> bool:
        return self.worker is not None

    @property
    def unstarted_state(self) -> str | None:
        return self._unstarted_state

    @property
    def unstarted_reason(self) -> str | None:
        return self._unstarted_reason

    def _finalize_unstarted(self, state: str, reason: str) -> None:
        if self._unstarted_finalized:
            return
        self._unstarted_finalized = True
        self._unstarted_state = state
        self._unstarted_reason = reason
        try:
            snap = self.service.store.get_snapshot(self.binding.run_id)
            if not snap.terminal and state in ("cancelled", "timed_out"):
                self.service.store.finalize_unstarted_chat_run(
                    self.binding.run_id,
                    state=state,
                    reason=reason,
                )
        except Exception:
            pass
        self.service.finalize_unstarted(
            self.binding,
            self.buffer,
            state,
            reason,
            self.adapter,
            self.max_tokens,
        )

    def start(self) -> bool:
        with self.gate_lock:
            if self._started:
                return self.worker is not None
            if self._unstarted_finalized:
                return False
            if self._cancel_requested:
                self._finalize_unstarted("cancelled", "cancelled_before_dispatch")
                return False
            now = time.monotonic()
            if now >= self.deadline_monotonic:
                self._finalize_unstarted("timed_out", "deadline_exceeded")
                return False
            try:
                snap = self.service.store.get_snapshot(self.binding.run_id)
            except Exception:
                self._finalize_unstarted("failed", "snapshot_failed")
                return False
            if snap.terminal:
                state = snap.state if snap.state in ("cancelled", "timed_out", "failed", "interrupted", "succeeded") else "failed"
                self._finalize_unstarted(state, snap.terminal_reason or snap.state)
                return False
            if snap.state in ("cancelling", "cancelled"):
                self._finalize_unstarted("cancelled", snap.terminal_reason or "cancel_requested")
                return False
            self._started = True
            limits = snap.descriptor.limits
            observer = ChatWorkerObserver(self.service, self.binding, self.buffer, self.service.tokenizer)
            worker = IqStdioWorker(
                self.service.store,
                self.binding.run_id,
                self.binding.request_id,
                limits,
                input_ids=list(m.CHAT_INPUT_IDS),
                max_new_tokens=self.max_tokens,
                profile=self.service.iq_profile,
                stop_event=self.service.manager.stop_event,
                created_monotonic=self.created_monotonic,
                deadline_monotonic=self.deadline_monotonic,
                gate_lock=self.gate_lock,
                observer=observer,
            )
            self.worker = worker
            worker.start()
            self.thread = threading.Thread(
                target=self._supervise,
                name=f"chat-supervisor-{self.binding.run_id}",
                daemon=True,
            )
            self._supervisor = self.thread
            self.thread.start()
            return True

    def request_cancel(self) -> None:
        with self.gate_lock:
            self._cancel_requested = True
            if self.worker is not None:
                self.worker.request_cancel()
            elif not self._started and not self._unstarted_finalized:
                self._finalize_unstarted("cancelled", "cancel_requested")

    def cancel_unstarted(self, reason: str) -> None:
        with self.gate_lock:
            if self.worker is not None:
                self.worker.request_cancel()
                return
            if not self._unstarted_finalized:
                self._finalize_unstarted("cancelled", reason or "cancelled_before_dispatch")

    def join(self, timeout: float | None = None) -> None:
        if self._supervisor is not None:
            self._supervisor.join(timeout=timeout)

    def _supervise(self) -> None:
        assert self.worker is not None
        self.worker.join()
        self.service.finalize_worker(self.binding, self.worker, self.buffer, self.adapter, self.max_tokens)


class ChatLease:
    """Request-scoped HTTP chat adapter around the owned fixture worker."""

    def __init__(self, service: "ChatBindingService", admission: "ChatAdmission", buffer: ChatStreamBuffer):
        self.service = service
        self.binding = admission.binding
        self.admission = admission
        self.buffer = buffer
        self.worker_handle: ChatWorkerHandle | None = admission.worker_handle
        self.aborted = False
        self.failure_reason: str | None = None
        self._started = False
        self.delivered_events = 0
        self._stalled_once = False

    @property
    def response_headers(self) -> list[tuple[str, str]]:
        return [
            ("X-Q4SM-Run-Id", self.binding.run_id),
            ("X-Q4SM-Chat-Id", self.binding.chat_completion_id),
        ]

    def ensure_worker(self) -> bool:
        if self.aborted:
            return False
        if self._started:
            return self.worker_handle is not None and self.worker_handle.has_worker
        if self.worker_handle is None:
            self.aborted = True
            self.failure_reason = "worker_ownership_missing"
            self.buffer.abort(self.failure_reason)
            return False
        launched = self.worker_handle.start()
        if not launched:
            self.aborted = True
            self.failure_reason = self.worker_handle.unstarted_reason or "dispatch_rejected"
            self.buffer.abort(self.failure_reason)
            return False
        self._started = True
        return True

    def on_headers_sent(self, client_alive: bool) -> None:
        if not client_alive:
            self.abort("client_disconnected_before_stream", cancel_if_active=True)

    def on_peer_closed(self) -> None:
        self.abort("client_disconnected", cancel_if_active=True)

    def on_transport_failure(self, reason: str) -> None:
        self.abort(reason, cancel_if_active=True)

    def on_stream_failure(self, reason: str) -> None:
        self.abort(reason, cancel_if_active=True)

    def mark_streaming(self) -> None:
        if not self.aborted:
            self.service.mark_chat_streaming(self.binding.run_id)

    def on_sent_delta(self) -> None:
        self.delivered_events += 1
        self.service.mark_chat_streaming(self.binding.run_id)

    def delivery_complete(self, finish_reason: str) -> None:
        if self.aborted:
            return
        self.service.complete_http_delivery(self.binding, finish_reason)

    def abort(self, reason: str, *, cancel_if_active: bool) -> None:
        if self.aborted:
            return
        self.aborted = True
        self.failure_reason = reason
        self.buffer.abort(reason)
        handle = self.worker_handle
        if handle is not None and not handle.has_worker:
            if cancel_if_active:
                handle.cancel_unstarted(reason)
            else:
                self.service.fail_http_delivery(
                    self.binding,
                    reason,
                    cancel_if_active=False,
                    worker_started=False,
                )
            return
        self.service.fail_http_delivery(
            self.binding,
            reason,
            cancel_if_active=cancel_if_active,
            worker_started=bool(handle is not None and handle.has_worker),
        )

    def stream_reply(self, peer_closed: Callable[[], bool] | None = None) -> Iterable[tuple[str, Any]]:
        if self.aborted:
            return
        if peer_closed is not None and peer_closed():
            self.abort("client_disconnected", cancel_if_active=True)
            return
        if not self.ensure_worker():
            return
        if not self._stalled_once and self.service.delivery_stall_ms > 0:
            self._stalled_once = True
            time.sleep(self.service.delivery_stall_ms / 1000.0)
        while True:
            if self.aborted:
                return
            if peer_closed is not None and peer_closed():
                self.abort("client_disconnected", cancel_if_active=True)
                return
            kind, payload = self.buffer.next_event(timeout=0.02)
            if kind == "empty":
                continue
            if kind == "tokens":
                yield ("tokens", payload)
                continue
            if kind == "done":
                yield ("done", payload)
                return
            reason = str(payload or "worker_failed")
            self.abort(reason, cancel_if_active=(reason != "queue_overflow"))
            return


@dataclass
class ChatAdmission:
    created: bool
    binding: m.ChatBinding
    run_ref: m.RunRef
    lease: ChatLease | None = None
    worker_handle: ChatWorkerHandle | None = None


class ChatBindingService:
    def __init__(
        self,
        store: Any,
        manager: Any,
        profile: IqStdioProfile,
        *,
        auth: Any | None = None,
        generation: str = m.CHAT_PROFILE_GENERATION,
        arm_ttl_ms: int = m.CHAT_ARM_TTL_MS,
        deadline_ms: int = m.CHAT_DEADLINE_MS,
        queue_capacity: int = m.CHAT_QUEUE_CAPACITY,
        clock: Callable[[], float] | None = None,
        worker_ledger_path: Path | None = None,
        delivery_stall_ms: int = 0,
        test_sink_fail_after: int | None = None,
    ):
        self.store = store
        self.manager = manager
        self.auth = auth
        self.iq_profile = profile
        self.tokenizer = FakeChatTokenizer()
        self.profile = make_chat_profile(
            profile,
            generation=generation,
            arm_ttl_ms=arm_ttl_ms,
            deadline_ms=deadline_ms,
            queue_capacity=queue_capacity,
        )
        self._clock = clock or time.monotonic
        self._lock = threading.RLock()
        self._arms: dict[str, _ArmRecord] = {}
        self._consumed: dict[str, _ConsumedArm] = {}
        self._attempted: dict[str, float] = {}
        self._expired: dict[str, float] = {}
        self._sink_failed: dict[str, str] = {}
        self.delivery_stall_ms = max(0, int(delivery_stall_ms))
        self._test_sink_fail_after = test_sink_fail_after
        self._delta_count = 0
        self._buffers: dict[str, ChatStreamBuffer] = {}
        self._handles: dict[str, ChatWorkerHandle] = {}
        self._ledger_lock = threading.Lock()
        self._ledger_path = Path(worker_ledger_path) if worker_ledger_path else (self.store.runtime_dir / "chat-worker-ledger.jsonl")

    # ------------------------------------------------------------------ profile/arm
    def replace_profile_generation(self, generation: str) -> ChatProfile:
        """Test-only helper: replace configured profile generation."""
        with self._lock:
            self.profile = make_chat_profile(
                self.iq_profile,
                generation=generation,
                arm_ttl_ms=self.profile.arm_ttl_ms,
                deadline_ms=self.profile.deadline_ms,
                queue_capacity=self.profile.queue_capacity,
            )
            return self.profile

    def reset_arms(self) -> None:
        with self._lock:
            self._arms.clear()
            self._consumed.clear()
            self._attempted.clear()
            self._expired.clear()

    def _prune_locked(self) -> None:
        now = self._clock()
        for handle, arm in list(self._arms.items()):
            if arm.expires_at <= now:
                self._arms.pop(handle, None)
                self._expired[handle] = now
        for handle, rec in list(self._consumed.items()):
            if now - rec.consumed_at > 600.0:
                self._consumed.pop(handle, None)
        for handle, seen_at in list(self._attempted.items()):
            if now - seen_at > 600.0:
                self._attempted.pop(handle, None)
        for handle, seen_at in list(self._expired.items()):
            if now - seen_at > 600.0:
                self._expired.pop(handle, None)

    def issue_arm(self, principal: str, request: m.ChatArmRequest) -> m.ChatArmResponse:
        with self._lock:
            self._prune_locked()
            profile = self.profile
            if request.profile_id != profile.profile_id:
                raise ServiceError(
                    409,
                    "profile_mismatch",
                    "requested profile does not match configured fixture profile",
                    request_id=request.request_id,
                    details={"field": "profile_id"},
                )
            if request.profile_generation != profile.generation:
                raise ServiceError(
                    409,
                    "profile_generation_mismatch",
                    "requested profile generation is stale or not configured",
                    request_id=request.request_id,
                    details={"field": "profile_generation"},
                )
            if request.capture_preset != profile.capture_preset:
                raise ServiceError(
                    409,
                    "capture_preset_mismatch",
                    "requested capture preset is not configured",
                    request_id=request.request_id,
                    details={"field": "capture_preset"},
                )
            outstanding = [
                arm for arm in self._arms.values()
                if arm.principal == principal and arm.expires_at > self._clock()
            ]
            if outstanding:
                raise ServiceError(
                    409,
                    "arm_outstanding",
                    "one unconsumed arm is already outstanding for this principal",
                    request_id=request.request_id,
                )
            handle = secrets.token_urlsafe(32)
            while handle in self._arms or handle in self._consumed:
                handle = secrets.token_urlsafe(32)
            now = self._clock()
            record = _ArmRecord(
                handle=handle,
                principal=principal,
                request_id=request.request_id,
                payload_sha256=request.payload_sha256,
                profile=profile,
                expires_at=now + max(1, profile.arm_ttl_ms) / 1000.0,
            )
            self._arms[handle] = record
            return m.ChatArmResponse(
                request_id=request.request_id,
                arm_handle=handle,
                profile_id=profile.profile_id,
                profile_generation=profile.generation,
                profile_sha256=profile.profile_sha256,
                capture_preset=profile.capture_preset,
                payload_sha256=request.payload_sha256,
                model_id=profile.model_id,
                limits=m.ChatCaptureLimits(
                    max_input_ids=profile.max_input_ids,
                    max_output_ids=profile.max_output_ids,
                    deadline_ms=profile.deadline_ms,
                    arm_ttl_ms=profile.arm_ttl_ms,
                ),
                expires_in_ms=max(1, profile.arm_ttl_ms),
            )

    # ---------------------------------------------------------------- admission
    def resolve_chat_principal(self, headers: dict[str, str]) -> str:
        if self.auth is None:
            raise ServiceError(401, "chat_auth_required", "chat invocation credential is required")
        token = ""
        auth_header = headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
        if not token:
            token = headers.get("x-api-key", "").strip()
        principal = self.auth.resolve_chat_token(token) if token else None
        if principal is None or "chat.invoke" not in principal.scopes:
            raise ServiceError(401, "chat_auth_required", "valid independent chat invocation credential is required")
        return principal.name

    def resolve_typed_chat_principal(self, headers: dict[str, str], expected_principal: str) -> str:
        if self.auth is None:
            raise ServiceError(401, "chat_auth_required", "chat invocation credential is required")
        candidates = [
            headers.get("x-q4sm-chat-authorization"),
            headers.get("authorization"),
        ]
        values = [v.strip() for v in candidates if v is not None and v.strip()]
        if len(values) > 1 and values[0] != values[1]:
            raise ServiceError(400, "chat_auth_ambiguous", "conflicting chat invocation credentials were provided")
        if values:
            raw = values[0]
            if not raw.lower().startswith("bearer "):
                raise ServiceError(401, "chat_auth_required", "chat invocation credential must use Bearer scheme")
            token = raw[7:].strip()
        else:
            token = headers.get("x-api-key", "").strip()
            if not token:
                raise ServiceError(401, "chat_auth_required", "separate chat invocation credential is required for chat_start")
        grant = self.auth.resolve_chat_token(token) if token else None
        if grant is None or "chat.invoke" not in grant.scopes:
            raise ServiceError(401, "chat_auth_required", "valid independent chat invocation credential is required")
        if grant.name != expected_principal:
            raise ServiceError(
                403,
                "chat_principal_mismatch",
                "chat invocation credential and diagnostic credential resolve to different principals",
            )
        return grant.name

    def bind_http_chat(self, **kwargs: Any) -> ChatLease:
        """Disabled-by-default serve.py seam: persist binding before 200/SSE/GEN."""
        headers = kwargs.get("headers") or {}
        arm_handle = str(kwargs.get("arm_handle") or "")
        if headers.get("x-q4sm-chat-arm", "") != arm_handle:
            raise ServiceError(400, "chat_arm_header_invalid", "chat arm header is missing or ambiguous")
        principal = self.resolve_chat_principal(headers)
        body = kwargs.get("body")
        reject_multigeneration_raw(body)
        if kwargs.get("think_budget") is not None:
            raise ServiceError(400, "multigeneration_unsupported", "profiled fixture rejects multi-generation thinking budgets")
        if kwargs.get("tools"):
            raise ServiceError(400, "multigeneration_unsupported", "profiled fixture rejects tool calls")
        if kwargs.get("stop_strings"):
            raise ServiceError(400, "unsupported_option", "profiled fixture rejects stop strings", details={"field": "stop"})
        try:
            payload = m.ChatPayload.model_validate(body)
        except Exception as exc:
            raise ServiceError(400, "invalid_chat_request", "chat body does not match profiled fixture contract") from exc
        if list(kwargs.get("prompt_ids") or []) != list(m.CHAT_INPUT_IDS):
            raise ServiceError(400, "invalid_chat_request", "fixture text mapping did not produce [101,102,103]")
        if kwargs.get("model_name") != self.profile.model_id:
            raise ServiceError(400, "model_alias_unsupported", f"profiled fixture requires exact configured model id {self.profile.model_id}")
        if not kwargs.get("stream"):
            raise ServiceError(400, "stream_required", "profiled chat requires streaming")
        req_id = str(kwargs.get("req_id") or "")
        admission = self.reserve_chat(
            principal=principal,
            arm_handle=arm_handle,
            payload=payload,
            attempt_id=None,
            adapter="http_chat",
            chat_completion_id=req_id,
        )
        if not admission.created or admission.lease is None:
            raise ServiceError(
                409,
                "attempt_already_bound",
                "attempt id is already bound to another execution",
                request_id=admission.binding.request_id,
                details={
                    "run_id": admission.binding.run_id,
                    "chat_completion_id": admission.binding.chat_completion_id,
                },
            )
        return admission.lease

    def reserve_chat(
        self,
        *,
        principal: str,
        arm_handle: str,
        payload: m.ChatPayload,
        attempt_id: str | None,
        adapter: str,
        chat_completion_id: str | None = None,
    ) -> ChatAdmission:
        payload_dict = chat_payload_dict(payload)
        payload_sha = hashlib.sha256(canonical_json_bytes(payload_dict)).hexdigest()
        with self._lock:
            self._prune_locked()
            profile = self.profile
            if arm_handle in self._consumed:
                rec = self._consumed[arm_handle]
                if rec.principal != principal:
                    raise ServiceError(403, "arm_principal_mismatch", "arm does not belong to this principal")
                if attempt_id is not None and rec.request_id != attempt_id:
                    raise ServiceError(409, "arm_used", "one-use arm was already consumed by another attempt")
                attempt_id = rec.request_id
                if rec.payload_sha256 != payload_sha:
                    raise ServiceError(409, "payload_mismatch", "arm payload digest does not match submitted chat payload")
                if rec.profile_generation != profile.generation or rec.profile_sha256 != profile.profile_sha256:
                    raise ServiceError(409, "profile_generation_mismatch", "arm profile generation is stale")
                binding = self.store.get_chat_binding(rec.run_id, principal=principal)
                if binding.chat_completion_id != rec.chat_completion_id:
                    raise ServiceError(409, "idempotency_conflict", "attempt binding mismatch")
                if chat_completion_id is not None and chat_completion_id != binding.chat_completion_id:
                    raise ServiceError(409, "idempotency_conflict", "chat completion id already bound for this attempt")
                ref = self.store.get_run_ref(binding.run_id, principal=principal)
                return ChatAdmission(created=False, binding=binding, run_ref=ref, lease=None, worker_handle=self._handles.get(binding.run_id))
            arm = self._arms.get(arm_handle)
            if arm is None:
                if arm_handle in self._expired:
                    self._expired.pop(arm_handle, None)
                    raise ServiceError(409, "arm_expired", "arm has expired")
                if arm_handle in self._attempted:
                    raise ServiceError(409, "arm_used", "one-use arm was already attempted")
                raise ServiceError(403, "arm_invalid", "unknown or expired arm")
            if arm.expires_at <= self._clock():
                self._arms.pop(arm_handle, None)
                raise ServiceError(409, "arm_expired", "arm has expired")
            if arm.principal != principal:
                raise ServiceError(403, "arm_principal_mismatch", "arm does not belong to this principal")
            if attempt_id is not None and arm.request_id != attempt_id:
                raise ServiceError(409, "arm_attempt_mismatch", "arm is bound to a different attempt id")
            attempt_id = arm.request_id
            if arm.payload_sha256 != payload_sha:
                raise ServiceError(409, "payload_mismatch", "arm payload digest does not match submitted chat payload")
            if (arm.profile.profile_id != profile.profile_id or
                    arm.profile.generation != profile.generation or
                    arm.profile.profile_sha256 != profile.profile_sha256):
                raise ServiceError(409, "profile_generation_mismatch", "arm profile generation is stale or replaced")
            if arm.profile.capture_preset != profile.capture_preset:
                raise ServiceError(409, "capture_preset_mismatch", "arm capture preset no longer matches")
            reject_multigeneration_raw(payload_dict)
            try:
                options, max_tokens = validate_chat_payload(payload, profile)
            except ServiceError as exc:
                exc.request_id = attempt_id
                raise
            if chat_completion_id is None:
                chat_completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            try:
                m.ChatBinding.model_validate({
                    "run_id": "run_000000000000",
                    "request_id": attempt_id,
                    "chat_completion_id": chat_completion_id,
                    "profile_id": profile.profile_id,
                    "profile_generation": profile.generation,
                    "profile_sha256": profile.profile_sha256,
                    "capture_preset": profile.capture_preset,
                    "model_id": profile.model_id,
                    "payload_sha256": payload_sha,
                    "history_digest_sha256": "0" * 64,
                    "worker_generation": 1,
                    "invocation_ordinal": 1,
                    "worker_incarnation": "x",
                    "effective_options": options.model_dump(mode="json"),
                    "binding_adapter": adapter,
                    "created_at": "x",
                })
            except Exception as exc:
                raise ServiceError(400, "invalid_chat_request", "chat completion id or binding fields are invalid", request_id=attempt_id) from exc

            content = payload.messages[0].content
            text_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
            history_digest = hashlib.sha256(
                canonical_json_bytes({
                    "input_ids": list(m.CHAT_INPUT_IDS),
                    "message_count": 1,
                    "text_sha256": text_sha,
                    "effective_options": options.model_dump(mode="json"),
                })
            ).hexdigest()
            limits = m.RunLimits(
                deadline_ms=profile.deadline_ms,
                cleanup_grace_ms=2000,
                producer_queue_capacity=64,
                subscriber_queue_records=64,
                subscriber_stall_timeout_ms=2000,
            )
            run_request = m.RunStartRequest(
                request_id=attempt_id,
                source=m.EngineSource(
                    kind="engine",
                    engine="iq_stdio",
                    input_ids=list(m.CHAT_INPUT_IDS),
                    max_new_tokens=max_tokens,
                ),
                preset="raw_ids_v1",
                limits=limits,
            )
            descriptor = build_iq_descriptor("run_000000000000", run_request, self.iq_profile)
            idem_sha = hashlib.sha256(
                canonical_json_bytes({
                    "request_id": attempt_id,
                    "payload_sha256": payload_sha,
                    "profile_id": profile.profile_id,
                    "profile_generation": profile.generation,
                    "profile_sha256": profile.profile_sha256,
                    "capture_preset": profile.capture_preset,
                })
            ).hexdigest()
            self._arms.pop(arm_handle, None)
            self._attempted[arm_handle] = self._clock()
            created_monotonic = time.monotonic()
            try:
                binding, run_ref, created = self.store.create_chat_run(
                    run_request,
                    descriptor,
                    idem_sha,
                    principal=principal,
                    chat_completion_id=chat_completion_id,
                    profile_id=profile.profile_id,
                    profile_generation=profile.generation,
                    profile_sha256=profile.profile_sha256,
                    capture_preset=profile.capture_preset,
                    model_id=profile.model_id,
                    payload_sha256=payload_sha,
                    history_digest_sha256=history_digest,
                    effective_options=options.model_dump(mode="json"),
                    binding_adapter=adapter,
                )
            except ServiceError:
                raise
            if not created:
                raise ServiceError(
                    409,
                    "attempt_already_bound",
                    "attempt id is already bound to another execution",
                    request_id=attempt_id,
                    details={
                        "run_id": binding.run_id,
                        "chat_completion_id": binding.chat_completion_id,
                    },
                )
            self._consumed[arm_handle] = _ConsumedArm(
                principal=principal,
                request_id=attempt_id,
                payload_sha256=payload_sha,
                run_id=binding.run_id,
                chat_completion_id=binding.chat_completion_id,
                profile_generation=profile.generation,
                profile_sha256=profile.profile_sha256,
                capture_preset=profile.capture_preset,
                consumed_at=self._clock(),
            )
            deadline_epoch = self.store.get_deadline_epoch(binding.run_id, principal=principal)
            deadline_monotonic = time.monotonic() + max(0.0, deadline_epoch - time.time())
            buffer = None
            if adapter == "http_chat":
                buffer = ChatStreamBuffer(profile.queue_capacity)
                self._buffers[binding.run_id] = buffer
            # Register cancellable ownership at reservation, before any HTTP
            # success/role flush; actual child dispatch is gated later.
            worker_handle = self._register_worker_handle(
                binding,
                max_tokens,
                adapter=adapter,
                buffer=buffer,
                created_monotonic=created_monotonic,
                deadline_monotonic=deadline_monotonic,
            )
            if adapter == "typed_start":
                worker_handle.start()
            admission = ChatAdmission(created=True, binding=binding, run_ref=run_ref, lease=None, worker_handle=worker_handle)
            if buffer is not None:
                admission.lease = ChatLease(self, admission, buffer)
            return admission

    def start_typed_chat(self, principal: str, request: m.ChatStartRequest) -> m.ChatStartResponse:
        payload = extract_payload_from_start(request)
        reject_multigeneration_raw(request.model_dump(mode="json"))
        admission = self.reserve_chat(
            principal=principal,
            arm_handle=request.arm_handle,
            payload=payload,
            attempt_id=request.request_id,
            adapter="typed_start",
            chat_completion_id=None,
        )
        return m.ChatStartResponse(binding=admission.binding, run=admission.run_ref)

    def _register_worker_handle(
        self,
        binding: m.ChatBinding,
        max_tokens: int,
        *,
        adapter: str,
        buffer: ChatStreamBuffer | None,
        created_monotonic: float,
        deadline_monotonic: float,
    ) -> ChatWorkerHandle:
        handle = ChatWorkerHandle(
            self,
            binding,
            buffer,
            adapter=adapter,
            max_tokens=max_tokens,
            created_monotonic=created_monotonic,
            deadline_monotonic=deadline_monotonic,
        )
        self._handles[binding.run_id] = handle
        self.manager.register_worker(binding.run_id, handle)
        return handle

    def _prune_run_maps(self, run_id: str) -> None:
        with self._lock:
            self._handles.pop(run_id, None)
            self._buffers.pop(run_id, None)
            self._sink_failed.pop(run_id, None)

    def finalize_unstarted(
        self,
        binding: m.ChatBinding,
        buffer: ChatStreamBuffer | None,
        state: str,
        reason: str,
        adapter: str,
        max_tokens: int,
    ) -> None:
        finish = (
            "cancelled"
            if state == "cancelled"
            else "timeout"
            if state == "timed_out"
            else "error"
            if state in ("failed", "interrupted")
            else None
        )
        self._write_ledger(
            binding,
            None,
            state,
            finish,
            True,
            unstarted_reason=reason,
        )
        if adapter == "typed_start":
            try:
                if state == "cancelled":
                    self._update_delivery(
                        binding.run_id,
                        "cancelled",
                        reason=reason or "cancelled",
                        finish_reason="cancelled",
                        delivery_complete=False,
                        reply_finished=True,
                    )
                elif state == "timed_out":
                    self._update_delivery(
                        binding.run_id,
                        "incomplete",
                        reason=reason or "deadline_exceeded",
                        finish_reason="timeout",
                        delivery_complete=False,
                        reply_finished=True,
                    )
                elif state in ("failed", "interrupted"):
                    self._update_delivery(
                        binding.run_id,
                        "failed",
                        reason=reason or state,
                        finish_reason="error",
                        delivery_complete=False,
                        reply_finished=True,
                    )
            except Exception:
                pass
        if buffer is not None:
            buffer.finish(success=False, failure=state, terminal_state=state)
        self._prune_run_maps(binding.run_id)

    # --------------------------------------------------------------- delivery
    def _update_delivery(
        self,
        run_id: str,
        status: str,
        *,
        reason: str | None = None,
        finish_reason: str | None = None,
        delivery_complete: bool | None = None,
        reply_started: bool | None = None,
        reply_finished: bool | None = None,
    ) -> None:
        self.store.update_chat_delivery(
            run_id,
            status,
            delivery_reason=reason,
            finish_reason=finish_reason,
            delivery_complete=delivery_complete,
            reply_started=reply_started,
            reply_finished=reply_finished,
        )

    def mark_chat_streaming(self, run_id: str) -> None:
        try:
            self._update_delivery(run_id, "streaming")
        except Exception:
            pass

    def record_chat_delta(
        self,
        binding: m.ChatBinding,
        text: str,
        token_ids: list[int],
        *,
        observed_ns: str,
        burst_index: int,
    ) -> None:
        if self._test_sink_fail_after is not None:
            with self._lock:
                self._delta_count += 1
                fail_now = self._delta_count > self._test_sink_fail_after
            if fail_now:
                self.mark_delivery_incomplete_at_edge(binding.run_id, "delta_sink_failed")
                raise RuntimeError("injected delta sink failure")
        try:
            self.store.append_chat_delta(
                binding.run_id,
                channel="content",
                text=text,
                token_ids=token_ids,
                observed_ns=observed_ns,
                burst_index=burst_index,
            )
            self._update_delivery(binding.run_id, "streaming", reply_started=True)
        except Exception:
            self.mark_delivery_incomplete_at_edge(binding.run_id, "delta_sink_failed")
            raise

    def mark_delivery_incomplete_at_edge(self, run_id: str, reason: str) -> None:
        with self._lock:
            self._sink_failed[run_id] = reason
        try:
            self.store.mark_chat_delivery_incomplete(run_id, reason)
        except Exception:
            pass

    def complete_http_delivery(self, binding: m.ChatBinding, finish_reason: str) -> None:
        if binding.run_id in self._sink_failed:
            try:
                self.store.mark_chat_delivery_incomplete(binding.run_id, self._sink_failed[binding.run_id])
            except Exception:
                pass
            return
        try:
            self.store.complete_chat_delivery(binding.run_id, finish_reason)
        except Exception:
            pass

    def fail_http_delivery(
        self,
        binding: m.ChatBinding,
        reason: str,
        *,
        cancel_if_active: bool,
        worker_started: bool = True,
    ) -> None:
        try:
            snap = self.store.get_snapshot(binding.run_id)
            active = not snap.terminal
            if cancel_if_active and active:
                if not worker_started:
                    try:
                        self.store.cancel_unstarted_chat_run(binding.run_id, reason)
                    except Exception:
                        pass
                else:
                    cancel_id = f"chat-delivery-cancel-{binding.run_id}"[:128]
                    req = m.RunCancelRequest(run_id=binding.run_id, request_id=cancel_id)
                    owner = self.store.get_chat_binding_principal(binding.run_id)
                    try:
                        self.manager.cancel_run(req, principal=owner)
                    except Exception:
                        pass
                self._update_delivery(
                    binding.run_id,
                    "cancelled",
                    reason=reason,
                    finish_reason="cancelled",
                    delivery_complete=False,
                    reply_finished=True,
                )
            else:
                finish = self._finish_reason_from_store(binding.run_id, binding.effective_options.max_tokens)
                self._update_delivery(
                    binding.run_id,
                    "incomplete",
                    reason=reason,
                    finish_reason=finish if finish else None,
                    delivery_complete=False,
                )
        except Exception:
            pass

    def _finish_reason_from_store(self, run_id: str, max_tokens: int) -> str | None:
        try:
            result = self.store.get_result(run_id)
            if hasattr(result, "result") and result.status == "ready":
                state = result.result.state
                if state == "succeeded":
                    return "stop" if len(result.result.output_ids) < max_tokens else "length"
                if state == "cancelled":
                    return "cancelled"
                if state == "timed_out":
                    return "timeout"
                if state == "failed":
                    return "error"
                return "incomplete"
        except Exception:
            pass
        return None

    def finalize_worker(
        self,
        binding: m.ChatBinding,
        worker: IqStdioWorker,
        buffer: ChatStreamBuffer | None,
        adapter: str,
        max_tokens: int,
    ) -> None:
        snap = None
        try:
            snap = self.store.get_snapshot(binding.run_id)
        except Exception:
            pass
        state = snap.state if snap is not None else "failed"
        terminal = bool(snap.terminal) if snap is not None else False
        finish = self._finish_reason_from_store(binding.run_id, max_tokens)
        self._write_ledger(binding, worker, state, finish, terminal)
        if adapter == "typed_start":
            try:
                if state == "succeeded" and terminal and binding.run_id not in self._sink_failed:
                    self._update_delivery(
                        binding.run_id,
                        "complete",
                        finish_reason=finish or "stop",
                        delivery_complete=True,
                        reply_finished=True,
                    )
                elif binding.run_id in self._sink_failed:
                    self._update_delivery(
                        binding.run_id,
                        "incomplete",
                        reason=self._sink_failed[binding.run_id],
                        finish_reason=finish or "stop",
                        delivery_complete=False,
                        reply_finished=True,
                    )
                elif state == "cancelled":
                    self._update_delivery(
                        binding.run_id,
                        "cancelled",
                        reason=snap.terminal_reason if snap else "cancelled",
                        finish_reason="cancelled",
                        delivery_complete=False,
                        reply_finished=True,
                    )
                elif state == "timed_out":
                    self._update_delivery(
                        binding.run_id,
                        "incomplete",
                        reason=snap.terminal_reason if snap else "deadline_exceeded",
                        finish_reason="timeout",
                        delivery_complete=False,
                        reply_finished=True,
                    )
                elif state in ("failed", "interrupted"):
                    self._update_delivery(
                        binding.run_id,
                        "failed",
                        reason=snap.terminal_reason if snap else state,
                        finish_reason="error",
                        delivery_complete=False,
                        reply_finished=True,
                    )
            except Exception:
                pass
        if buffer is not None:
            if state == "succeeded" and terminal:
                try:
                    result = self.store.get_result(binding.run_id)
                    output_count = len(result.result.output_ids) if hasattr(result, "result") else 0
                except Exception:
                    output_count = 0
                buffer.finish(
                    success=True,
                    stats={"completion_tokens": output_count, "prefill_tps": 0.0, "decode_tps": 0.0, "avg_accept": 0.0},
                    terminal_state=state,
                )
            else:
                buffer.finish(
                    success=False,
                    failure=state,
                    terminal_state=state,
                )
        if adapter == "http_chat":
            try:
                delivery = self.store.get_chat_delivery(binding.run_id)
                if delivery is not None:
                    current_status = delivery["delivery_status"]
                    if state in ("failed", "cancelled", "timed_out", "interrupted"):
                        terminal_status = "cancelled" if state == "cancelled" else ("incomplete" if state == "timed_out" else "failed")
                        if current_status in ("failed", "cancelled", "incomplete"):
                            if delivery["finish_reason"] is None:
                                self._update_delivery(
                                    binding.run_id,
                                    current_status,
                                    finish_reason=finish or ("cancelled" if state == "cancelled" else "error"),
                                )
                        else:
                            self._update_delivery(
                                binding.run_id,
                                terminal_status,
                                reason=snap.terminal_reason if snap else state,
                                finish_reason=finish or ("cancelled" if state == "cancelled" else "error"),
                                delivery_complete=False,
                                reply_finished=True,
                            )
                    elif state == "succeeded" and delivery["finish_reason"] is None:
                        self._update_delivery(
                            binding.run_id,
                            current_status,
                            finish_reason=finish or "stop",
                        )
            except Exception:
                pass
        self._prune_run_maps(binding.run_id)

    def _write_ledger(
        self,
        binding: m.ChatBinding,
        worker: IqStdioWorker | None,
        state: str,
        finish: str | None,
        terminal: bool,
        *,
        unstarted_reason: str | None = None,
    ) -> None:
        observations = worker.observations if worker is not None and isinstance(worker.observations, dict) else {}
        transcript = observations.get("transcript", {}) if isinstance(observations, dict) else {}
        sent_lines = list(transcript.get("sent_lines", [])) if isinstance(transcript, dict) else []
        spawned = bool(isinstance(transcript, dict) and transcript.get("pid"))
        record = {
            "run_id": binding.run_id,
            "request_id": binding.request_id,
            "chat_completion_id": binding.chat_completion_id,
            "worker_generation": binding.worker_generation,
            "invocation_ordinal": binding.invocation_ordinal,
            "worker_incarnation": binding.worker_incarnation,
            "profile_id": binding.profile_id,
            "profile_generation": binding.profile_generation,
            "profile_sha256": binding.profile_sha256,
            "payload_sha256": binding.payload_sha256,
            "state": state,
            "terminal": terminal,
            "finish_reason": finish,
            "outcome_state": observations.get("outcome_state") if worker is not None else state,
            "outcome_reason": observations.get("outcome_reason") if worker is not None else (unstarted_reason or state),
            "error_code": observations.get("error_code"),
            "wire_emitted_ids": observations.get("wire_emitted_ids", []),
            "sent_lines": sent_lines,
            "spawned": spawned,
            "gen_count": sum(1 for line in sent_lines if line.startswith("GEN ")),
            "quit_count": sum(1 for line in sent_lines if line == "QUIT"),
            "received_lines": list(transcript.get("received_lines", [])) if isinstance(transcript, dict) else [],
            "pid": transcript.get("pid") if isinstance(transcript, dict) else None,
            "exit_code": transcript.get("exit_code") if isinstance(transcript, dict) else None,
            "reaped": (transcript.get("reaped") if spawned else True),
            "cleanup_actions": (transcript.get("cleanup_actions") if spawned else ["no_child_spawned"]),
            "cleanup_info": observations.get("cleanup_info"),
            "drain_info": observations.get("drain_info"),
            "profile_mode": self.iq_profile.test_mode,
        }
        try:
            self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with self._ledger_lock:
                with self._ledger_path.open("a", encoding="utf-8") as handle:
                    handle.write(canonical_json_dumps(record) + "\n")
                    handle.flush()
        except Exception:
            pass

    def read_chat_run(self, principal: str, request: m.ChatRunReadRequest) -> m.ChatRunReadResponse:
        binding = self.store.get_chat_binding(request.run_id, principal=principal)
        snap = self.store.get_snapshot(request.run_id, principal=principal)
        delivery = self.store.get_chat_delivery(request.run_id)
        deltas, next_cursor, total_deltas = self.store.list_chat_deltas(
            request.run_id,
            after=int(request.after),
            limit=request.limit,
        )
        if delivery is None:
            raise ServiceError(404, "run_not_found", f"Run {request.run_id} does not exist")
        generation_terminal = bool(snap.terminal)
        generation_state = snap.state if generation_terminal else None
        delivery_complete = bool(delivery["delivery_complete"])
        complete = bool(delivery_complete and int(next_cursor) >= total_deltas)
        return m.ChatRunReadResponse(
            run_id=binding.run_id,
            binding=binding,
            state=snap.state,
            terminal=snap.terminal,
            result_ready=snap.result_ready,
            generation_terminal=generation_terminal,
            generation_state=generation_state,
            delivery_status=delivery["delivery_status"],
            delivery_complete=bool(delivery["delivery_complete"]),
            delivery_reason=delivery["delivery_reason"],
            finish_reason=delivery["finish_reason"],
            reply_started=bool(delivery["reply_started"]),
            reply_finished=bool(delivery["reply_finished"]),
            deltas=deltas,
            next_cursor=next_cursor,
            complete=complete,
        )

    def shutdown(self) -> None:
        with self._lock:
            handles = list(self._handles.values())
        for handle in handles:
            handle.join(timeout=2.0)
        self.store.mark_unfinished_chat_delivery_incomplete("service_shutdown")
