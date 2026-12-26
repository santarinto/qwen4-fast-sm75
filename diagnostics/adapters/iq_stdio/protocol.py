"""Pinned IQ stdio wire grammar from csrc/engine_iq.cu:10749-10901.

Supported output lines:
  CAPS cancel_sigusr1 delta_prompt
  READY
  T ID[,ID...]
  DONE <completion_tokens> <prefill_tps> <decode_tps> <avg_accept>
  ERR <message>

Only GEN nospec N - ID,ID is ever emitted; no flags, sample/delta prompt,
arbitrary command, shell or file path crosses this boundary.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

GEN_RE = re.compile(r"^GEN nospec ([1-9][0-9]*) - ((?:0|[1-9][0-9]*)(?:,(?:0|[1-9][0-9]*))*)$")
CAPS_RE = re.compile(r"^CAPS(?: ([A-Za-z][A-Za-z0-9_.-]{0,31})){0,16}$")
T_RE = re.compile(r"^T ((?:0|[1-9][0-9]*)(?:,(?:0|[1-9][0-9]*))*)$")
DONE_RE = re.compile(
    r"^DONE (0|[1-9][0-9]*) "
    r"((?:0|[1-9][0-9]*)(?:\.[0-9]+)?) "
    r"((?:0|[1-9][0-9]*)(?:\.[0-9]+)?) "
    r"((?:0|[1-9][0-9]*)(?:\.[0-9]+)?)$"
)
ERR_RE = re.compile(r"^ERR ([\x20-\x7e]{1,256})$")

MAX_LINE_BYTES = 2048
MAX_STDOUT_BYTES = 1_000_000
MAX_STDERR_BYTES = 4096
MAX_INPUT_IDS = 16
MAX_OUTPUT_TOKENS = 8
MAX_TOKEN_ID = 1_000_000_000
MAX_FLOAT = 1.0e12


class IqProtocolError(Exception):
    def __init__(self, code: str, message: str, *, excerpt: str | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.excerpt = excerpt


@dataclass(frozen=True)
class CapsMessage:
    caps: tuple[str, ...]


@dataclass(frozen=True)
class ReadyMessage:
    pass


@dataclass(frozen=True)
class TokensMessage:
    token_ids: tuple[int, ...]


@dataclass(frozen=True)
class DoneMessage:
    completion_tokens: int
    prefill_tps: float
    decode_tps: float
    avg_accept: float


@dataclass(frozen=True)
class ErrMessage:
    message: str


ProtocolMessage = CapsMessage | ReadyMessage | TokensMessage | DoneMessage | ErrMessage


def safe_excerpt(raw: bytes | str, limit: int = 160) -> str:
    if isinstance(raw, bytes):
        text = raw[:limit].decode("utf-8", "replace")
    else:
        text = raw[:limit]
    cleaned = "".join(ch if 32 <= ord(ch) <= 126 else "?" for ch in text)
    return cleaned[:limit]


def validate_raw_ids(input_ids: list[int], max_new_tokens: int) -> None:
    if not (1 <= len(input_ids) <= MAX_INPUT_IDS):
        raise ValueError(f"input_ids must contain 1..{MAX_INPUT_IDS} raw IDs")
    for token_id in input_ids:
        if isinstance(token_id, bool) or not isinstance(token_id, int) or not (0 <= token_id <= MAX_TOKEN_ID):
            raise ValueError(f"raw input ID outside 0..{MAX_TOKEN_ID}")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or not (1 <= max_new_tokens <= MAX_OUTPUT_TOKENS):
        raise ValueError(f"max_new_tokens must be 1..{MAX_OUTPUT_TOKENS}")


def format_gen(input_ids: list[int], max_new_tokens: int) -> str:
    """Emit only the pinned GEN nospec form: GEN nospec N - ID,ID."""
    validate_raw_ids(input_ids, max_new_tokens)
    return f"GEN nospec {max_new_tokens} - {','.join(str(x) for x in input_ids)}"


def parse_protocol_line(line: str) -> ProtocolMessage:
    if line == "READY":
        return ReadyMessage()
    if line.startswith("CAPS"):
        match = CAPS_RE.fullmatch(line)
        if not match:
            raise IqProtocolError(
                "engine_malformed_line",
                "malformed CAPS line from IQ stdio child",
                excerpt=safe_excerpt(line),
            )
        caps = tuple(line.split()[1:])
        return CapsMessage(caps=caps)
    if line.startswith("T "):
        match = T_RE.fullmatch(line)
        if not match:
            raise IqProtocolError(
                "engine_malformed_line",
                "malformed T CSV line from IQ stdio child",
                excerpt=safe_excerpt(line),
            )
        ids: list[int] = []
        for item in match.group(1).split(","):
            value = int(item)
            if value > MAX_TOKEN_ID:
                raise IqProtocolError(
                    "engine_malformed_line",
                    f"T token ID exceeds {MAX_TOKEN_ID}",
                    excerpt=safe_excerpt(line),
                )
            ids.append(value)
        if len(ids) > MAX_OUTPUT_TOKENS:
            raise IqProtocolError(
                "engine_count_mismatch",
                f"T burst has {len(ids)} IDs, above maximum {MAX_OUTPUT_TOKENS}",
                excerpt=safe_excerpt(line),
            )
        return TokensMessage(token_ids=tuple(ids))
    if line.startswith("DONE"):
        match = DONE_RE.fullmatch(line)
        if not match:
            raise IqProtocolError(
                "engine_malformed_line",
                "malformed DONE line from IQ stdio child",
                excerpt=safe_excerpt(line),
            )
        count = int(match.group(1))
        vals: list[float] = []
        for field in match.groups()[1:]:
            val = float(field)
            if not math.isfinite(val) or val < 0.0 or val > MAX_FLOAT:
                raise IqProtocolError(
                    "engine_malformed_line",
                    "nonfinite or out-of-range DONE value from IQ stdio child",
                    excerpt=safe_excerpt(line),
                )
            vals.append(val)
        return DoneMessage(
            completion_tokens=count,
            prefill_tps=vals[0],
            decode_tps=vals[1],
            avg_accept=vals[2],
        )
    if line.startswith("ERR"):
        match = ERR_RE.fullmatch(line)
        if not match:
            raise IqProtocolError(
                "engine_malformed_line",
                "malformed ERR line from IQ stdio child",
                excerpt=safe_excerpt(line),
            )
        return ErrMessage(message=match.group(1))
    raise IqProtocolError(
        "engine_malformed_line",
        "unexpected stdout line from IQ stdio child",
        excerpt=safe_excerpt(line),
    )


class LineAssembler:
    """Incrementally assemble bounded lines across arbitrary split pipe writes."""

    def __init__(self, max_line_bytes: int = MAX_LINE_BYTES, max_total_bytes: int = MAX_STDOUT_BYTES):
        self.max_line_bytes = max_line_bytes
        self.max_total_bytes = max_total_bytes
        self._buf = bytearray()
        self.total_bytes = 0

    def feed(self, chunk: bytes) -> list[str]:
        self.total_bytes += len(chunk)
        if self.total_bytes > self.max_total_bytes:
            raise IqProtocolError(
                "engine_protocol_error",
                f"stdout exceeded {self.max_total_bytes} bytes",
            )
        self._buf.extend(chunk)
        lines: list[str] = []
        while True:
            idx = self._buf.find(b"\n")
            if idx < 0:
                if len(self._buf) > self.max_line_bytes:
                    excerpt = safe_excerpt(bytes(self._buf))
                    self._buf.clear()
                    raise IqProtocolError(
                        "engine_malformed_line",
                        f"stdout line exceeded {self.max_line_bytes} bytes without newline",
                        excerpt=excerpt,
                    )
                break
            raw = bytes(self._buf[:idx])
            del self._buf[: idx + 1]
            if len(raw) > self.max_line_bytes:
                raise IqProtocolError(
                    "engine_malformed_line",
                    f"stdout line exceeded {self.max_line_bytes} bytes",
                    excerpt=safe_excerpt(raw),
                )
            if raw.endswith(b"\r"):
                raw = raw[:-1]
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise IqProtocolError(
                    "engine_malformed_line",
                    "stdout line is not valid UTF-8/ASCII",
                    excerpt=safe_excerpt(raw),
                ) from exc
            if line == "":
                continue
            lines.append(line)
        return lines

    @property
    def partial_bytes(self) -> int:
        return len(self._buf)

    def partial_excerpt(self) -> str:
        return safe_excerpt(bytes(self._buf)) if self._buf else ""

    def finish(self) -> list[str]:
        if self._buf:
            raw = bytes(self._buf)
            self._buf.clear()
            raise IqProtocolError(
                "engine_malformed_line",
                "truncated stdout line at child exit (no newline)",
                excerpt=safe_excerpt(raw),
            )
        return []
