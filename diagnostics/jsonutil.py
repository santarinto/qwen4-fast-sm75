"""Strict JSON parsing and canonical serialization for the diagnostics API."""
from __future__ import annotations

import json
import math
from typing import Any


class StrictJsonError(ValueError):
    """Raised when input JSON violates the strict wire contract."""


def _reject_constant(value: str) -> None:
    raise StrictJsonError(f"non-finite JSON number is not allowed: {value}")


def _parse_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise StrictJsonError(f"non-finite JSON number is not allowed: {value}")
    return parsed


def _parse_int(value: str) -> int:
    if len(value.lstrip("-")) > 64:
        raise StrictJsonError("JSON integer exceeds bounded digit length")
    return int(value)


def _pairs_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise StrictJsonError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json_loads(text: str | bytes) -> Any:
    """Parse JSON while rejecting duplicate keys, NaN/Infinity and overflow."""
    if isinstance(text, bytes):
        try:
            text = text.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise StrictJsonError(f"body is not valid UTF-8: {exc}") from exc
    if not isinstance(text, str):
        raise StrictJsonError("JSON input must be text or bytes")
    try:
        return json.loads(
            text,
            object_pairs_hook=_pairs_no_duplicates,
            parse_constant=_reject_constant,
            parse_float=_parse_float,
            parse_int=_parse_int,
        )
    except StrictJsonError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise StrictJsonError(str(exc)) from exc


def canonical_json_dumps(value: Any) -> str:
    """Deterministic JSON for wire comparisons, digests and journal bytes."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def canonical_json_bytes(value: Any) -> bytes:
    return canonical_json_dumps(value).encode("utf-8")
