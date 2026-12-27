"""Bounded recorded-evidence importer (the only parser in the service).

All bytes are supplied by the caller inside a versioned hex/base64 manifest;
no caller path, URL, archive or executable is resolved.  Source bytes are
verified against declared length and SHA-256 before any text decoding.  The
importer returns typed metadata for immutable private artifact storage.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass
from typing import Any, get_args

from .. import models as m
from ..errors import ServiceError
from ..jsonutil import StrictJsonError, canonical_json_bytes, strict_json_loads

FORMAT_PARTS: dict[str, dict[str, Any]] = {
    "q92.records.v1": {
        "primary": "records",
        "required": {"records": "q92.records.json.v1"},
        "optional": {"prompt_sidecar": "q92.prompts.json.v1"},
    },
    "q92.fp32_rows.v1": {
        "primary": "raw_fp32",
        "required": {"raw_fp32": "q92.fp32_rows.bin.v1"},
        "optional": {},
    },
    "q4lg.v1": {
        "primary": "q4lg",
        "required": {"q4lg": "q4lg.bin.v1"},
        "optional": {},
    },
    "replay.v1": {
        "primary": "replay",
        "required": {"replay": "q4sm.replay.json.v1"},
        "optional": {},
    },
    "public_log.v1": {
        "primary": "public_log",
        "required": {"public_log": "qwen4_fast.log_excerpt.v1"},
        "optional": {},
    },
}

SUPPORTED_IMPORT_FORMATS = tuple(FORMAT_PARTS.keys())
MAX_RECORDS_ROWS = 256
MAX_Q4LG_CELLS = 1024
MAX_PUBLIC_LOG_LINES = 256
_LOG_LINE_RE = re.compile(
    r"^\[gen\] stream prompt=([0-9]+) comp=([0-9]+) "
    r"prefill=([0-9]+(?:\.[0-9]+)?) tok/s decode=([0-9]+(?:\.[0-9]+)?) tok/s "
    r"accept=([0-9]+(?:\.[0-9]+)?)x finish=([a-z_]+)$"
)
_SAFE_TEXT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

_JSON_PART_DTYPES = frozenset({"json", "utf8", "bytes"})
_TERMINAL_STATES = frozenset(get_args(m.TerminalState))
_ALLOWED_SOURCE_KINDS: dict[str, frozenset[str]] = {
    "q92.records.v1": frozenset({"measured", "synthetic", "declared", "unknown"}),
    "q92.fp32_rows.v1": frozenset({"measured", "synthetic", "declared", "unknown"}),
    "q4lg.v1": frozenset({"measured", "synthetic", "declared", "unknown"}),
    "replay.v1": frozenset({"replay", "synthetic", "declared", "unknown"}),
    "public_log.v1": frozenset({"public_fixture", "synthetic", "declared", "unknown"}),
}
_HOST_BIN_KEYS = frozenset({"q8", "norm", "rope", "h2d", "launch", "d2h", "probe"})
_DEVICE_OVERLAY_KEYS = frozenset({"r0_projection", "r0_attention", "r1_projection", "r1_attention"})
_COUNTER_KEYS = frozenset(
    {"q8", "norm", "rope", "h2d", "launch", "d2h", "probe", "up", "down", "groups", "kernels", "scalars", "weight"}
)


@dataclass(frozen=True)
class PreparedPart:
    role: str
    part_format: str
    length: int
    sha256: str
    content: bytes
    summary: m.ArtifactPartSummary


@dataclass(frozen=True)
class PreparedArtifact:
    request_id: str
    format: str
    manifest_version: str
    source: m.ArtifactSource
    manifest_sha256: str
    original_sha256: str
    total_bytes: int
    parts: tuple[PreparedPart, ...]
    coverage: m.ArtifactCoverage
    missing: tuple[m.MissingField, ...]
    metadata: m.ArtifactMetadata


def _fail(
    code: str,
    message: str,
    *,
    status: int = 400,
    details: dict[str, str | int | bool | None] | None = None,
) -> None:
    raise ServiceError(status, code, message, details=details or {})


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _safe_text(value: str, field: str) -> str:
    if not _SAFE_TEXT_RE.fullmatch(value):
        _fail("invalid_artifact", f"{field} must be a safe short token", details={"field": field})
    return value


def _decode_part(part: m.ArtifactPartInput, decoded_limit: int) -> bytes:
    length = int(part.length)
    if length < 0 or length > decoded_limit:
        _fail(
            "decoded_size_limit",
            f"part {part.role} decoded length exceeds the {decoded_limit}-byte cap",
            status=413,
            details={"role": part.role, "length": length, "max_decoded_bytes": decoded_limit},
        )
    expected_b64 = ((length + 2) // 3) * 4
    if len(part.base64) != expected_b64:
        _fail(
            "invalid_base64",
            "part base64 length is not canonical for the declared byte length",
            details={"role": part.role},
        )
    try:
        encoded = part.base64.encode("ascii")
        raw = base64.b64decode(encoded, validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError):
        _fail("invalid_base64", "part content is not canonical base64", details={"role": part.role})
    if base64.b64encode(raw).decode("ascii") != part.base64:
        _fail("invalid_base64", "part content is not canonical base64", details={"role": part.role})
    if len(raw) != length:
        _fail(
            "length_mismatch",
            "decoded part length does not match the manifest",
            details={"role": part.role, "declared": length, "actual": len(raw)},
        )
    digest = hashlib.sha256(raw).hexdigest()
    if digest != part.sha256:
        _fail(
            "hash_mismatch",
            "part SHA-256 does not match the manifest",
            details={"role": part.role},
        )
    return raw


_ACTIVE_MARKERS = (
    b"<script",
    b"<html",
    b"<!doctype html",
    b"<?php",
    b"<svg",
    b"<iframe",
    b"<object",
    b"<embed",
    b"javascript:",
)
_EXECUTABLE_OR_ARCHIVE_MAGIC = (
    b"\x7fELF",
    b"MZ",
    b"PK\x03\x04",
    b"PK\x05\x06",
    b"\x1f\x8b",
    b"BZh",
    b"7z\xbc\xaf\x27\x1c",
    b"Rar!",
    b"\xfd7zXZ\x00",
)


def _reject_active_payload(raw: bytes, role: str) -> None:
    lowered = raw.lower()
    if (
        raw.startswith(_EXECUTABLE_OR_ARCHIVE_MAGIC)
        or lowered.startswith(b"#!")
        or any(marker in lowered for marker in _ACTIVE_MARKERS)
    ):
        _fail(
            "unsupported_payload",
            "archives, executables and active markup are not accepted",
            details={"role": role},
        )


def _decode_utf8_json(raw: bytes, role: str) -> Any:
    try:
        text = raw.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError:
        _fail("invalid_utf8", "part is not valid UTF-8", details={"role": role})
    try:
        return strict_json_loads(text)
    except (StrictJsonError, RecursionError) as exc:
        _fail("invalid_json", str(exc)[:512], details={"role": role})


def _require_keys(
    obj: Any,
    required: set[str],
    *,
    optional: set[str] | None = None,
    label: str,
) -> dict[str, Any]:
    if not isinstance(obj, dict):
        _fail("invalid_artifact", f"{label} must be an object")
    allowed = required | (optional or set())
    unknown = set(obj) - allowed
    missing = required - set(obj)
    if unknown:
        _fail("invalid_artifact", f"{label} has unknown fields", details={"field": sorted(unknown)[0]})
    if missing:
        _fail("invalid_artifact", f"{label} is missing required fields", details={"field": sorted(missing)[0]})
    return obj


def _plain_int(value: Any, field: str, *, minimum: int = 0, maximum: int = 1_000_000_000) -> int:
    if not _is_int(value) or value < minimum or value > maximum:
        _fail("invalid_artifact", f"{field} must be an integer in [{minimum}, {maximum}]", details={"field": field})
    return int(value)


def _finite_number(value: Any, field: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail("invalid_artifact", f"{field} must be a finite number", details={"field": field})
    parsed = float(value)
    if not math.isfinite(parsed) or (positive and parsed <= 0):
        _fail("invalid_artifact", f"{field} must be a finite positive number", details={"field": field})
    return parsed


def _validate_clocks(values: Any, field: str) -> list[int]:
    if not isinstance(values, list) or len(values) != 8:
        _fail("invalid_artifact", f"{field} must contain 8 clock/throttle fields", details={"field": field})
    out: list[int] = []
    for group_start in (0, 4):
        group = values[group_start : group_start + 4]
        if not all(_is_int(x) for x in group):
            _fail("invalid_artifact", f"{field} must contain integers", details={"field": field})
        g, mval, p, t = (int(x) for x in group)
        if not (0 < g <= 1620 and 0 < mval <= 6501 and 0 <= p <= 15 and t in (0, 1)):
            _fail("invalid_artifact", f"{field} clock/throttle group is out of bounds", details={"field": field})
        out.extend([g, mval, p, t])
    return out


def _validate_counters(counters: Any, *, row_index: int) -> None:
    if not isinstance(counters, dict) or not counters:
        _fail("invalid_artifact", "counters must be a non-empty object", details={"row": row_index})
    if len(counters) > len(_COUNTER_KEYS):
        _fail("invalid_artifact", "counters exceed the bounded known structure", details={"row": row_index})
    unknown = sorted(set(counters) - _COUNTER_KEYS)
    if unknown:
        _fail(
            "invalid_artifact",
            "counters contain an unknown field",
            details={"row": row_index, "field": str(unknown[0])},
        )
    for key, value in counters.items():
        if key == "groups":
            if (
                not isinstance(value, list)
                or len(value) != 4
                or not all(_is_int(item) and 0 <= int(item) <= 10**18 for item in value)
            ):
                _fail(
                    "invalid_artifact",
                    "counters.groups must contain four bounded non-negative integers",
                    details={"row": row_index, "field": key},
                )
        elif not _is_int(value) or int(value) < 0 or int(value) > 10**18:
            _fail(
                "invalid_artifact",
                "counters must be bounded non-negative integers",
                details={"row": row_index, "field": key},
            )


def _validate_breakdown(
    value: Any,
    *,
    ttft_ns: int,
    decode_ns: int,
    row_index: int,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail("invalid_artifact", "measure row breakdown must be an object", details={"row": row_index})
    _require_keys(value, {"prompt", "decode"}, label="breakdown")
    expected_counts = {"prompt": 1, "decode": 2}
    expected_timings = {"prompt": ttft_ns, "decode": decode_ns}
    for group_name in ("prompt", "decode"):
        group = value[group_name]
        _require_keys(group, {"steps", "other_host_ns"}, label=f"breakdown.{group_name}")
        steps = group["steps"]
        if not isinstance(steps, list) or len(steps) != expected_counts[group_name]:
            _fail(
                "invalid_artifact",
                f"breakdown.{group_name}.steps has an unexpected length",
                details={"row": row_index, "field": group_name},
            )
        if not _is_int(group["other_host_ns"]) or int(group["other_host_ns"]) < 0:
            _fail("invalid_artifact", "other_host_ns must be a non-negative integer", details={"row": row_index})
        total_host = 0
        total_device = 0
        for step in steps:
            _require_keys(step, {"host_ns", "device_overlay_ns", "counters"}, label=f"breakdown.{group_name}.step")
            for bin_name in ("host_ns", "device_overlay_ns"):
                bins = step[bin_name]
                if not isinstance(bins, dict) or not bins:
                    _fail("invalid_artifact", f"{bin_name} must be a non-empty object", details={"row": row_index})
                allowed_bins = _HOST_BIN_KEYS if bin_name == "host_ns" else _DEVICE_OVERLAY_KEYS
                unknown_bins = sorted(set(bins) - allowed_bins)
                if unknown_bins:
                    _fail(
                        "invalid_artifact",
                        f"{bin_name} contains an unknown field",
                        details={"row": row_index, "field": str(unknown_bins[0])},
                    )
                for key, bin_value in bins.items():
                    if not isinstance(key, str) or not re.fullmatch(r"[a-z0-9_]{1,64}", key):
                        _fail("invalid_artifact", f"invalid {bin_name} field name", details={"row": row_index})
                    amount = _plain_int(bin_value, f"{bin_name}.{key}", maximum=10**18)
                    if bin_name == "host_ns":
                        total_host += amount
                    else:
                        total_device += amount
            _validate_counters(step["counters"], row_index=row_index)
        if total_host + int(group["other_host_ns"]) != expected_timings[group_name]:
            _fail(
                "invalid_artifact",
                "breakdown host bins plus other_host_ns must equal the measured row timing",
                details={"row": row_index, "field": group_name},
            )
        if total_device > expected_timings[group_name]:
            _fail(
                "invalid_artifact",
                "device_overlay_ns bins exceed the measured row timing",
                details={"row": row_index, "field": group_name},
            )
    return value


def _parse_q92_records(
    records_raw: bytes,
    sidecar_raw: bytes | None,
) -> tuple[m.ArtifactMetadata, m.ArtifactCoverage, list[m.MissingField]]:
    data = _decode_utf8_json(records_raw, "records")
    _require_keys(
        data,
        {
            "n",
            "order",
            "process_ns",
            "model_ns",
            "init_ns",
            "cold_first_ns",
            "cold_wall_ns",
            "rows",
            "kind",
        },
        label="q92 records",
    )
    if not isinstance(data["n"], str) or not re.fullmatch(r"[0-9]{1,8}", data["n"]):
        _fail("invalid_artifact", "records.n must be a decimal string")
    declared_width = int(data["n"])
    if declared_width < 1 or declared_width > 4096:
        _fail("invalid_artifact", "records.n must be a positive bounded input width")
    if not isinstance(data["order"], str) or not re.fullmatch(r"[A-Z]{1,16}", data["order"]):
        _fail("invalid_artifact", "records.order must be an uppercase mode sequence")
    if not isinstance(data["kind"], str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", data["kind"]):
        _fail("invalid_artifact", "records.kind must be a safe token")
    process_ns = _plain_int(data["process_ns"], "process_ns", minimum=1, maximum=10**18)
    model_ns = _plain_int(data["model_ns"], "model_ns", minimum=1, maximum=10**18)
    init_ns = _plain_int(data["init_ns"], "init_ns", minimum=0, maximum=10**18)
    cold_first_ns = _plain_int(data["cold_first_ns"], "cold_first_ns", minimum=1, maximum=10**18)
    cold_wall_ns = _plain_int(data["cold_wall_ns"], "cold_wall_ns", minimum=1, maximum=10**18)
    if not (model_ns + init_ns < cold_first_ns < cold_wall_ns <= process_ns):
        _fail("invalid_artifact", "records startup/cold timing arithmetic is inconsistent")
    rows_raw = data["rows"]
    if not isinstance(rows_raw, list) or not rows_raw or len(rows_raw) > MAX_RECORDS_ROWS:
        _fail("invalid_artifact", "records.rows must contain 1..256 rows")

    prompts: dict[str, list[int]] = {}
    sidecar_outputs: dict[str, list[int]] = {}
    if sidecar_raw is not None:
        sidecar = _decode_utf8_json(sidecar_raw, "prompt_sidecar")
        if not isinstance(sidecar, dict):
            _fail("invalid_artifact", "prompt sidecar must be an object")
        for mode, key in (("A", f"serial{declared_width}"), ("B", f"batch{declared_width}")):
            spec = sidecar.get(key)
            if not isinstance(spec, dict):
                _fail(
                    "invalid_artifact",
                    f"prompt sidecar is missing {key} for declared width {declared_width}",
                    details={"field": key},
                )
            _require_keys(spec, {"ids", "prompt", "hashes"}, label=f"prompt sidecar.{key}")
            if not isinstance(spec["prompt"], str):
                _fail("invalid_artifact", f"{key}.prompt must be comma-separated token IDs")
            prompt_parts = spec["prompt"].split(",")
            if not prompt_parts or len(prompt_parts) > 4096 or any(not re.fullmatch(r"(0|[1-9][0-9]{0,9})", p) for p in prompt_parts):
                _fail("invalid_artifact", f"{key}.prompt must contain bounded decimal token IDs")
            if len(prompt_parts) != declared_width:
                _fail(
                    "invalid_artifact",
                    f"{key}.prompt length must equal declared width n",
                    details={"field": key, "width": declared_width, "actual": len(prompt_parts)},
                )
            prompt_ids = [int(p) for p in prompt_parts]
            if any(v > 1_000_000_000 for v in prompt_ids):
                _fail("invalid_artifact", f"{key}.prompt token ID exceeds bounds")
            ids = spec["ids"]
            if not isinstance(ids, list) or not ids or len(ids) > 8 or not all(_is_int(v) and 0 <= v <= 1_000_000_000 for v in ids):
                _fail("invalid_artifact", f"{key}.ids must be a bounded token-ID list")
            hashes = spec["hashes"]
            if (
                not isinstance(hashes, list)
                or len(hashes) != len(ids)
                or not all(isinstance(h, str) and re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes)
            ):
                _fail("invalid_artifact", f"{key}.hashes must match the bounded output ID count")
            prompts[mode] = prompt_ids
            sidecar_outputs[mode] = [int(v) for v in ids]

    rows: list[m.ArtifactRecordRow] = []
    seen_measure = False
    for idx, raw_row in enumerate(rows_raw):
        _require_keys(
            raw_row,
            {"mode", "phase", "ids", "outputs", "inputs", "ttft_ns", "decode_ns", "wall_ns", "before", "after"},
            optional={"prefill_tps", "decode_tps", "breakdown"},
            label=f"records.rows[{idx}]",
        )
        mode = raw_row["mode"]
        phase = raw_row["phase"]
        if mode not in ("A", "B"):
            _fail("invalid_artifact", "row mode must be A or B", details={"row": idx})
        if phase not in ("cold", "gate", "warmup", "measure"):
            _fail("invalid_artifact", "row phase is not recognized", details={"row": idx})
        if phase == "measure":
            seen_measure = True
        ids = raw_row["ids"]
        if not isinstance(ids, list) or not ids or len(ids) > 8 or not all(_is_int(v) and 0 <= v <= 1_000_000_000 for v in ids):
            _fail("invalid_artifact", "row ids must be a bounded token-ID list", details={"row": idx})
        outputs = _plain_int(raw_row["outputs"], "outputs", maximum=8)
        if outputs != len(ids):
            _fail("invalid_artifact", "row outputs must equal len(ids)", details={"row": idx})
        inputs = _plain_int(raw_row["inputs"], "inputs", maximum=4096)
        if inputs != declared_width:
            _fail(
                "invalid_artifact",
                "row input count must equal declared width n",
                details={"row": idx, "width": declared_width, "inputs": inputs},
            )
        ttft_ns = _plain_int(raw_row["ttft_ns"], "ttft_ns", minimum=1, maximum=10**18)
        decode_ns = _plain_int(raw_row["decode_ns"], "decode_ns", minimum=1, maximum=10**18)
        wall_ns = _plain_int(raw_row["wall_ns"], "wall_ns", minimum=1, maximum=10**18)
        if ttft_ns + decode_ns != wall_ns:
            _fail("invalid_artifact", "row ttft_ns + decode_ns must equal wall_ns", details={"row": idx})
        before = _validate_clocks(raw_row["before"], f"rows[{idx}].before")
        after = _validate_clocks(raw_row["after"], f"rows[{idx}].after")
        input_ids: list[int] | None = None
        if sidecar_raw is not None:
            if mode not in prompts or inputs != len(prompts[mode]):
                _fail("invalid_artifact", "sidecar prompt length does not match row input count", details={"row": idx})
            if [int(v) for v in ids] != sidecar_outputs[mode]:
                _fail("invalid_artifact", "sidecar output IDs do not match row ids", details={"row": idx})
            input_ids = prompts[mode]
        prefill_tps = raw_row.get("prefill_tps")
        decode_tps = raw_row.get("decode_tps")
        if (prefill_tps is None) != (decode_tps is None):
            _fail("invalid_artifact", "prefill_tps and decode_tps must be provided together", details={"row": idx})
        parsed_prefill = _finite_number(prefill_tps, "prefill_tps", positive=True) if prefill_tps is not None else None
        parsed_decode = _finite_number(decode_tps, "decode_tps", positive=True) if decode_tps is not None else None
        breakdown = raw_row.get("breakdown")
        if breakdown is not None:
            _validate_breakdown(breakdown, ttft_ns=ttft_ns, decode_ns=decode_ns, row_index=idx)
        if phase == "measure" and breakdown is None:
            _fail("invalid_artifact", "measure rows require declared diagnostic breakdown", details={"row": idx})
        input_ids_provenance = (
            "declared by sidecar, identity unverified" if input_ids is not None else None
        )
        rows.append(
            m.ArtifactRecordRow(
                index=idx,
                mode=mode,
                phase=phase,
                input_count=inputs,
                input_ids=input_ids,
                input_ids_provenance=input_ids_provenance,
                output_count=outputs,
                output_ids=[int(v) for v in ids],
                ttft_ns=str(ttft_ns),
                decode_ns=str(decode_ns),
                wall_ns=str(wall_ns),
                before=before,
                after=after,
                prefill_tps=parsed_prefill,
                decode_tps=parsed_decode,
                breakdown=breakdown,
            )
        )
    if not seen_measure:
        _fail("invalid_artifact", "recording has no measure rows")
    measure_modes = "".join(row.mode for row in rows if row.phase == "measure")
    if measure_modes != data["order"]:
        _fail(
            "invalid_artifact",
            "records.order must match the measured row mode sequence",
            details={"order": data["order"], "measured_order": measure_modes},
        )
    pre_modes = "".join(row.mode for row in rows if row.phase != "measure")
    if pre_modes and len(data["order"]) >= 2 and pre_modes != data["order"][:2] * 2:
        _fail(
            "invalid_artifact",
            "pre-measure row modes must match the declared order prefix",
            details={"order": data["order"], "pre_modes": pre_modes},
        )

    missing: list[m.MissingField] = [
        m.MissingField(
            field="device_timestamps",
            reason="unavailable",
            scope="q92.records",
            evidence="host_ns and device_overlay_ns are separate relative bins; no absolute device start times",
        ),
        m.MissingField(
            field="speed_verdict",
            reason="not_applicable",
            scope="q92.records",
            evidence="raw process records only; no benchmark verdict is inferred by import",
        ),
    ]
    if sidecar_raw is None:
        missing.insert(
            0,
            m.MissingField(
                field="input_ids",
                reason="unavailable",
                scope="q92.records.rows",
                evidence="records.json carries input counts and output IDs only; explicit prompt sidecar not provided",
            ),
        )
    phases_present = [
        phase
        for phase in ("cold", "gate", "warmup", "measure")
        if any(row.phase == phase for row in rows)
    ]
    if len(phases_present) == 1:
        phase_text = phases_present[0]
    else:
        phase_text = ", ".join(phases_present[:-1]) + " and " + phases_present[-1]
    prompt_provenance = (
        "declared by sidecar, identity unverified" if sidecar_raw is not None else None
    )
    sidecar_summary = (
        "; prompt IDs declared by sidecar, identity unverified"
        if sidecar_raw is not None
        else ""
    )
    metadata = m.ArtifactMetadata(
        q92_records=m.ArtifactQ92Records(
            n=data["n"],
            order=data["order"],
            kind=data["kind"],
            process_ns=str(process_ns),
            model_ns=str(model_ns),
            init_ns=str(init_ns),
            cold_first_ns=str(cold_first_ns),
            cold_wall_ns=str(cold_wall_ns),
            sidecar_bound=sidecar_raw is not None,
            prompt_input_ids_provenance=prompt_provenance,
            prompts=[
                m.ArtifactPromptBinding(
                    mode=mode,
                    input_ids=ids,
                    provenance="declared by sidecar, identity unverified",
                    identity_verified=False,
                )
                for mode, ids in prompts.items()
            ],
            rows=rows,
        )
    )
    coverage = m.ArtifactCoverage(
        summary=(
            f"Q92 {declared_width}-{data['kind']} recording: {len(rows)} rows including {phase_text}; "
            f"host and device overlay bins kept separate{sidecar_summary}"
        ),
        rows=len(rows),
        events=0,
        tokens=0,
        positions=[],
        output_ids=[],
        fields=[
            "mode",
            "phase",
            "inputs",
            "outputs",
            "ttft_ns",
            "decode_ns",
            "wall_ns",
            "before",
            "after",
            "host_ns",
            "device_overlay_ns",
        ]
        + (
            ["prompt_ids", "declared_prompt_ids_identity_unverified"]
            if sidecar_raw is not None
            else []
        ),
    )
    return metadata, coverage, missing


def _parse_q92_fp32(raw: bytes, part: m.ArtifactPartInput) -> tuple[m.ArtifactMetadata, m.ArtifactCoverage, list[m.MissingField]]:
    if part.shape is None or len(part.shape) != 2:
        _fail("invalid_artifact", "raw FP32 rows require an explicit two-dimensional shape")
    rows, width = (int(part.shape[0]), int(part.shape[1]))
    if rows < 1 or width < 1 or rows > 1024:
        _fail("invalid_artifact", "raw FP32 shape dimensions are out of bounds")
    if part.dtype != "float32":
        _fail("invalid_artifact", "raw FP32 rows require dtype float32")
    if part.endian != "little":
        _fail("invalid_artifact", "raw FP32 rows require canonical little endianness")
    mapping = part.mapping
    if mapping is None:
        _fail("invalid_artifact", "raw FP32 rows require an explicit mapping")
    if mapping.row_count != rows:
        _fail("invalid_artifact", "mapping.row_count must equal shape rows")
    if len(mapping.positions) != rows:
        _fail("invalid_artifact", "mapping.positions length must equal shape rows")
    _safe_text(mapping.semantic, "mapping.semantic")
    _safe_text(mapping.mode, "mapping.mode")
    if part.position is not None and part.position not in mapping.positions:
        _fail("invalid_artifact", "declared position is not present in the explicit mapping")
    expected = rows * width * 4
    if expected != len(raw):
        _fail(
            "invalid_artifact",
            "raw FP32 byte length does not equal rows * width * 4",
            details={"expected": expected, "actual": len(raw)},
        )
    row_bytes = width * 4
    row_views: list[m.ArtifactRawFp32Row] = []
    for index in range(rows):
        offset = index * row_bytes
        chunk = raw[offset : offset + row_bytes]
        try:
            values = struct.unpack(f"<{width}f", chunk)
        except struct.error:
            _fail("invalid_artifact", "raw FP32 row could not be decoded", details={"row": index})
        if not all(math.isfinite(v) for v in values):
            _fail("invalid_artifact", "raw FP32 row contains a non-finite value", details={"row": index})
        row_views.append(
            m.ArtifactRawFp32Row(
                position=int(mapping.positions[index]),
                row_index=index,
                offset=str(offset),
                length=str(row_bytes),
                sha256=hashlib.sha256(chunk).hexdigest(),
            )
        )
    metadata = m.ArtifactMetadata(
        q92_fp32_rows=m.ArtifactRawFp32Rows(
            shape=[rows, width],
            dtype="float32",
            endian="little",
            row_count=rows,
            width=width,
            row_bytes=str(row_bytes),
            mapping=mapping,
            history=part.history,
            rows=row_views,
        )
    )
    missing = [
        m.MissingField(
            field="measured_invocation",
            reason="not_applicable",
            scope="q92.fp32_rows",
            evidence="declared raw FP32 capture is separate from the measured invocation; no timing is inferred",
        ),
        m.MissingField(
            field="device_timestamps",
            reason="unavailable",
            scope="q92.fp32_rows",
            evidence="raw row bytes carry no layer or device timestamps",
        ),
    ]
    coverage = m.ArtifactCoverage(
        summary=(
            f"Declared raw FP32 rows {rows}x{width}, little-endian, explicit mapping "
            f"{mapping.semantic} mode={mapping.mode} layer={mapping.layer}"
        ),
        rows=rows,
        events=0,
        tokens=0,
        positions=list(mapping.positions),
        output_ids=[],
        fields=["raw_fp32_rows", "shape", "dtype", "endianness", "explicit_mapping"],
    )
    return metadata, coverage, missing


def _parse_q4lg(raw: bytes) -> tuple[m.ArtifactMetadata, m.ArtifactCoverage, list[m.MissingField]]:
    if len(raw) < 16:
        _fail("invalid_artifact", "Q4LG file is truncated before its 16-byte header")
    magic, rows, vocab, width = struct.unpack("<4sIII", raw[:16])
    if magic != b"Q4LG" or int.from_bytes(magic, "little") != 0x474C3451:
        _fail("invalid_artifact", "Q4LG magic must be 0x474C3451 / 'Q4LG'")
    if width != 16:
        _fail("invalid_artifact", "Q4LG width must be 16 FP16 elements per row")
    if rows < 1 or vocab < 1:
        _fail("invalid_artifact", "Q4LG rows and vocab must be positive")
    cells = rows * vocab
    if cells > MAX_Q4LG_CELLS:
        _fail("invalid_artifact", "Q4LG dimensions exceed the bounded cell limit", details={"max_cells": MAX_Q4LG_CELLS})
    expected = 16 + 2 * cells
    if len(raw) != expected:
        _fail(
            "invalid_artifact",
            "Q4LG length must equal 16 + 2*N*V",
            details={"expected": expected, "actual": len(raw)},
        )
    values: list[m.ArtifactQ4lgValue] = []
    for index in range(cells):
        offset = 16 + index * 2
        bits = struct.unpack_from("<H", raw, offset)[0]
        value = struct.unpack_from("<e", raw, offset)[0]
        if not math.isfinite(value):
            _fail("invalid_artifact", "Q4LG contains a non-finite FP16 value", details={"cell": index})
        signed_zero = (bits & 0x7FFF) == 0 and (bits & 0x8000) != 0
        values.append(
            m.ArtifactQ4lgValue(
                row_index=index // vocab,
                column_index=index % vocab,
                bits_hex=f"{bits:04x}",
                value=value,
                signed_zero=signed_zero,
            )
        )
    metadata = m.ArtifactMetadata(
        q4lg=m.ArtifactQ4lg(
            magic="Q4LG",
            magic_uint32=0x474C3451,
            rows=rows,
            vocab_size=vocab,
            width=16,
            exact_length=str(expected),
            values=values,
        )
    )
    missing = [
        m.MissingField(
            field="prompt_tokens",
            reason="not_applicable",
            scope="q4lg",
            evidence="Q4LG header carries logits shape only; no prompt or token history is stored",
        ),
        m.MissingField(
            field="timing",
            reason="unavailable",
            scope="q4lg",
            evidence="Q4LG contains no timing or per-layer measurements",
        ),
    ]
    coverage = m.ArtifactCoverage(
        summary=f"Q4LG FP16 logits: {rows} rows x {vocab} vocab x width 16, exact 16+2NV length",
        rows=rows,
        events=0,
        tokens=0,
        positions=[],
        output_ids=[],
        fields=["q4lg_header", "fp16_values", "raw_bits", "signed_zero"],
    )
    return metadata, coverage, missing


def _parse_replay(
    raw: bytes,
    part: m.ArtifactPartInput,
) -> tuple[m.ArtifactMetadata, m.ArtifactCoverage, list[m.MissingField]]:
    data = _decode_utf8_json(raw, "replay")
    _require_keys(data, {"events", "result"}, label="replay envelope")
    from pydantic import ValidationError

    try:
        page = m.EventPage.model_validate(data["events"])
        ready = m.ReadyResult.model_validate(data["result"])
    except ValidationError as exc:
        _fail("invalid_artifact", "replay envelope does not match v1 EventPage/ReadyResult schema")
    result = ready.result
    if page.run_id != result.run_id:
        _fail("invalid_artifact", "replay page.run_id does not match result.run_id")
    expected_output_count = result.coverage.expected_output_count
    expected_coverage_positions = list(
        range(len(result.input_ids) + expected_output_count)
    )
    if result.coverage.positions != expected_coverage_positions:
        _fail(
            "invalid_artifact",
            "replay result coverage.positions must explicitly match planned input plus output budget positions",
            details={
                "expected": len(expected_coverage_positions),
                "actual": len(result.coverage.positions),
            },
        )
    actual_output_count = len(result.output_ids)
    if actual_output_count > expected_output_count:
        _fail(
            "invalid_artifact",
            "replay actual output count exceeds planned expected_output_count",
            details={"actual": actual_output_count, "budget": expected_output_count},
        )
    if part.history is not None and list(part.history) != list(result.input_ids):
        _fail("invalid_artifact", "replay manifest history must equal result.input_ids")
    if not page.items:
        _fail("invalid_artifact", "replay event page must not be empty")
    count = len(page.items)
    if count > 64:
        _fail("invalid_artifact", "replay event page exceeds 64 events")
    if page.low_seq != "1" or page.high_seq != str(count) or page.scanned_through != str(count):
        _fail("invalid_artifact", "replay page sequence bounds are inconsistent")
    if not page.complete or page.next_cursor != str(count):
        _fail("invalid_artifact", "replay page must be complete with next_cursor at high_seq")
    terminal_events: list[Any] = []
    token_events: list[Any] = []
    for index, event in enumerate(page.items, start=1):
        if event.seq != str(index):
            _fail("invalid_artifact", "replay event sequence must be contiguous from 1", details={"event": index})
        if event.run_id != page.run_id:
            _fail("invalid_artifact", "replay event run_id does not match page", details={"event": index})
        if event.request_id != result.request_id:
            _fail("invalid_artifact", "replay event request_id does not match result", details={"event": index})
        if event.kind == "state":
            is_terminal_state = event.payload.state in _TERMINAL_STATES
            if event.payload.terminal != is_terminal_state:
                _fail(
                    "invalid_artifact",
                    "replay state event terminal flag must agree with terminal state membership",
                    details={
                        "event": index,
                        "state": event.payload.state,
                        "terminal": event.payload.terminal,
                    },
                )
            expected_phase = "terminal" if is_terminal_state else "run"
            if event.phase != expected_phase:
                _fail(
                    "invalid_artifact",
                    "replay state event phase must agree with terminal state membership",
                    details={
                        "event": index,
                        "state": event.payload.state,
                        "phase": event.phase,
                        "expected_phase": expected_phase,
                    },
                )
            if is_terminal_state:
                terminal_events.append(event)
        if event.kind == "token":
            token_ordinal = len(token_events)
            token_events.append(event)
            if event.token_id != event.payload.token_id:
                _fail("invalid_artifact", "replay token event payload/token_id mismatch", details={"event": index})
            if event.payload.output_index != token_ordinal:
                _fail(
                    "invalid_artifact",
                    "replay token output_index must be contiguous from zero",
                    details={"event": index, "expected": token_ordinal, "actual": event.payload.output_index},
                )
            expected_position = len(result.input_ids) + token_ordinal
            if event.payload.position != expected_position:
                _fail(
                    "invalid_artifact",
                    "replay token payload position must match input length and output ordinal",
                    details={"event": index, "expected": expected_position, "actual": event.payload.position},
                )
            if event.payload.position not in expected_coverage_positions:
                _fail(
                    "invalid_artifact",
                    "replay token position must belong to planned coverage",
                    details={"event": index, "position": event.payload.position},
                )
            if event.position is not None and event.position != event.payload.position:
                _fail(
                    "invalid_artifact",
                    "replay token event envelope position must match payload position",
                    details={"event": index},
                )
            if event.position_count is not None and event.position_count != len(expected_coverage_positions):
                _fail(
                    "invalid_artifact",
                    "replay token event position_count must match planned coverage length",
                    details={"event": index},
                )
    if len(terminal_events) != 1:
        _fail("invalid_artifact", "replay event page must contain exactly one terminal event")
    terminal = terminal_events[0]
    if (
        terminal.seq != result.terminal_event_seq
        or result.terminal_event_seq != result.final_cursor
        or result.final_cursor != page.high_seq
    ):
        _fail(
            "invalid_artifact",
            "replay terminal event must equal result terminal_event_seq, final_cursor and page.high_seq",
            details={
                "terminal_seq": terminal.seq,
                "result_terminal_event_seq": result.terminal_event_seq,
                "result_final_cursor": result.final_cursor,
                "page_high_seq": page.high_seq,
            },
        )
    if terminal.payload.state != result.state:
        _fail("invalid_artifact", "replay result state does not match terminal event")
    if result.event_count != count or result.final_cursor != str(count):
        _fail("invalid_artifact", "replay result event_count/final_cursor are inconsistent with page")
    if page.dropped.model_dump(mode="json") != result.loss.model_dump(mode="json"):
        _fail("invalid_artifact", "replay page loss does not match result loss")
    token_ids = [int(event.payload.token_id) for event in token_events]
    if result.output_ids != token_ids:
        _fail("invalid_artifact", "replay result output_ids do not match ordered token events")
    if len(result.tokens) != len(token_events):
        _fail("invalid_artifact", "replay result token list does not match token events")
    for token_result, event in zip(result.tokens, token_events):
        if (
            token_result.event_seq != event.seq
            or token_result.token_id != event.payload.token_id
            or token_result.position != event.payload.position
            or token_result.output_index != event.payload.output_index
        ):
            _fail("invalid_artifact", "replay result token metadata does not match token event")
    metadata = m.ArtifactMetadata(
        replay=m.ArtifactReplay(
            run_id=page.run_id,
            request_id=result.request_id,
            event_count=count,
            token_ids=token_ids,
            output_ids=list(result.output_ids),
            state=result.state,
            events=list(page.items),
            result=ready,
        )
    )
    missing = [
        m.MissingField(
            field="layer_timing",
            reason="unavailable",
            scope="replay",
            evidence="replay envelope contains state/token events only; no layer instrumentation",
        ),
        m.MissingField(
            field="device_timing",
            reason="unavailable",
            scope="replay",
            evidence="replay envelope contains no device timing collection",
        ),
        m.MissingField(
            field="live_run_control",
            reason="not_applicable",
            scope="replay",
            evidence="imported replay is immutable read-only evidence and never a live run",
        ),
    ]
    coverage = m.ArtifactCoverage(
        summary=f"v1 replay envelope: {count} ordered events, ready result with output IDs {token_ids}",
        rows=0,
        events=count,
        tokens=len(token_ids),
        positions=sorted({int(event.payload.position) for event in token_events}),
        output_ids=token_ids,
        fields=["event_page", "ready_result", "ordered_sequence", "loss_summary", "synthetic_origin"],
    )
    return metadata, coverage, missing


def _parse_public_log(
    raw: bytes,
    original_sha256: str,
) -> tuple[m.ArtifactMetadata, m.ArtifactCoverage, list[m.MissingField]]:
    data = _decode_utf8_json(raw, "public_log")
    _require_keys(data, {"schema", "label", "provenance", "raw_text"}, label="public log")
    if data["schema"] != "qwen4_fast.log_excerpt.v1":
        _fail("invalid_artifact", "public log schema must be qwen4_fast.log_excerpt.v1")
    label = data["label"]
    if not isinstance(label, str) or not label or len(label) > 256 or any(ord(c) < 32 for c in label):
        _fail("invalid_artifact", "public log label must be a bounded printable string")
    prov = _require_keys(data["provenance"], {"live", "kind", "source_file", "source_sha256", "notes"}, label="public log provenance")
    if prov["live"] is not False or prov["kind"] != "offline-fixture":
        _fail("invalid_artifact", "public log provenance must be an offline non-live fixture")
    source_file = prov["source_file"]
    if (
        not isinstance(source_file, str)
        or not source_file
        or len(source_file) > 256
        or source_file.startswith(("/", "\\"))
        or ".." in source_file
        or "://" in source_file
        or "\x00" in source_file
    ):
        _fail("invalid_artifact", "public log source_file must be a bounded relative fixture name")
    parent_sha = prov["source_sha256"]
    if not isinstance(parent_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", parent_sha):
        _fail("invalid_artifact", "public log parent source_sha256 must be SHA-256")
    notes = prov["notes"]
    if not isinstance(notes, list) or not notes or len(notes) > 16 or not all(isinstance(n, str) and 0 < len(n) <= 512 for n in notes):
        _fail("invalid_artifact", "public log provenance notes are malformed")
    raw_text = data["raw_text"]
    if not isinstance(raw_text, str) or not raw_text or len(raw_text.encode("utf-8")) > 1_048_576:
        _fail("invalid_artifact", "public log raw_text must be bounded UTF-8 text")
    lines = raw_text.splitlines()
    if not (1 <= len(lines) <= MAX_PUBLIC_LOG_LINES):
        _fail("invalid_artifact", "public log raw_text must contain 1..256 request summary lines")
    rows: list[m.ArtifactLogRow] = []
    for index, line in enumerate(lines):
        match = _LOG_LINE_RE.fullmatch(line)
        if match is None:
            _fail("invalid_artifact", "public log line does not match the bounded [gen] summary grammar", details={"line": index})
        prompt_tokens = _plain_int(int(match.group(1)), "prompt", maximum=1_000_000)
        completion_tokens = _plain_int(int(match.group(2)), "comp", maximum=1_000_000)
        prefill_raw, decode_raw, accept_raw = match.group(3), match.group(4), match.group(5)
        prefill = _finite_number(float(prefill_raw), "prefill", positive=True)
        decode = _finite_number(float(decode_raw), "decode", positive=True)
        accept = _finite_number(float(accept_raw), "accept", positive=True)
        del prefill, decode, accept
        rows.append(
            m.ArtifactLogRow(
                line_index=index,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                prefill_tok_s=prefill_raw,
                decode_tok_s=decode_raw,
                accept=accept_raw,
                finish_reason=match.group(6),
            )
        )
    metadata = m.ArtifactMetadata(
        public_log=m.ArtifactPublicLog(
            schema_name="qwen4_fast.log_excerpt.v1",
            label=label,
            provenance_kind="offline-fixture",
            source_file=source_file,
            excerpt_sha256=original_sha256,
            parent_log_sha256=parent_sha,
            notes=list(notes),
            rows=rows,
        )
    )
    missing = [
        m.MissingField(
            field="token_timeline",
            reason="unavailable",
            scope="public_log",
            evidence="[gen] request summary lines only; no per-token timeline",
        ),
        m.MissingField(
            field="layer_timeline",
            reason="unavailable",
            scope="public_log",
            evidence="[gen] request summary lines only; no layer or device timeline",
        ),
        m.MissingField(
            field="prompt_and_response_text",
            reason="redacted",
            scope="public_log",
            evidence="public log excerpt contains request summaries only; no prompt or response text",
        ),
        m.MissingField(
            field="excerpt_byte_offsets",
            reason="unavailable",
            scope="public_log",
            evidence="fixture carries parent log digest and excerpt digest but no byte offsets into parent log",
        ),
    ]
    coverage = m.ArtifactCoverage(
        summary=f"Public serve-log excerpt: {len(rows)} request summaries only; parent log digest distinct from excerpt digest",
        rows=len(rows),
        events=0,
        tokens=0,
        positions=[],
        output_ids=[],
        fields=["request_summaries", "prefill_tok_s", "decode_tok_s", "accept", "finish_reason", "parent_log_digest"],
    )
    return metadata, coverage, missing


def _reject_unsupported_declaration(part: m.ArtifactPartInput, role: str, field: str) -> None:
    if getattr(part, field) is not None:
        _fail(
            "invalid_artifact",
            f"{role} payload does not support declared {field}",
            details={"role": role, "field": field},
        )


def _validate_json_part_declarations(part: m.ArtifactPartInput, role: str) -> None:
    if part.dtype is not None and part.dtype not in _JSON_PART_DTYPES:
        _fail(
            "invalid_artifact",
            f"{role} dtype declaration contradicts the JSON text payload",
            details={"role": role, "field": "dtype"},
        )
    for field in ("shape", "endian", "mapping", "position"):
        _reject_unsupported_declaration(part, role, field)


def _validate_manifest_contract(
    request: m.ArtifactImportRequest,
    by_role: dict[str, m.ArtifactPartInput],
    metadata: m.ArtifactMetadata,
) -> None:
    """Enforce manifest declarations against payload facts before storage."""
    allowed_sources = _ALLOWED_SOURCE_KINDS[request.format]
    if request.source.kind not in allowed_sources:
        _fail(
            "invalid_artifact",
            f"source kind {request.source.kind!r} contradicts {request.format} payload origin",
            details={"field": "source.kind"},
        )
    for role, part in by_role.items():
        if part.source is not None and part.source.kind != request.source.kind:
            _fail(
                "invalid_artifact",
                "part source kind contradicts the artifact source kind",
                details={"role": role, "field": "source"},
            )
    if request.format in ("q92.records.v1", "public_log.v1"):
        for role, part in by_role.items():
            _validate_json_part_declarations(part, role)
            _reject_unsupported_declaration(part, role, "history")
    elif request.format == "replay.v1":
        _validate_json_part_declarations(by_role["replay"], "replay")
        # Replay history is checked against result.input_ids in _parse_replay.
    elif request.format == "q4lg.v1":
        part = by_role["q4lg"]
        view = metadata.q4lg
        assert view is not None
        expected_shape = [view.rows, view.vocab_size]
        if part.shape is not None and part.shape != expected_shape:
            _fail(
                "invalid_artifact",
                "q4lg shape declaration contradicts the payload header",
                details={"role": "q4lg", "field": "shape"},
            )
        if part.dtype is not None and part.dtype != "float16":
            _fail(
                "invalid_artifact",
                "q4lg dtype declaration must be float16 for the payload",
                details={"role": "q4lg", "field": "dtype"},
            )
        if part.endian is not None and part.endian != "little":
            _fail(
                "invalid_artifact",
                "q4lg endian declaration must be little for the payload",
                details={"role": "q4lg", "field": "endian"},
            )
        for field in ("history", "position", "mapping"):
            _reject_unsupported_declaration(part, "q4lg", field)
    # q92.fp32_rows declarations (shape/dtype/endian/mapping/position) are
    # enforced directly in _parse_q92_fp32; optional bounded history is preserved.


def prepare_artifact_import(request: m.ArtifactImportRequest, limits: m.ServiceLimits) -> PreparedArtifact:
    spec = FORMAT_PARTS.get(request.format)
    if spec is None:
        _fail("unsupported_format", "unsupported import format", details={"format": request.format})
    if len(request.parts) > limits.max_import_parts:
        _fail(
            "too_many_parts",
            f"import manifest exceeds {limits.max_import_parts} parts",
            details={"parts": len(request.parts), "max_parts": limits.max_import_parts},
        )
    # Bound metadata separately before touching base64 payloads.
    metadata_dump = request.model_dump(mode="json")
    for part_dump in metadata_dump["parts"]:
        part_dump.pop("base64", None)
    metadata_size = len(canonical_json_bytes(metadata_dump))
    if metadata_size > limits.max_import_metadata_bytes:
        _fail(
            "metadata_too_large",
            f"import manifest metadata exceeds {limits.max_import_metadata_bytes} bytes",
            status=413,
            details={"metadata_bytes": metadata_size, "max_metadata_bytes": limits.max_import_metadata_bytes},
        )
    total_declared = sum(int(part.length) for part in request.parts)
    if total_declared > limits.max_import_decoded_bytes:
        _fail(
            "decoded_size_limit",
            f"decoded import bytes exceed {limits.max_import_decoded_bytes}",
            status=413,
            details={"declared_bytes": total_declared, "max_decoded_bytes": limits.max_import_decoded_bytes},
        )
    allowed_roles = set(spec["required"]) | set(spec["optional"])
    by_role = {part.role: part for part in request.parts}
    for role, part in by_role.items():
        if role not in allowed_roles:
            _fail("invalid_artifact", f"part role {role!r} is not valid for {request.format}", details={"role": role})
        expected_format = spec["required"].get(role) or spec["optional"].get(role)
        if part.format != expected_format:
            _fail(
                "format_mismatch",
                f"part role {role} requires format {expected_format}",
                details={"role": role, "format": part.format},
            )
    for role in spec["required"]:
        if role not in by_role:
            _fail("invalid_artifact", f"manifest is missing required role {role}", details={"role": role})
    if request.format == "q92.records.v1" and "prompt_sidecar" in by_role:
        pass  # sidecar is explicitly validated with records below

    decoded: dict[str, bytes] = {}
    parts_in_order: list[m.ArtifactPartInput] = []
    primary_role = spec["primary"]
    parts_in_order.append(by_role[primary_role])
    for role in spec["optional"]:
        if role in by_role:
            parts_in_order.append(by_role[role])
    for part in parts_in_order:
        if part.excerpt is not None:
            if int(part.excerpt.end_offset) - int(part.excerpt.start_offset) != int(part.length):
                _fail("invalid_artifact", "excerpt end-start must equal part length", details={"role": part.role})
        raw = _decode_part(part, limits.max_import_decoded_bytes)
        _reject_active_payload(raw, part.role)
        decoded[part.role] = raw

    manifest_sha256 = hashlib.sha256(
        canonical_json_bytes(request.model_dump(mode="json"))
    ).hexdigest()
    primary_part = by_role[primary_role]
    original_sha256 = primary_part.sha256

    if request.format == "q92.records.v1":
        metadata, coverage, missing = _parse_q92_records(
            decoded["records"], decoded.get("prompt_sidecar")
        )
    elif request.format == "q92.fp32_rows.v1":
        metadata, coverage, missing = _parse_q92_fp32(decoded["raw_fp32"], by_role["raw_fp32"])
    elif request.format == "q4lg.v1":
        metadata, coverage, missing = _parse_q4lg(decoded["q4lg"])
    elif request.format == "replay.v1":
        metadata, coverage, missing = _parse_replay(decoded["replay"], by_role["replay"])
    elif request.format == "public_log.v1":
        metadata, coverage, missing = _parse_public_log(decoded["public_log"], original_sha256)
    else:
        _fail("unsupported_format", "unsupported import format", details={"format": request.format})

    _validate_manifest_contract(request, by_role, metadata)

    prepared_parts: list[PreparedPart] = []
    total_bytes = 0
    for part in parts_in_order:
        content = decoded[part.role]
        total_bytes += len(content)
        summary = m.ArtifactPartSummary(
            role=part.role,
            format=part.format,
            length=str(len(content)),
            sha256=part.sha256,
            source=part.source,
            shape=part.shape,
            dtype=part.dtype,
            endian=part.endian,
            history=part.history,
            position=part.position,
            mapping=part.mapping,
            excerpt=part.excerpt,
        )
        prepared_parts.append(
            PreparedPart(
                role=part.role,
                part_format=part.format,
                length=len(content),
                sha256=part.sha256,
                content=content,
                summary=summary,
            )
        )
    if total_bytes > limits.max_import_decoded_bytes:
        _fail(
            "decoded_size_limit",
            f"decoded import bytes exceed {limits.max_import_decoded_bytes}",
            status=413,
            details={"decoded_bytes": total_bytes, "max_decoded_bytes": limits.max_import_decoded_bytes},
        )
    return PreparedArtifact(
        request_id=request.request_id,
        format=request.format,
        manifest_version=request.manifest_version,
        source=request.source,
        manifest_sha256=manifest_sha256,
        original_sha256=original_sha256,
        total_bytes=total_bytes,
        parts=tuple(prepared_parts),
        coverage=coverage,
        missing=tuple(missing),
        metadata=metadata,
    )


__all__ = [
    "FORMAT_PARTS",
    "PreparedArtifact",
    "PreparedPart",
    "SUPPORTED_IMPORT_FORMATS",
    "prepare_artifact_import",
]
