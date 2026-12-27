"""Helpers for Q4SM-158 recorded-evidence import tests (no raw research in Git)."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import httpx

from diagnostics import models as m
from diagnostics.tests.q166.support import post_json

REPO_ROOT = Path(__file__).resolve().parents[3]


def _default_research_root() -> Path:
    """Resolve the coordinator research checkout without embedding a home path."""
    override = os.environ.get("Q4SM_RESEARCH_ROOT")
    if override:
        return Path(override)
    try:
        common_dir = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if common_dir:
            return Path(common_dir).parent / ".research"
    except (OSError, subprocess.SubprocessError):
        pass
    return REPO_ROOT.parent / ".research"


RESEARCH_ROOT = _default_research_root()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def part(role: str, fmt: str, data: bytes, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "role": role,
        "format": fmt,
        "length": len(data),
        "sha256": sha256(data),
        "base64": base64.b64encode(data).decode("ascii"),
    }
    out.update(extra)
    return out


def manifest(
    fmt: str,
    parts: list[dict[str, Any]],
    *,
    request_id: str = "imp-1",
    source_kind: str = "measured",
    source_label: str | None = None,
) -> dict[str, Any]:
    source: dict[str, Any] = {"kind": source_kind}
    if source_label is not None:
        source["label"] = source_label
    return {
        "request_id": request_id,
        "manifest_version": "q4sm.import.v1",
        "format": fmt,
        "source": source,
        "parts": parts,
    }


def post_import(
    client: httpx.Client,
    fixture: Any,
    body: dict[str, Any],
    *,
    csrf: str | None = None,
    capability: str | None = None,
    origin: str | None = None,
) -> httpx.Response:
    headers = fixture.headers(capability=capability, **{"Origin": origin or fixture.origin})
    if csrf is not None:
        headers["X-Q4SM-CSRF"] = csrf
    return post_json(client, fixture.base_url + "/artifacts", body, headers=headers)


def public_log_bytes() -> bytes:
    text = (REPO_ROOT / "web/src/data/diagnosticsFixtures.ts").read_text(encoding="utf-8")
    raw_section = text.split('id: "log",')[1].split("raw: ", 1)[1]
    value = json.JSONDecoder().raw_decode(raw_section)[0]
    return value.encode("utf-8")


def tiny_q4lg_bytes() -> bytes:
    import struct

    return struct.pack("<4sIII6e", b"Q4LG", 2, 3, 16, 1, -0.0, 0.25, -1, 2, 3)


def synth_records(rows: int = 8, *, with_breakdown: bool = True) -> bytes:
    data_rows: list[dict[str, Any]] = []
    phases = ["cold", "gate", "warmup", "warmup", "measure", "measure", "measure", "measure"]
    for index in range(rows):
        mode = "A" if index in (0, 2, 4, 7) else "B"
        phase = phases[index % len(phases)]
        ids = [24, 220, 825] if mode == "A" else [26, 10255, 2721]
        row: dict[str, Any] = {
            "mode": mode,
            "phase": phase,
            "ids": ids,
            "outputs": 3,
            "inputs": 9,
            "ttft_ns": 1000,
            "decode_ns": 500,
            "wall_ns": 1500,
            "before": [1600, 6500, 0, 0, 1600, 6500, 0, 0],
            "after": [1600, 6500, 0, 0, 1600, 6500, 0, 0],
        }
        if phase == "measure":
            row["prefill_tps"] = 9.0
            row["decode_tps"] = 2.0
            if with_breakdown:
                row["breakdown"] = {
                    "prompt": {
                        "steps": [
                            {
                                "host_ns": {"q8": 600},
                                "device_overlay_ns": {"r0_projection": 100},
                                "counters": {"kernels": 1},
                            }
                        ],
                        "other_host_ns": 400,
                    },
                    "decode": {
                        "steps": [
                            {
                                "host_ns": {"q8": 200},
                                "device_overlay_ns": {"r0_projection": 50},
                                "counters": {"kernels": 1},
                            },
                            {
                                "host_ns": {"q8": 200},
                                "device_overlay_ns": {"r0_projection": 50},
                                "counters": {"kernels": 1},
                            },
                        ],
                        "other_host_ns": 100,
                    },
                }
        data_rows.append(row)
    return json.dumps(
        {
            "n": "9",
            "order": "ABBA",
            "process_ns": 100000,
            "model_ns": 100,
            "init_ns": 100,
            "cold_first_ns": 500,
            "cold_wall_ns": 1000,
            "rows": data_rows,
            "kind": "diag",
        },
        separators=(",", ":"),
    ).encode("utf-8")


def synth_prompts() -> bytes:
    return json.dumps(
        {
            "serial9": {
                "ids": [24, 220, 825],
                "prompt": "200000,24309,220,837,34,13,49542,24,49652",
                "hashes": ["a" * 64, "b" * 64, "c" * 64],
            },
            "batch9": {
                "ids": [26, 10255, 2721],
                "prompt": "200000,24309,220,837,34,13,49542,24,49652",
                "hashes": ["d" * 64, "e" * 64, "f" * 64],
            },
        },
        separators=(",", ":"),
    ).encode("utf-8")


def synth_fp32(rows: int = 4, width: int = 8) -> bytes:
    import struct

    out = bytearray()
    for r in range(rows):
        for c in range(width):
            out += struct.pack("<f", float(r * width + c) * 0.5)
    return bytes(out)


def synth_replay_bytes() -> bytes:
    run_id = "run_000000000001"
    request_id = "replay-unit-1"
    events = []
    observed = ["1", "2", "3", "4", "5"]
    seq = 1

    def event(kind: str, payload: Any, **extra: Any) -> dict[str, Any]:
        nonlocal seq
        base = {
            "run_id": run_id,
            "request_id": request_id,
            "seq": str(seq),
            "producer": "simulator",
            "producer_seq": str(seq),
            "step": 0,
            "phase": extra.pop("phase", "run"),
            "observed_ns": observed[seq - 1],
            "missing": [],
            "kind": kind,
            "payload": payload,
        }
        base.update(extra)
        seq += 1
        return base

    events.append(
        event(
            "state",
            {"state": "accepted", "previous_state": None, "reason": "run_start", "terminal": False},
        )
    )
    events.append(
        event(
            "state",
            {"state": "running", "previous_state": "accepted", "reason": "started", "terminal": False},
        )
    )
    events.append(
        event(
            "token",
            {"token_id": 201, "output_index": 0, "position": 3},
            phase="prefill",
            position=3,
            position_count=5,
            token_id=201,
            producer="iq_stdio",
        )
    )
    events.append(
        event(
            "token",
            {"token_id": 202, "output_index": 1, "position": 4},
            phase="decode",
            step=1,
            position=4,
            position_count=5,
            token_id=202,
            producer="iq_stdio",
        )
    )
    events.append(
        event(
            "state",
            {"state": "succeeded", "previous_state": "running", "reason": "child_done", "terminal": True},
            phase="terminal",
            producer="iq_stdio",
        )
    )
    loss = m.LossSummary().model_dump(mode="json")
    coverage = {
        "layers": [],
        "positions": [0, 1, 2, 3, 4],
        "expected_output_count": 2,
        "cpu_spans": 0,
        "copies": 0,
        "fixture_event_count": 0,
        "kernel_timing": {
            "available": False,
            "reason": "unsupported",
            "note": "Offline simulator marks kernel timing unavailable; no kernel events, durations or speed values are invented.",
        },
    }
    result = {
        "status": "ready",
        "result": {
            "run_id": run_id,
            "request_id": request_id,
            "state": "succeeded",
            "synthetic": True,
            "evidence_source": "simulated",
            "input_ids": [101, 102, 103],
            "output_ids": [201, 202],
            "tokens": [
                {"position": 3, "token_id": 201, "output_index": 0, "event_seq": "3"},
                {"position": 4, "token_id": 202, "output_index": 1, "event_seq": "4"},
            ],
            "terminal_event_seq": "5",
            "event_count": 5,
            "final_cursor": "5",
            "coverage": coverage,
            "loss": loss,
        },
    }
    page = {
        "run_id": run_id,
        "items": events,
        "scanned_through": "5",
        "low_seq": "1",
        "high_seq": "5",
        "dropped": loss,
        "complete": True,
        "next_cursor": "5",
    }
    return json.dumps({"events": page, "result": result}, sort_keys=True, separators=(",", ":")).encode("utf-8")


PINNED = {
    "records": {
        "path": RESEARCH_ROOT
        / "muse-glimmer-92-bottlenecks/control/raw/root/run/9-diag/records.json",
        "sha256": "9f64a4d2d0fa241fe27606d872c2fa90e41011319c904ae45191c2914071db50",
        "length": 8819,
    },
    "sidecar": {
        "path": RESEARCH_ROOT / "muse-glimmer-92-bottlenecks/handoff/scripts/fixtures.json",
        "sha256": "6d15319f14cbd0b3ca18c88d9d2cfc1adf971c06fd07f55a7ea53dac19b2276a",
    },
    "attn_norm": {
        "path": RESEARCH_ROOT / "muse-glimmer-92-prefill/control9/attn_norm-0",
        "sha256": "a1386f080d5f8ef6efb9bea95b55092a87f51ba12ed7c2023b5eec5ca5cc222e",
        "length": 292864,
        "row8_sha256": "8d1074d1cebaf5456bd2a7d07e1d7fdc696d8274918be9912c9a1b7f5d2af457",
        "row8_offset": 212992,
        "row8_length": 26624,
        "row8_first16": "b5984abfa8f5b03e3ad786bfeee959bf",
        "row8_last16": "e3ae7b3fb11780befea3a1be07c852bc",
    },
    "tiny_q4lg": {
        "sha256": "670d7f7370805cf52b47f745c277833c42f51850db6c9831e0249114fa6e462c",
    },
    "public_log": {
        "sha256": "f63f8238bda9cfd96bb39661ce55759f92786696ce9ac5fa15778ea921d8e264",
        "length": 985,
    },
    "replay": {
        "path": RESEARCH_ROOT / "web-debug-ui/architecture/post53/evidence/replay.json",
        "sha256": "ac046be47e685e4f5ee5264562635f360c380d29176373a5ba6c5902de8d9534",
        "length": 3638,
    },
}


def pinned_bytes(name: str) -> bytes:
    info = PINNED[name]
    if name == "tiny_q4lg":
        data = tiny_q4lg_bytes()
    elif name == "public_log":
        data = public_log_bytes()
    else:
        path = info["path"]
        if not Path(path).is_file():
            raise AssertionError(f"pinned research fixture missing at {path}")
        data = Path(path).read_bytes()
    if len(data) != info.get("length", len(data)):
        raise AssertionError(f"pinned fixture length mismatch for {name}: {len(data)}")
    if sha256(data) != info["sha256"]:
        raise AssertionError(f"pinned fixture digest mismatch for {name}: {sha256(data)}")
    return data
