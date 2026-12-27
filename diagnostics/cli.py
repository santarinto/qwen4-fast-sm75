"""Strict typed CLI for diagnostics v1; calls the same loopback service as UI/MCP."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from . import models as m
from .chat import chat_payload_sha256
from .client import DiagnosticsClient
from .errors import ServiceError
from .jsonutil import StrictJsonError, canonical_json_dumps, strict_json_loads
from .models import RequestId


def _emit(value: Any) -> None:
    if hasattr(value, "model_dump"):
        payload = value.model_dump(mode="json")
    else:
        payload = value
    sys.stdout.write(canonical_json_dumps(payload) + "\n")
    sys.stdout.flush()


def _limits_from_args(args: argparse.Namespace) -> dict[str, Any]:
    limits: dict[str, Any] = {}
    mapping = {
        "deadline_ms": "deadline_ms",
        "cleanup_grace_ms": "cleanup_grace_ms",
        "journal_event_limit": "journal_event_limit",
        "max_event_bytes": "max_event_bytes",
        "producer_queue_capacity": "producer_queue_capacity",
        "subscriber_queue_records": "subscriber_queue_records",
        "subscriber_stall_timeout_ms": "subscriber_stall_timeout_ms",
    }
    for attr, key in mapping.items():
        value = getattr(args, attr, None)
        if value is not None:
            limits[key] = value
    return limits


def _chat_payload_from_args(args: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": getattr(args, "model", m.CHAT_MODEL_ID),
        "messages": [{"role": "user", "content": args.text}],
        "stream": True,
    }
    if getattr(args, "max_tokens", None) is not None:
        payload["max_tokens"] = args.max_tokens
    if getattr(args, "reasoning_effort", None) is not None:
        payload["reasoning_effort"] = args.reasoning_effort
    if getattr(args, "include_usage", False):
        payload["stream_options"] = {"include_usage": True}
    return payload


def _add_chat_payload_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=m.CHAT_MODEL_ID)
    parser.add_argument("--text", default="Hello from Q4SM-166 CLI")
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--include-usage", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="diagnostics-cli", description="qwen4 diagnostics v1 typed CLI")
    parser.add_argument("--runtime-dir", default=None, help="private service runtime directory (not a network destination)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("capabilities", help="read capabilities")

    p_runs = sub.add_parser("runs", help="list retained runs")
    p_runs.add_argument("--source", choices=["simulated", "engine"], default=None)
    p_runs.add_argument("--state", choices=["accepted", "running", "succeeded", "failed", "timed_out", "cancelling", "cancelled", "interrupted"], default=None)
    p_runs.add_argument("--cursor", default="0")
    p_runs.add_argument("--limit", type=int, default=20)

    p_start = sub.add_parser("start", help="start one explicit simulated or test fake IQ stdio run")
    p_start.add_argument("--request-id", required=True)
    p_start.add_argument("--preset", choices=["sim_two_token_v1", "raw_ids_v1"], default=None)
    p_start.add_argument("--source-kind", choices=["simulated", "engine"], default="simulated")
    p_start.add_argument("--engine", choices=["iq_stdio"], default="iq_stdio")
    p_start.add_argument("--input-ids", default=None, help="raw validated vocabulary IDs, comma-separated (engine iq_stdio only)")
    p_start.add_argument("--max-new-tokens", type=int, default=None, help="1..8 generated raw IDs (engine iq_stdio only)")
    p_start.add_argument("--deadline-ms", type=int, default=None)
    p_start.add_argument("--cleanup-grace-ms", type=int, default=None)
    p_start.add_argument("--journal-event-limit", type=int, default=None)
    p_start.add_argument("--max-event-bytes", type=int, default=None)
    p_start.add_argument("--producer-queue-capacity", type=int, default=None)
    p_start.add_argument("--subscriber-queue-records", type=int, default=None)
    p_start.add_argument("--subscriber-stall-timeout-ms", type=int, default=None)

    p_status = sub.add_parser("status", help="read run status")
    p_status.add_argument("run_id")

    p_cancel = sub.add_parser("cancel", help="cancel a run")
    p_cancel.add_argument("run_id")
    p_cancel.add_argument("--request-id", required=True)

    p_events = sub.add_parser("events", help="read an exclusive event cursor page; --watch loops events_read")
    p_events.add_argument("run_id")
    p_events.add_argument("--after", default="0")
    p_events.add_argument("--limit", type=int, default=64)
    p_events.add_argument("--wait-ms", type=int, default=0)
    p_events.add_argument("--phase", choices=["run", "prefill", "decode", "terminal"], default=None)
    p_events.add_argument("--position", type=int, default=None)
    p_events.add_argument("--layer", type=int, default=None)
    p_events.add_argument("--rank", type=int, default=None)
    p_events.add_argument("--kind", default=None)
    p_events.add_argument("--watch", action="store_true", help="loop events_read until terminal complete")

    p_result = sub.add_parser("result", help="read terminal result or not_ready")
    p_result.add_argument("run_id")

    p_chat_arm = sub.add_parser("chat-arm", help="request one short-lived one-use chat arm")
    p_chat_arm.add_argument("--request-id", required=True)
    p_chat_arm.add_argument("--profile-id", default=m.CHAT_PROFILE_ID)
    p_chat_arm.add_argument("--profile-generation", default=m.CHAT_PROFILE_GENERATION)
    p_chat_arm.add_argument("--capture-preset", default=m.CHAT_CAPTURE_PRESET)
    p_chat_arm.add_argument("--payload-sha256", default=None)
    _add_chat_payload_arguments(p_chat_arm)

    p_chat_start = sub.add_parser("chat-start", help="start one bound chat run (requires chat credential)")
    p_chat_start.add_argument("--request-id", required=True)
    p_chat_start.add_argument("--arm-handle", required=True)
    _add_chat_payload_arguments(p_chat_start)

    p_chat_read = sub.add_parser("chat-read", help="read principal-scoped chat binding and reply deltas")
    p_chat_read.add_argument("run_id")
    p_chat_read.add_argument("--after", default="0")
    p_chat_read.add_argument("--limit", type=int, default=64)

    p_artifact_import = sub.add_parser("artifact-import", help="import one bounded recorded-evidence manifest")
    p_artifact_import.add_argument("--manifest", required=True, help="local JSON manifest path (bytes are read by this client only)")

    p_artifacts_list = sub.add_parser("artifacts-list", help="list principal-scoped imported artifacts")
    p_artifacts_list.add_argument("--format", choices=["q92.records.v1", "q92.fp32_rows.v1", "q4lg.v1", "replay.v1", "public_log.v1"], default=None)
    p_artifacts_list.add_argument("--cursor", default="0")
    p_artifacts_list.add_argument("--limit", type=int, default=20)

    p_artifact_read = sub.add_parser("artifact-read", help="read artifact metadata and optional bounded byte range")
    p_artifact_read.add_argument("artifact_id")
    p_artifact_read.add_argument("--part", default=None)
    p_artifact_read.add_argument("--offset", default="0")
    p_artifact_read.add_argument("--length", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    client = DiagnosticsClient(Path(args.runtime_dir) if args.runtime_dir else None)
    try:
        if args.command == "capabilities":
            _emit(client.capabilities())
        elif args.command == "runs":
            payload: dict[str, Any] = {"cursor": args.cursor, "limit": args.limit}
            if args.source is not None:
                payload["source"] = args.source
            if args.state is not None:
                payload["state"] = args.state
            _emit(client.call("runs_list", payload))
        elif args.command == "start":
            if args.source_kind == "engine":
                source: dict[str, Any] = {"kind": "engine", "engine": args.engine}
                if args.input_ids is not None:
                    raw_ids = args.input_ids.split(",")
                    if not raw_ids or any(not item.isdigit() for item in raw_ids):
                        raise ServiceError(
                            400,
                            "invalid_arguments",
                            "--input-ids must be comma-separated non-negative decimal integers",
                            request_id=args.request_id,
                            details={"field": "input_ids"},
                        )
                    source["input_ids"] = [int(item) for item in raw_ids]
                if args.max_new_tokens is not None:
                    source["max_new_tokens"] = args.max_new_tokens
                preset = args.preset or "raw_ids_v1"
            else:
                source = {"kind": "simulated", "adapter": "simulator", "version": "1.0.0"}
                preset = args.preset or "sim_two_token_v1"
            request: dict[str, Any] = {
                "request_id": args.request_id,
                "source": source,
                "preset": preset,
            }
            limits = _limits_from_args(args)
            if limits:
                request["limits"] = limits
            _emit(client.call("run_start", request))
        elif args.command == "status":
            _emit(client.run_status(args.run_id))
        elif args.command == "cancel":
            _emit(client.run_cancel(args.run_id, args.request_id))
        elif args.command == "events":
            read_args: dict[str, Any] = {
                "after": args.after,
                "limit": args.limit,
                "wait_ms": args.wait_ms,
            }
            for key in ("phase", "position", "layer", "rank", "kind"):
                value = getattr(args, key)
                if value is not None:
                    read_args[key] = value
            if not args.watch:
                _emit(client.events_read(args.run_id, **read_args))
            else:
                cursor = args.after
                while True:
                    read_args["after"] = cursor
                    page = client.events_read(args.run_id, **read_args)
                    _emit(page)
                    if page.complete:
                        break
                    if page.next_cursor == cursor and args.wait_ms == 0:
                        # Avoid a busy loop if caller chose no wait; one page is a valid snapshot.
                        break
                    cursor = page.next_cursor
        elif args.command == "result":
            _emit(client.result_read(args.run_id))
        elif args.command == "chat-arm":
            payload_sha = args.payload_sha256
            if payload_sha is None:
                payload_sha = chat_payload_sha256(m.ChatPayload.model_validate(_chat_payload_from_args(args)))
            _emit(
                client.chat_arm(
                    {
                        "request_id": args.request_id,
                        "profile_id": args.profile_id,
                        "profile_generation": args.profile_generation,
                        "capture_preset": args.capture_preset,
                        "payload_sha256": payload_sha,
                    }
                )
            )
        elif args.command == "chat-start":
            payload = _chat_payload_from_args(args)
            _emit(client.chat_start({**payload, "request_id": args.request_id, "arm_handle": args.arm_handle}))
        elif args.command == "chat-read":
            _emit(client.chat_read(args.run_id, after=args.after, limit=args.limit))
        elif args.command == "artifact-import":
            try:
                raw_manifest = Path(args.manifest).read_bytes()
                manifest = strict_json_loads(raw_manifest)
            except StrictJsonError as exc:
                raise ServiceError(400, "invalid_json", f"manifest JSON parse failed: {exc}") from exc
            except OSError as exc:
                raise ServiceError(400, "invalid_arguments", f"manifest file could not be read: {type(exc).__name__}") from exc
            _emit(client.artifact_import(manifest))
        elif args.command == "artifacts-list":
            payload: dict[str, Any] = {"cursor": args.cursor, "limit": args.limit}
            if args.format is not None:
                payload["format"] = args.format
            _emit(client.artifacts_list(**payload))
        elif args.command == "artifact-read":
            kwargs: dict[str, Any] = {"offset": args.offset}
            if args.part is not None:
                kwargs["part"] = args.part
            if args.length is not None:
                kwargs["length"] = args.length
            _emit(client.artifact_read(args.artifact_id, **kwargs))
        else:
            parser.error("unknown command")
        return 0
    except ServiceError as exc:
        sys.stderr.write(canonical_json_dumps(exc.error_response_dict()) + "\n")
        sys.stderr.flush()
        return 1
    except Exception as exc:
        err = ServiceError(500, "cli_error", f"CLI failed safely: {type(exc).__name__}")
        sys.stderr.write(canonical_json_dumps(err.error_response_dict()) + "\n")
        sys.stderr.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
