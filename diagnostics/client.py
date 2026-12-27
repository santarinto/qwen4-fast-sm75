"""Shared strict loopback HTTP client used by the CLI and stdio MCP server.

No caller-supplied destination, proxy environment, redirect, URL credentials or
independent storage is accepted.  Both adapters load the private runtime state
(capability + loopback endpoint) from the runtime directory.
"""
from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, TypeAdapter, ValidationError

from . import models as m
from .errors import ServiceError
from .jsonutil import canonical_json_bytes, canonical_json_dumps, strict_json_loads
from .registry import OPERATION_BY_NAME, Operation, capabilities as build_capabilities


def default_runtime_dir() -> Path:
    env = os.environ.get("Q4SM_DIAG_RUNTIME_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent / ".q4sm-local" / "diagnostics"


def _requires_private_mode(path: Path) -> None:
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode & 0o077:
        raise ServiceError(
            503,
            "insecure_runtime_permissions",
            f"{path.name} must not be readable by group or others (mode 0600)",
        )


@dataclass(frozen=True)
class LocalRuntime:
    runtime_dir: Path
    host: str
    port: int
    base_url: str
    lab_url: str
    capability: str
    schema_digest: str | None
    chat_token: str | None = None
    chat_binding: dict[str, Any] | None = None


def load_runtime(runtime_dir: Path | None = None) -> LocalRuntime:
    directory = Path(runtime_dir) if runtime_dir is not None else default_runtime_dir()
    endpoint_path = directory / "endpoint.json"
    capability_path = directory / "operator-capability"
    chat_token_path = directory / "chat-token"
    if not endpoint_path.is_file() or not capability_path.is_file():
        raise ServiceError(
            503,
            "service_unavailable",
            "diagnostics service is not running or runtime state is absent",
        )
    try:
        if stat.S_IMODE(directory.stat().st_mode) & 0o077:
            raise ServiceError(
                503,
                "insecure_runtime_permissions",
                "runtime directory must be mode 0700",
            )
        _requires_private_mode(endpoint_path)
        _requires_private_mode(capability_path)
        data = strict_json_loads(endpoint_path.read_text(encoding="utf-8"))
        capability = capability_path.read_text(encoding="utf-8").strip()
        chat_token = None
        if chat_token_path.is_file():
            _requires_private_mode(chat_token_path)
            chat_token = chat_token_path.read_text(encoding="utf-8").strip() or None
    except ServiceError:
        raise
    except Exception as exc:
        raise ServiceError(503, "service_unavailable", f"runtime state is unreadable: {type(exc).__name__}") from exc
    if not isinstance(data, dict):
        raise ServiceError(503, "service_unavailable", "runtime endpoint state is invalid")
    host = data.get("host")
    port = data.get("port")
    base_url = data.get("base_url")
    lab_url = data.get("lab_url")
    if host != "127.0.0.1" or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ServiceError(503, "service_unavailable", "runtime endpoint is not a valid loopback address")
    expected_base = f"http://127.0.0.1:{port}/diag/v1"
    expected_lab = f"http://127.0.0.1:{port}/lab"
    if base_url != expected_base or lab_url != expected_lab:
        raise ServiceError(503, "service_unavailable", "runtime endpoint does not match fixed loopback origin")
    if not capability or len(capability) < 24:
        raise ServiceError(503, "service_unavailable", "runtime operator capability is missing")
    return LocalRuntime(
        runtime_dir=directory,
        host=host,
        port=port,
        base_url=base_url,
        lab_url=lab_url,
        capability=capability,
        schema_digest=data.get("schema_digest") if isinstance(data.get("schema_digest"), str) else None,
        chat_token=chat_token,
        chat_binding=data.get("chat_binding") if isinstance(data.get("chat_binding"), dict) else None,
    )


def _http_path_and_body(op: Operation, args: m.StrictModel) -> tuple[str, dict[str, Any] | None, dict[str, Any]]:
    raw = args.model_dump(mode="json")
    path = op.path
    for param in op.path_params:
        value = raw[param]
        path = path.replace("{" + param + "}", str(value))
    query: dict[str, Any] = {}
    for param in op.query_params:
        value = raw.get(param)
        if value is not None:
            query[param] = value
    body: dict[str, Any] | None = None
    if op.method == "POST":
        if op.http_body_model is not None:
            body_fields = set(op.http_body_model.model_fields.keys())
            body = {k: raw[k] for k in body_fields}
        else:
            body = raw
    return path, body, query


class DiagnosticsClient:
    def __init__(self, runtime_dir: Path | None = None, timeout: float = 12.0):
        self.runtime_dir = runtime_dir
        self.timeout = timeout

    def _request(self, op: Operation, args: m.StrictModel) -> Any:
        runtime = load_runtime(self.runtime_dir)
        path, body, query = _http_path_and_body(op, args)
        url = runtime.base_url + path
        headers = {"X-Q4SM-Diag-Capability": runtime.capability}
        if op.name == "chat_start" and runtime.chat_token:
            headers["X-Q4SM-Chat-Authorization"] = f"Bearer {runtime.chat_token}"
        content: bytes | None = None
        if op.method == "POST":
            headers["Content-Type"] = "application/json"
            content = canonical_json_bytes(body if body is not None else {})
        try:
            with httpx.Client(
                trust_env=False,
                follow_redirects=False,
                timeout=self.timeout,
                headers={"Accept": "application/json"},
            ) as client:
                response = client.request(op.method, url, params=query, content=content, headers=headers)
        except httpx.HTTPError as exc:
            raise ServiceError(
                503,
                "service_unavailable",
                "diagnostics service at the fixed loopback endpoint is unavailable",
                details={"transport": type(exc).__name__},
            ) from exc
        if response.status_code in (301, 302, 303, 307, 308):
            raise ServiceError(502, "redirect_denied", "diagnostics service returned an unexpected redirect")
        if response.status_code >= 400:
            try:
                payload = strict_json_loads(response.content)
                error_model = m.ErrorResponse.model_validate(payload)
                err = error_model.error
            except Exception as exc:
                raise ServiceError(
                    502,
                    "invalid_service_error",
                    f"diagnostics service returned HTTP {response.status_code} without a typed error",
                ) from exc
            raise ServiceError(status=response.status_code, code=err.code, message=err.message, request_id=err.request_id, details=dict(err.details))
        if response.status_code != op.success_status:
            raise ServiceError(
                502,
                "unexpected_status",
                f"diagnostics service returned HTTP {response.status_code}; expected {op.success_status}",
            )
        try:
            payload = strict_json_loads(response.content)
            adapter = TypeAdapter(op.output_type)
            return adapter.validate_python(payload)
        except (ValidationError, ValueError) as exc:
            raise ServiceError(
                502,
                "invalid_service_response",
                "diagnostics service response did not match the registry output schema",
            ) from exc

    def call(self, name: str, args: dict[str, Any] | None = None) -> BaseModel:
        op = OPERATION_BY_NAME.get(name)
        if op is None:
            raise ServiceError(400, "unknown_operation", f"unknown diagnostics operation: {name}")
        try:
            validated = op.input_model.model_validate(args or {})
        except ValidationError as exc:
            fields = sorted({str(e.get("loc", ["?"])[0]) for e in exc.errors()})
            rid = args.get("request_id") if isinstance(args, dict) and isinstance(args.get("request_id"), str) else None
            if rid is not None and not (1 <= len(rid) <= 128):
                rid = None
            raise ServiceError(
                400,
                "invalid_arguments",
                "arguments do not match the strict operation schema: " + ", ".join(fields),
                request_id=rid,
                details={"fields": ",".join(fields)},
            ) from exc
        return self._request(op, validated)

    # Convenience wrappers.
    def capabilities(self) -> m.Capabilities:
        return self.call("capabilities", {})

    def runs_list(self, **kwargs: Any) -> m.RunPage:
        return self.call("runs_list", kwargs)

    def run_start(self, request: dict[str, Any]) -> m.RunRef:
        return self.call("run_start", request)

    def run_status(self, run_id: str) -> m.RunSnapshot:
        return self.call("run_status", {"run_id": run_id})

    def run_cancel(self, run_id: str, request_id: str) -> m.RunSnapshot:
        return self.call("run_cancel", {"run_id": run_id, "request_id": request_id})

    def events_read(self, run_id: str, **kwargs: Any) -> m.EventPage:
        return self.call("events_read", {"run_id": run_id, **kwargs})

    def result_read(self, run_id: str) -> Any:
        return self.call("result_read", {"run_id": run_id})

    def chat_arm(self, request: dict[str, Any]) -> m.ChatArmResponse:
        return self.call("chat_arm", request)

    def chat_start(self, request: dict[str, Any]) -> m.ChatStartResponse:
        return self.call("chat_start", request)

    def chat_read(self, run_id: str, **kwargs: Any) -> m.ChatRunReadResponse:
        return self.call("chat_read", {"run_id": run_id, **kwargs})

    def artifact_import(self, request: dict[str, Any]) -> m.ArtifactRecord:
        return self.call("artifact_import", request)

    def artifacts_list(self, **kwargs: Any) -> m.ArtifactPage:
        return self.call("artifacts_list", kwargs)

    def artifact_read(self, artifact_id: str, **kwargs: Any) -> m.ArtifactReadResponse:
        return self.call("artifact_read", {"artifact_id": artifact_id, **kwargs})


def capability_without_service(runtime_dir: Path | None = None) -> m.Capabilities:
    """Static registry capabilities helper for offline contract inspection only."""
    return build_capabilities()
