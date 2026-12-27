"""Single operation registry for HTTP, CLI, stdio MCP and React bindings.

Run `python -m diagnostics.registry --write` after changing models or routes.
The generated files are checked by diagnostics/tests/slice/test_registry.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args, get_origin

from pydantic import BaseModel, TypeAdapter

from . import BASE_COMMIT, SCHEMA_VERSION, SERVICE_VERSION, SLICE_ID
from . import models as m
from .jsonutil import canonical_json_bytes, canonical_json_dumps


@dataclass(frozen=True)
class Operation:
    name: str
    method: str
    path: str
    input_model: type[BaseModel]
    output_type: Any
    role: str = "operator"
    stream: bool = False
    available: bool = True
    unavailable_reason: str | None = None
    description: str = ""
    http_body_model: type[BaseModel] | None = None
    path_params: tuple[str, ...] = ()
    query_params: tuple[str, ...] = ()
    success_status: int = 200
    output_name: str | None = None

    @property
    def response_name(self) -> str:
        if self.output_name:
            return self.output_name
        if isinstance(self.output_type, type) and issubclass(self.output_type, BaseModel):
            return self.output_type.__name__
        return f"{self.name}_response"

    @property
    def mcp_name(self) -> str:
        return f"diag_v1_{self.name}"

    def input_schema(self) -> dict[str, Any]:
        return _clean_schema(self.input_model.model_json_schema())

    def output_schema(self) -> dict[str, Any]:
        schema = _clean_schema(_output_adapter(self.output_type).json_schema())
        schema["title"] = self.response_name
        return schema


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    schema = json.loads(json.dumps(schema))
    schema.pop("$schema", None)
    return schema


def _output_adapter(output_type: Any) -> TypeAdapter[Any]:
    return TypeAdapter(output_type)


OPERATIONS: tuple[Operation, ...] = (
    Operation(
        name="capabilities",
        method="GET",
        path="/capabilities",
        input_model=m.EmptyRequest,
        output_type=m.Capabilities,
        description=(
            "Read diagnostics v1 capabilities: schema digest, build, limits, "
            "adapters, operations, fixture and clock descriptors."
        ),
    ),
    Operation(
        name="runs_list",
        method="GET",
        path="/runs",
        input_model=m.RunsListRequest,
        output_type=m.RunPage,
        query_params=("source", "state", "cursor", "limit"),
        description="List retained runs, optionally filtered by source or state.",
    ),
    Operation(
        name="run_start",
        method="POST",
        path="/runs",
        input_model=m.RunStartRequest,
        output_type=m.RunRef,
        success_status=202,
        description=(
            "Start one explicit offline run. The simulator preset is built in; "
            "the IQ stdio adapter is default-disabled and admits only a fixed "
            "offline CPU fake child when explicitly enabled by a test-only "
            "launcher flag; no model, GPU or real engine is launched."
        ),
    ),
    Operation(
        name="run_status",
        method="GET",
        path="/runs/{run_id}",
        input_model=m.RunStatusRequest,
        output_type=m.RunSnapshot,
        path_params=("run_id",),
        description="Read one run snapshot including coverage, cursors and loss counters.",
    ),
    Operation(
        name="run_cancel",
        method="POST",
        path="/runs/{run_id}/cancel",
        input_model=m.RunCancelRequest,
        output_type=m.RunSnapshot,
        http_body_model=m.CancelRequestBody,
        path_params=("run_id",),
        description=(
            "Request cancellation of an accepted/running run; a late or "
            "repeated cancel returns the existing terminal snapshot."
        ),
    ),
    Operation(
        name="events_read",
        method="GET",
        path="/runs/{run_id}/events",
        input_model=m.EventsReadRequest,
        output_type=m.EventPage,
        stream=True,
        path_params=("run_id",),
        query_params=("after", "limit", "wait_ms", "phase", "position", "layer", "rank", "kind"),
        description=(
            "Read an exclusive cursor page of run events. Cursor advances over "
            "filtered records; stale retention returns stale_cursor with recovery cursor."
        ),
    ),
    Operation(
        name="result_read",
        method="GET",
        path="/runs/{run_id}/result",
        input_model=m.ResultReadRequest,
        output_type=m.ResultResponse,
        output_name="ResultResponse",
        path_params=("run_id",),
        description="Read the terminal result or an explicit not_ready response.",
    ),
    Operation(
        name="chat_arm",
        method="POST",
        path="/chat/arms",
        input_model=m.ChatArmRequest,
        output_type=m.ChatArmResponse,
        success_status=200,
        description=(
            "Request a short-lived one-use opaque arm for one exact attempt, "
            "payload digest, configured fixture profile generation and capture preset. "
            "No prompt, spawn or reservation occurs."
        ),
    ),
    Operation(
        name="chat_start",
        method="POST",
        path="/chat/runs",
        input_model=m.ChatStartRequest,
        output_type=m.ChatStartResponse,
        success_status=202,
        description=(
            "Shared typed chat invocation command. Validates the arm and binds one "
            "run, chat completion ID and worker invocation before starting the fixed "
            "offline CPU fixture child."
        ),
    ),
    Operation(
        name="chat_read",
        method="GET",
        path="/chat/runs/{run_id}",
        input_model=m.ChatRunReadRequest,
        output_type=m.ChatRunReadResponse,
        path_params=("run_id",),
        query_params=("after", "limit"),
        description=(
            "Read the principal-scoped chat binding, assistant delivery status, "
            "finish reason and bounded reply delta replay by cursor."
        ),
    ),
    Operation(
        name="artifact_import",
        method="POST",
        path="/artifacts",
        input_model=m.ArtifactImportRequest,
        output_type=m.ArtifactRecord,
        success_status=201,
        description=(
            "Import one bounded recorded-evidence manifest into a distinct immutable "
            "artifact namespace with original SHA-256 verification, typed metadata "
            "and private principal-scoped retention. No live run is created."
        ),
    ),
    Operation(
        name="artifacts_list",
        method="GET",
        path="/artifacts",
        input_model=m.ArtifactsListRequest,
        output_type=m.ArtifactPage,
        query_params=("format", "cursor", "limit"),
        description=(
            "List principal-scoped imported evidence artifacts with source digest, "
            "format, coverage and explicit missing evidence."
        ),
    ),
    Operation(
        name="artifact_read",
        method="GET",
        path="/artifacts/{artifact_id}",
        input_model=m.ArtifactReadRequest,
        output_type=m.ArtifactReadResponse,
        path_params=("artifact_id",),
        query_params=("part", "offset", "length"),
        description=(
            "Read imported artifact metadata and optionally one bounded 32 KiB "
            "base64 byte range with exact offset, length, total and original digest."
        ),
    ),
)

OPERATION_BY_NAME = {op.name: op for op in OPERATIONS}
OPERATION_BY_MCP_NAME = {op.mcp_name: op for op in OPERATIONS}


def _all_models() -> list[type[BaseModel]]:
    return [
        value
        for value in vars(m).values()
        if isinstance(value, type) and issubclass(value, BaseModel) and value is not BaseModel
    ]


def collect_defs() -> dict[str, Any]:
    defs: dict[str, Any] = {}
    for op in OPERATIONS:
        for schema in (op.input_schema(), op.output_schema()):
            for name, value in schema.get("$defs", {}).items():
                defs.setdefault(name, value)
    # Also include simple non-operation error and session shapes in generated bindings/OpenAPI.
    for model in _all_models():
        schema = _clean_schema(model.model_json_schema())
        for name, value in schema.get("$defs", {}).items():
            defs.setdefault(name, value)
        if model.__name__ not in defs and model.__name__ not in {
            "EmptyRequest", "CancelRequestBody"
        }:
            # Pick the operation root schema name if this model is a root elsewhere.
            pass
    return {name: defs[name] for name in sorted(defs)}


def registry_manifest() -> dict[str, Any]:
    ops: list[dict[str, Any]] = []
    for op in OPERATIONS:
        entry: dict[str, Any] = {
            "name": op.name,
            "mcp_name": op.mcp_name,
            "http_method": op.method,
            "http_path": op.path,
            "role": op.role,
            "stream": op.stream,
            "available": op.available,
            "unavailable_reason": op.unavailable_reason,
            "description": op.description,
            "success_status": op.success_status,
            "path_params": list(op.path_params),
            "query_params": list(op.query_params),
            "input_schema": op.input_schema(),
            "output_schema": op.output_schema(),
        }
        if op.http_body_model is not None:
            entry["http_body_schema"] = _clean_schema(op.http_body_model.model_json_schema())
        ops.append(entry)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "service_version": SERVICE_VERSION,
        "slice_id": SLICE_ID,
        "base_commit": BASE_COMMIT,
        "operations": ops,
        "error_schema": _clean_schema(m.ErrorResponse.model_json_schema()),
        "limits_schema": _clean_schema(m.ServiceLimits.model_json_schema()),
        "defs": collect_defs(),
    }
    digest = hashlib.sha256(canonical_json_bytes(manifest)).hexdigest()
    return {"schema_digest": digest, **manifest}


def schema_digest() -> str:
    return registry_manifest()["schema_digest"]


def mcp_tools() -> list[dict[str, Any]]:
    """MCP tools/list payload generated from the same registry."""
    return [
        {
            "name": op.mcp_name,
            "description": op.description,
            "inputSchema": op.input_schema(),
            "outputSchema": op.output_schema(),
        }
        for op in OPERATIONS
    ]


def capabilities(iq_profile: Any | None = None, chat_profile: Any | None = None) -> m.Capabilities:
    clocks = [
        m.ClockDescriptor(clock_id=m.LOGICAL_CLOCK_ID),
    ]
    if iq_profile is None:
        iq_adapter = m.AdapterInfo(
            adapter="engine_iq_stdio",
            version="unavailable",
            available=False,
            reason="offline slice denies engine starts; no process launch or GPU discovery",
        )
        unavailable_features = [
            m.UnavailableFeature(
                feature="engine_start",
                reason="offline slice denies engine/worker launch; only immutable simulated fixture is enabled",
            ),
            m.UnavailableFeature(
                feature="compare",
                reason="Q4SM-160 owns typed comparison",
            ),
            m.UnavailableFeature(
                feature="profile",
                reason="Q4SM-161 owns coverage-correct profiling",
            ),
            m.UnavailableFeature(
                feature="reload",
                reason="Q4SM-162 owns controlled client refresh",
            ),
        ]
    else:
        iq_adapter = m.AdapterInfo(
            adapter="engine_iq_stdio",
            version=str(getattr(iq_profile, "adapter_version", "1.0.0")),
            available=True,
            reason=(
                "test-only fixed offline CPU fake IQ stdio child enabled; "
                "real worker disabled (requires immutable reviewed profile + external approval capability)"
            ),
            presets=["raw_ids_v1"],
        )
        unavailable_features = [
            m.UnavailableFeature(
                feature="real_engine_start",
                reason=(
                    "real IQ stdio worker requires an immutable reviewed local "
                    "profile and an external approval capability; no real launch path exists"
                ),
            ),
            m.UnavailableFeature(
                feature="compare",
                reason="Q4SM-160 owns typed comparison",
            ),
            m.UnavailableFeature(
                feature="profile",
                reason="Q4SM-161 owns coverage-correct profiling",
            ),
            m.UnavailableFeature(
                feature="reload",
                reason="Q4SM-162 owns controlled client refresh",
            ),
        ]
    unavailable_features.append(
        m.UnavailableFeature(
            feature="muse_chat",
            reason="No qualified resident Muse Glimmer 1.5 chat worker; load/switch/unload disabled in Q166",
        )
    )
    if chat_profile is None:
        chat_adapter = m.AdapterInfo(
            adapter=m.CHAT_PROFILE_ID,
            version="unavailable",
            available=False,
            reason="fixture chat binding disabled by default; requires explicit injected fixture seam",
            presets=[],
        )
    else:
        chat_adapter = m.AdapterInfo(
            adapter=str(chat_profile.profile_id),
            version=str(chat_profile.generation),
            available=True,
            reason=(
                f"profile_sha256={chat_profile.profile_sha256}; "
                f"capture_preset={chat_profile.capture_preset}; "
                f"fixed_input_ids={','.join(str(x) for x in chat_profile.input_ids)}; "
                f"max_input_ids={chat_profile.max_input_ids}; max_output_ids={chat_profile.max_output_ids}; "
                f"deadline_ms={chat_profile.deadline_ms}; one foreground text turn; "
                "offline fixed CPU fake child only; no model/GPU; no layer/device timing"
            ),
            presets=[str(chat_profile.capture_preset)],
        )
    return m.Capabilities(
        schema_version=SCHEMA_VERSION,
        schema_digest=schema_digest(),
        build=m.BuildInfo(),
        limits=m.ServiceLimits(),
        adapters=[
            m.AdapterInfo(
                adapter="simulator",
                version=m.SIM_ADAPTER_VERSION,
                available=True,
                presets=[m.PRESET_ID],
            ),
            iq_adapter,
            chat_adapter,
            m.AdapterInfo(
                adapter="recorded_evidence_import",
                version="1.0.0",
                available=True,
                reason=(
                    "bounded local manifest import (<=8 parts, <=2 MiB decoded, <=3 MiB "
                    "encoded request, <=32 KiB byte ranges); private read-only artifacts, "
                    "never a live run"
                ),
                presets=list(get_args(m.ArtifactFormat)),
            ),
            m.AdapterInfo(
                adapter="muse_glimmer_1_5",
                version="research-only",
                available=False,
                reason="No qualified resident Muse Glimmer 1.5 chat worker; load/switch/unload disabled in Q166",
            ),
        ],
        operations=[
            m.OperationInfo(
                name=op.name,
                mcp_name=op.mcp_name,
                http_method=op.method,
                http_path=op.path,
                role=op.role,
                stream=op.stream,
                available=op.available,
                unavailable_reason=op.unavailable_reason,
            )
            for op in OPERATIONS
        ],
        unavailable_features=unavailable_features,
        fixture=m.FixtureDescriptor(
            fixture_sha256=m.FIXTURE_SHA256,
            input_ids=list(m.INPUT_IDS),
            output_ids=list(m.OUTPUT_IDS),
            layers=list(m.FIXTURE_LAYERS),
        ),
        clocks=clocks,
    )


def _schema_to_ts(schema: dict[str, Any], indent: int = 0) -> str:
    if "$ref" in schema:
        return schema["$ref"].split("/")[-1]
    if "const" in schema:
        return json.dumps(schema["const"], ensure_ascii=False)
    if "enum" in schema:
        return " | ".join(json.dumps(x, ensure_ascii=False) for x in schema["enum"])
    for key in ("anyOf", "oneOf"):
        if key in schema:
            parts = [_schema_to_ts(item, indent) for item in schema[key]]
            # Deduplicate while preserving order.
            seen: list[str] = []
            for part in parts:
                if part not in seen:
                    seen.append(part)
            return " | ".join(seen)
    if "allOf" in schema:
        return " & ".join(_schema_to_ts(item, indent) for item in schema["allOf"])
    t = schema.get("type")
    if isinstance(t, list):
        return " | ".join(_schema_to_ts({**schema, "type": x}, indent) for x in t)
    if t == "null":
        return "null"
    if t == "string":
        return "string"
    if t in ("integer", "number"):
        return "number"
    if t == "boolean":
        return "boolean"
    if t == "array":
        item = _schema_to_ts(schema.get("items", {}), indent)
        if " | " in item:
            item = f"({item})"
        return f"{item}[]"
    if t == "object" or "properties" in schema:
        props = schema.get("properties") or {}
        required = set(schema.get("required") or [])
        if not props:
            extra = schema.get("additionalProperties")
            if isinstance(extra, dict):
                return f"Record<string, {_schema_to_ts(extra, indent)}>"
            return "Record<string, unknown>"
        pad = " " * (indent + 2)
        lines = ["{"]
        for name in sorted(props):
            opt = "" if name in required else "?"
            key = name if name.isidentifier() else json.dumps(name)
            lines.append(f"{pad}{key}{opt}: {_schema_to_ts(props[name], indent + 2)};")
        lines.append(" " * indent + "}")
        return "\n".join(lines)
    return "unknown"


def typescript_bindings() -> str:
    manifest = registry_manifest()
    lines: list[str] = [
        "// Generated from diagnostics/registry.py. Do not edit by hand.",
        f"export const SCHEMA_VERSION = {json.dumps(SCHEMA_VERSION)} as const;",
        f"export const SCHEMA_DIGEST = {json.dumps(manifest['schema_digest'])} as const;",
        "",
    ]
    # Root operation inputs/outputs plus all referenced defs.
    root_types: dict[str, dict[str, Any]] = {}
    for op in OPERATIONS:
        root_types[op.input_model.__name__] = op.input_schema()
        root_types[op.response_name] = op.output_schema()
    root_types["ErrorResponse"] = _clean_schema(m.ErrorResponse.model_json_schema())
    root_types["CancelRequestBody"] = _clean_schema(m.CancelRequestBody.model_json_schema())
    root_types["ErrorDetail"] = _clean_schema(m.ErrorDetail.model_json_schema())
    defs = manifest["defs"]
    for name in sorted(defs):
        if name in root_types:
            continue
        lines.append(f"export type {name} = {_schema_to_ts(defs[name])};")
        lines.append("")
    for name in sorted(root_types):
        schema = root_types[name]
        lines.append(f"export type {name} = {_schema_to_ts(schema)};")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _collect_defs_recursive(obj: Any, defs: dict[str, Any]) -> None:
    if isinstance(obj, dict):
        nested = obj.get("$defs")
        if isinstance(nested, dict):
            for name, sub in nested.items():
                if name not in defs:
                    defs[name] = json.loads(json.dumps(sub))
                    _collect_defs_recursive(defs[name], defs)
        for key, value in obj.items():
            if key != "$defs":
                _collect_defs_recursive(value, defs)
    elif isinstance(obj, list):
        for item in obj:
            _collect_defs_recursive(item, defs)


def _rebase_openapi_refs(obj: Any) -> Any:
    """Move standalone Pydantic $defs refs under components/schemas for OpenAPI."""
    if isinstance(obj, dict):
        result: dict[str, Any] = {}
        for key, value in obj.items():
            if key == "$defs":
                continue
            if key == "$ref" and isinstance(value, str) and value.startswith("#/$defs/"):
                result[key] = "#/components/schemas/" + value[len("#/$defs/") :]
            elif key == "discriminator" and isinstance(value, dict):
                disc = dict(value)
                mapping = disc.get("mapping")
                if isinstance(mapping, dict):
                    disc["mapping"] = {
                        mk: (
                            "#/components/schemas/" + mv[len("#/$defs/") :]
                            if isinstance(mv, str) and mv.startswith("#/$defs/")
                            else mv
                        )
                        for mk, mv in mapping.items()
                    }
                result[key] = disc
            else:
                result[key] = _rebase_openapi_refs(value)
        return result
    if isinstance(obj, list):
        return [_rebase_openapi_refs(item) for item in obj]
    return obj


def openapi_document() -> dict[str, Any]:
    manifest = registry_manifest()
    raw_roots: dict[str, Any] = {}
    for op in OPERATIONS:
        raw_roots.setdefault(op.input_model.__name__, op.input_schema())
        raw_roots.setdefault(op.response_name, op.output_schema())
        if op.http_body_model is not None:
            raw_roots.setdefault(op.http_body_model.__name__, _clean_schema(op.http_body_model.model_json_schema()))
    raw_roots["ErrorResponse"] = _clean_schema(m.ErrorResponse.model_json_schema())
    raw_roots["ErrorDetail"] = _clean_schema(m.ErrorDetail.model_json_schema())
    collected_defs: dict[str, Any] = {}
    for name, sub in manifest["defs"].items():
        if name not in collected_defs:
            collected_defs[name] = json.loads(json.dumps(sub))
            _collect_defs_recursive(collected_defs[name], collected_defs)
    for schema in raw_roots.values():
        _collect_defs_recursive(schema, collected_defs)
    components_raw = dict(collected_defs)
    components_raw.update(raw_roots)
    components = {name: _rebase_openapi_refs(schema) for name, schema in sorted(components_raw.items())}
    paths: dict[str, Any] = {}
    for op in OPERATIONS:
        method = op.method.lower()
        entry: dict[str, Any] = {
            "operationId": op.name,
            "summary": op.description,
            "tags": ["diagnostics-v1"],
            "security": [{"OperatorCapability": []}, {"LabSession": []}],
        }
        params: list[dict[str, Any]] = []
        input_schema = op.input_schema()
        input_props = input_schema.get("properties", {})
        for param in op.path_params:
            schema = input_props.get(param, {"type": "string"})
            params.append({"name": param, "in": "path", "required": True, "schema": schema})
        for param in op.query_params:
            schema = input_props.get(param, {"type": "string"})
            required = param in input_schema.get("required", []) and param in ("cursor",)
            params.append({"name": param, "in": "query", "required": required, "schema": schema})
        if params:
            entry["parameters"] = params
        if method == "post":
            body_model = op.http_body_model or op.input_model
            entry["requestBody"] = {
                "required": True,
                "content": {
                    "application/json": {
                        "schema": {"$ref": f"#/components/schemas/{body_model.__name__}"}
                    }
                },
            }
        entry["responses"] = {
            str(op.success_status): {
                "description": "Successful typed response",
                "content": {
                    "application/json": {
                        "schema": {
                            "$ref": f"#/components/schemas/{op.response_name}"
                        }
                    }
                },
            },
            "400": {
                "description": "Strict JSON/query validation failure",
                "content": {
                    "application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}
                },
            },
            "401": {
                "description": "Missing or invalid operator/lab authentication",
                "content": {
                    "application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}
                },
            },
            "403": {
                "description": "Foreign/null origin, CSRF or denied engine start",
                "content": {
                    "application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}
                },
            },
            "410": {
                "description": "Stale cursor with recovery cursor",
                "content": {
                    "application/json": {"schema": {"$ref": "#/components/schemas/ErrorResponse"}}
                },
            },
        }
        paths.setdefault(op.path, {})[method] = entry
    document = {
        "openapi": "3.1.0",
        "info": {
            "title": "qwen4 diagnostics v1",
            "version": SERVICE_VERSION,
            "description": (
                "Offline simulated diagnostics slice. Loopback-only control "
                "service shared by CLI, stdio MCP and separate React lab entry."
            ),
            "x-schema-digest": manifest["schema_digest"],
        },
        "servers": [{"url": "/diag/v1"}],
        "paths": paths,
        "components": {
            "schemas": components,
            "securitySchemes": {
                "OperatorCapability": {
                    "type": "apiKey",
                    "in": "header",
                    "name": "X-Q4SM-Diag-Capability",
                },
                "LabSession": {
                    "type": "apiKey",
                    "in": "cookie",
                    "name": "q4sm_diag_session",
                },
            },
        },
    }
    return _rebase_openapi_refs(document)


def generated_files(repo_root: Path) -> dict[Path, str]:
    manifest = registry_manifest()
    base = repo_root / "diagnostics" / "generated"
    return {
        base / "registry.json": canonical_json_dumps(manifest) + "\n",
        base / "mcp-tools.json": canonical_json_dumps(
            {"schema_version": SCHEMA_VERSION, "schema_digest": manifest["schema_digest"], "tools": mcp_tools()}
        )
        + "\n",
        base / "openapi.json": canonical_json_dumps(openapi_document()) + "\n",
        repo_root / "web" / "src" / "diagnostics" / "generated.ts": typescript_bindings(),
    }


def write_generated(repo_root: Path) -> list[Path]:
    written: list[Path] = []
    for path, content in generated_files(repo_root).items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        written.append(path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate checked diagnostics bindings")
    parser.add_argument("--write", action="store_true", help="write generated files")
    parser.add_argument("--print-digest", action="store_true", help="print schema digest")
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    if args.write:
        paths = write_generated(repo_root)
        for path in paths:
            print(path.relative_to(repo_root))
    if args.print_digest:
        print(schema_digest())
    if not args.write and not args.print_digest:
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
