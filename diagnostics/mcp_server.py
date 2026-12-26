"""Typed stdio MCP server for diagnostics v1 (real MCP SDK, no TCP MCP).

stdout is protocol-only.  Each tool call validates strict arguments, forwards
the typed operation to the fixed loopback diagnostics service, validates the
registry output model, and returns structuredContent/content.  Domain errors
map to isError with a stable code, request_id and safe details.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import anyio
from mcp.server import Server
from mcp.server.stdio import stdio_server
import mcp.types as types
from pydantic import ValidationError

from . import SERVICE_VERSION
from .client import DiagnosticsClient
from .errors import ServiceError
from .jsonutil import canonical_json_dumps
from .registry import OPERATION_BY_MCP_NAME, mcp_tools

_REQUEST_ID_RE = __import__("re").compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


def _request_id_from_arguments(arguments: Any) -> str | None:
    if isinstance(arguments, dict):
        rid = arguments.get("request_id")
        if isinstance(rid, str) and _REQUEST_ID_RE.fullmatch(rid):
            return rid
    return None


def _error_result(exc: ServiceError) -> types.CallToolResult:
    payload = exc.error_response_dict()
    text = canonical_json_dumps(payload)
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text)],
        structuredContent=payload,
        isError=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="qwen4 diagnostics v1 stdio MCP server")
    parser.add_argument("--runtime-dir", default=None, help="private service runtime directory")
    args = parser.parse_args(argv)
    runtime_dir = Path(args.runtime_dir) if args.runtime_dir else None
    client = DiagnosticsClient(runtime_dir)
    server: Server = Server(
        "qwen4-diagnostics-v1",
        version=SERVICE_VERSION,
        instructions=(
            "Typed offline diagnostics v1 tools. The only enabled source is the "
            "immutable simulated two-token fixture; no engine, GPU, model or shell tool exists."
        ),
    )

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [types.Tool.model_validate(tool) for tool in mcp_tools()]

    @server.call_tool(validate_input=False)
    async def call_tool(name: str, arguments: dict[str, Any] | None) -> types.CallToolResult:
        op = OPERATION_BY_MCP_NAME.get(name)
        rid = _request_id_from_arguments(arguments)
        if op is None:
            return _error_result(
                ServiceError(404, "unknown_tool", f"unknown typed diagnostics tool: {name}", request_id=rid)
            )
        raw_args = arguments if isinstance(arguments, dict) else {}
        try:
            validated = op.input_model.model_validate(raw_args)
        except ValidationError as exc:
            fields = sorted(
                {
                    ".".join(str(part) for part in (err.get("loc") or ("?",)))
                    for err in exc.errors()
                }
            )
            return _error_result(
                ServiceError(
                    400,
                    "invalid_arguments",
                    "arguments do not match the strict operation schema: " + ", ".join(fields),
                    request_id=rid,
                    details={"fields": ",".join(fields)},
                )
            )
        try:
            result = client.call(op.name, validated.model_dump(mode="json"))
            result_dict = result.model_dump(mode="json") if hasattr(result, "model_dump") else result
            text = canonical_json_dumps(result_dict)
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=text)],
                structuredContent=result_dict,
                isError=False,
            )
        except ServiceError as exc:
            if exc.request_id is None and rid is not None:
                exc.request_id = rid
            return _error_result(exc)
        except Exception as exc:  # safe generic adapter error, stdout protocol only
            return _error_result(
                ServiceError(
                    500,
                    "mcp_adapter_error",
                    f"diagnostics MCP adapter failed safely: {type(exc).__name__}",
                    request_id=rid,
                )
            )

    async def run_stdio() -> None:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream,
                write_stream,
                server.create_initialization_options(),
            )

    try:
        anyio.run(run_stdio)
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # never write traceback to stdout
        sys.stderr.write(f"diagnostics MCP server error: {type(exc).__name__}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
