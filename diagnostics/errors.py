"""Domain error helper shared by HTTP, CLI and MCP adapters."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .jsonutil import canonical_json_dumps
from .models import ErrorDetail, ErrorResponse


@dataclass
class ServiceError(Exception):
    status: int
    code: str
    message: str
    request_id: str | None = None
    details: dict[str, str | int | bool | None] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"

    def error_response_dict(self) -> dict[str, Any]:
        model = ErrorResponse(
            error=ErrorDetail(
                code=self.code,
                message=self.message,
                request_id=self.request_id,
                details=self.details,
            )
        )
        return model.model_dump(mode="json")

    def error_response_json(self) -> str:
        return canonical_json_dumps(self.error_response_dict())
