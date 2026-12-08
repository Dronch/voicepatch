from collections.abc import Mapping
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from .identifiers import ErrorId


class ErrorCode(StrEnum):
    INVALID_ARGUMENT = "invalid_argument"
    PROTOCOL_ERROR = "protocol_error"
    UNSUPPORTED_CAPABILITY = "unsupported_capability"
    UNAUTHENTICATED = "unauthenticated"
    PERMISSION_DENIED = "permission_denied"
    NOT_FOUND = "not_found"
    CONFLICT = "conflict"
    FAILED_PRECONDITION = "failed_precondition"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    UNAVAILABLE = "unavailable"
    CANCELLED = "cancelled"
    INTERNAL = "internal"


class ErrorScope(StrEnum):
    MESSAGE = "message"
    GENERATION = "generation"
    SESSION = "session"
    CONNECTION = "connection"


class ErrorInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    error_id: ErrorId
    code: ErrorCode
    message: str = Field(min_length=1)
    scope: ErrorScope
    retryable: bool
    retry_after_ms: int | None = Field(default=None, ge=0)
    details: Mapping[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_retry_delay(self) -> Self:
        if self.retry_after_ms is not None and not self.retryable:
            raise ValueError("retry_after_ms requires a retryable error")
        return self


__all__ = ("ErrorCode", "ErrorInfo", "ErrorScope")
