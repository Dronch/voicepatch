from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..audio import SampleFormat
from ..errors import ErrorInfo
from ..identifiers import SessionId, WireMessageId

MAX_SAFE_INTEGER = 9_007_199_254_740_991


def validate_subscriptions(value: tuple[str, ...]) -> tuple[str, ...]:
    if any(not name.strip() for name in value):
        raise ValueError("subscription names cannot be blank")
    if len(set(value)) != len(value):
        raise ValueError("subscription names must be unique")
    return value


def parse_tolerant_model[ModelT: BaseModel](
    value: object,
    model: type[ModelT],
) -> ModelT:
    if isinstance(value, model):
        return value
    return model.model_validate(value, extra="ignore")


class WireAudioFormat(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_rate_hz: int = Field(gt=0)
    channels: Literal[1]
    sample_format: Literal[SampleFormat.PCM_S16LE]


class ConnectionRejectedResponse(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    protocol_version: Literal[1]
    type: Literal["connection.rejected"]
    error: ErrorInfo

    @field_validator("error", mode="before")
    @classmethod
    def parse_error(cls, value: object) -> ErrorInfo:
        return parse_tolerant_model(value, ErrorInfo)


class SessionEnvelope(BaseModel):
    envelope_version: Literal[1]
    id: WireMessageId
    session_id: SessionId
    sequence: int = Field(ge=1, le=MAX_SAFE_INTEGER)
    causation_id: WireMessageId | None = None
    traceparent: str | None = Field(default=None, max_length=55)
    tracestate: str | None = Field(default=None, max_length=512)

    @field_validator("traceparent")
    @classmethod
    def validate_traceparent(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parts = value.split("-")
        if (
            len(parts) != 4
            or tuple(map(len, parts)) != (2, 32, 16, 2)
            or any(any(character not in "0123456789abcdef" for character in part) for part in parts)
            or parts[0] == "ff"
            or int(parts[1], 16) == 0
            or int(parts[2], 16) == 0
        ):
            raise ValueError("traceparent must be a valid lowercase W3C trace context")
        return value

    @field_validator("tracestate")
    @classmethod
    def validate_tracestate(cls, value: str | None) -> str | None:
        if value is not None and (not value or "\n" in value or "\r" in value):
            raise ValueError("tracestate cannot be blank or contain line breaks")
        return value

    @model_validator(mode="after")
    def validate_trace_context(self) -> Self:
        if self.tracestate is not None and self.traceparent is None:
            raise ValueError("tracestate requires traceparent")
        return self


__all__ = (
    "MAX_SAFE_INTEGER",
    "ConnectionRejectedResponse",
    "SessionEnvelope",
    "WireAudioFormat",
)
