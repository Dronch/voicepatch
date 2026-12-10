from collections.abc import Mapping
from typing import Annotated, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..backend import (
    BackendCommand,
    BackendSubscription,
    CommandResult,
    GenerationOutcomeEvent,
    PlaybackOutcomeEvent,
    SessionClosedEvent,
    SessionStartedEvent,
    UserSpeechPausedEvent,
    UserSpeechResumedEvent,
    UserSpeechStartedEvent,
    UserTranscriptPartialEvent,
    UserUtteranceCommittedEvent,
)
from ..capabilities import CapabilityRequest, NegotiatedCapabilities
from ..identifiers import SessionId, WireMessageId
from ..session import SessionContext
from .common import (
    MAX_SAFE_INTEGER,
    ConnectionRejectedResponse,
    SessionEnvelope,
    parse_tolerant_model,
    validate_subscriptions,
)

type BackendEventModel = (
    SessionStartedEvent
    | SessionClosedEvent
    | UserSpeechStartedEvent
    | UserSpeechPausedEvent
    | UserSpeechResumedEvent
    | UserTranscriptPartialEvent
    | UserUtteranceCommittedEvent
    | GenerationOutcomeEvent
    | PlaybackOutcomeEvent
)

_EVENT_MODELS: dict[str, type[BaseModel]] = {
    "generation.outcome": GenerationOutcomeEvent,
    "playback.outcome": PlaybackOutcomeEvent,
    "session.closed": SessionClosedEvent,
    "session.started": SessionStartedEvent,
    "user.speech.paused": UserSpeechPausedEvent,
    "user.speech.resumed": UserSpeechResumedEvent,
    "user.speech.started": UserSpeechStartedEvent,
    "user.transcript.partial": UserTranscriptPartialEvent,
    "user.utterance.committed": UserUtteranceCommittedEvent,
}


class BackendConnectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    protocol_version: Literal[1]
    type: Literal["backend.connect"]
    capabilities: CapabilityRequest = Field(default_factory=CapabilityRequest)
    subscriptions: tuple[BackendSubscription, ...] = ()

    _subscriptions = field_validator("subscriptions")(validate_subscriptions)


class BackendResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    protocol_version: Literal[1]
    type: Literal["backend.resume"]
    session_id: SessionId
    resume_token: str = Field(min_length=1, max_length=4_096)
    last_gateway_sequence: int = Field(ge=0, le=MAX_SAFE_INTEGER)


type BackendHandshakeRequest = Annotated[
    BackendConnectRequest | BackendResumeRequest,
    Field(discriminator="type"),
]


class BackendWaitingResponse(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    protocol_version: Literal[1]
    type: Literal["backend.waiting"]


class SessionAssignedResponse(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    protocol_version: Literal[1]
    type: Literal["session.assigned"]
    context: SessionContext
    capabilities: NegotiatedCapabilities
    subscriptions: tuple[BackendSubscription, ...] = ()
    resume_token: str = Field(min_length=1, max_length=4_096)
    next_backend_sequence: int = Field(ge=1, le=MAX_SAFE_INTEGER)
    next_gateway_sequence: int = Field(ge=1, le=MAX_SAFE_INTEGER)

    _subscriptions = field_validator("subscriptions")(validate_subscriptions)

    @field_validator("context", mode="before")
    @classmethod
    def parse_context(cls, value: object) -> SessionContext:
        return parse_tolerant_model(value, SessionContext)

    @field_validator("capabilities", mode="before")
    @classmethod
    def parse_capabilities(cls, value: object) -> NegotiatedCapabilities:
        return parse_tolerant_model(value, NegotiatedCapabilities)


class SessionResumedResponse(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    protocol_version: Literal[1]
    type: Literal["session.resumed"]
    session_id: SessionId
    resume_token: str = Field(min_length=1, max_length=4_096)
    next_backend_sequence: int = Field(ge=1, le=MAX_SAFE_INTEGER)
    next_gateway_sequence: int = Field(ge=1, le=MAX_SAFE_INTEGER)


type BackendHandshakeResponse = Annotated[
    BackendWaitingResponse
    | SessionAssignedResponse
    | SessionResumedResponse
    | ConnectionRejectedResponse,
    Field(discriminator="type"),
]


class UnknownGatewayEventPayload(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    schema_version: Literal[1]
    type: str = Field(min_length=1)


def _require_payload_discriminators(value: object) -> None:
    if isinstance(value, BaseModel):
        return
    if not isinstance(value, Mapping):
        raise ValueError("wire payload must be an object")
    missing = {"schema_version", "type"} - value.keys()
    if missing:
        raise ValueError(f"wire payload is missing discriminators: {sorted(missing)}")


def _parse_gateway_event(value: object) -> BackendEventModel | UnknownGatewayEventPayload:
    if isinstance(value, tuple(_EVENT_MODELS.values())):
        return cast(BackendEventModel, value)
    if isinstance(value, UnknownGatewayEventPayload):
        return value
    if not isinstance(value, Mapping):
        raise ValueError("gateway event payload must be an object")
    _require_payload_discriminators(value)
    event_type = value.get("type")
    if not isinstance(event_type, str):
        raise ValueError("gateway event payload type must be a string")
    model = _EVENT_MODELS.get(event_type)
    if model is None:
        return UnknownGatewayEventPayload.model_validate(value)
    return cast(BackendEventModel, model.model_validate(value, extra="ignore"))


class BackendServerEventEnvelope(SessionEnvelope):
    model_config = ConfigDict(extra="ignore", frozen=True)

    kind: Literal["event"]
    payload: BackendEventModel | UnknownGatewayEventPayload

    @field_validator("payload", mode="before")
    @classmethod
    def parse_payload(cls, value: object) -> BackendEventModel | UnknownGatewayEventPayload:
        return _parse_gateway_event(value)

    @model_validator(mode="after")
    def validate_identifiers(self) -> Self:
        if isinstance(self.payload, UnknownGatewayEventPayload):
            return self
        if self.id != self.payload.event_id:
            raise ValueError("event envelope ID must match payload event ID")
        if self.session_id != self.payload.session_id:
            raise ValueError("event envelope session ID must match payload session ID")
        return self


class BackendServerCommandResultEnvelope(SessionEnvelope):
    model_config = ConfigDict(extra="ignore", frozen=True)

    kind: Literal["command_result"]
    causation_id: WireMessageId
    payload: CommandResult

    @field_validator("payload", mode="before")
    @classmethod
    def parse_payload(cls, value: object) -> CommandResult:
        _require_payload_discriminators(value)
        return parse_tolerant_model(value, CommandResult)

    @model_validator(mode="after")
    def validate_identifiers(self) -> Self:
        if self.id == self.causation_id:
            raise ValueError("command result envelope requires its own wire message ID")
        if self.causation_id != self.payload.message_id:
            raise ValueError("command result causation ID must match payload message ID")
        if self.session_id != self.payload.session_id:
            raise ValueError("command result session ID must match payload session ID")
        return self


type BackendServerEnvelope = Annotated[
    BackendServerEventEnvelope | BackendServerCommandResultEnvelope,
    Field(discriminator="kind"),
]


class BackendClientCommandEnvelope(SessionEnvelope):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["command"]
    payload: BackendCommand

    @field_validator("payload", mode="before")
    @classmethod
    def require_payload_discriminators(cls, value: object) -> object:
        _require_payload_discriminators(value)
        return value

    @model_validator(mode="after")
    def validate_identifiers(self) -> Self:
        if self.id != self.payload.message_id:
            raise ValueError("command envelope ID must match payload message ID")
        if self.session_id != self.payload.session_id:
            raise ValueError("command envelope session ID must match payload session ID")
        return self


class GatewayAckPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1]
    type: Literal["gateway.ack"]
    acknowledged_sequence: int = Field(ge=0, le=MAX_SAFE_INTEGER)


class BackendClientControlEnvelope(SessionEnvelope):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["control"]
    causation_id: Literal[None] = None
    payload: GatewayAckPayload


type BackendClientEnvelope = Annotated[
    BackendClientCommandEnvelope | BackendClientControlEnvelope,
    Field(discriminator="kind"),
]

__all__ = (
    "BackendClientCommandEnvelope",
    "BackendClientControlEnvelope",
    "BackendClientEnvelope",
    "BackendConnectRequest",
    "BackendHandshakeRequest",
    "BackendHandshakeResponse",
    "BackendResumeRequest",
    "BackendServerCommandResultEnvelope",
    "BackendServerEnvelope",
    "BackendServerEventEnvelope",
    "BackendWaitingResponse",
    "GatewayAckPayload",
    "SessionAssignedResponse",
    "SessionResumedResponse",
    "UnknownGatewayEventPayload",
)
