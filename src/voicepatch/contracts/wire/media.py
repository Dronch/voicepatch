from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

from ..capabilities import CapabilityRequest, NegotiatedCapabilities
from ..identifiers import ConnectionId, ConversationId, ExternalCallId, SessionId
from .common import ConnectionRejectedResponse, WireAudioFormat, parse_tolerant_model


class MediaConnectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    protocol_version: Literal[1]
    type: Literal["media.connect"]
    conversation_id: ConversationId | None = None
    external_call_id: ExternalCallId | None = None
    input_audio_format: WireAudioFormat
    output_audio_format: WireAudioFormat
    capabilities: CapabilityRequest = Field(default_factory=CapabilityRequest)
    transport_metadata: dict[str, JsonValue] = Field(default_factory=dict)


type MediaHandshakeRequest = MediaConnectRequest


class MediaWaitingResponse(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    protocol_version: Literal[1]
    type: Literal["media.waiting"]


class MediaAcceptedResponse(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    protocol_version: Literal[1]
    type: Literal["media.accepted"]
    session_id: SessionId
    connection_id: ConnectionId
    input_audio_format: WireAudioFormat
    output_audio_format: WireAudioFormat
    capabilities: NegotiatedCapabilities

    @field_validator("input_audio_format", "output_audio_format", mode="before")
    @classmethod
    def parse_audio_format(cls, value: object) -> WireAudioFormat:
        return parse_tolerant_model(value, WireAudioFormat)

    @field_validator("capabilities", mode="before")
    @classmethod
    def parse_capabilities(cls, value: object) -> NegotiatedCapabilities:
        return parse_tolerant_model(value, NegotiatedCapabilities)


type MediaHandshakeResponse = Annotated[
    MediaWaitingResponse | MediaAcceptedResponse | ConnectionRejectedResponse,
    Field(discriminator="type"),
]

__all__ = (
    "MediaAcceptedResponse",
    "MediaConnectRequest",
    "MediaHandshakeRequest",
    "MediaHandshakeResponse",
    "MediaWaitingResponse",
)
