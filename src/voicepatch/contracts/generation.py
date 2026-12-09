from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .audio import AudioFormat
from .identifiers import GenerationId, SegmentId, TurnId


class ContentFormat(StrEnum):
    PLAIN_TEXT = "plain_text"
    SSML = "ssml"
    AUDIO_TAGS = "audio_tags"


class SegmentPurpose(StrEnum):
    RESPONSE = "response"
    BACKCHANNEL = "backchannel"
    SYSTEM_PROMPT = "system_prompt"


class SpeechSegment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    segment_id: SegmentId
    index: int = Field(ge=0)
    content: str
    format: ContentFormat
    purpose: SegmentPurpose = SegmentPurpose.RESPONSE
    language: str | None = None
    voice_id: str | None = None
    interruptible: bool = True

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("content cannot be blank")
        return value

    @field_validator("language", "voice_id")
    @classmethod
    def validate_optional_names(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("language and voice_id cannot be blank")
        return value


@dataclass(frozen=True, slots=True)
class TTSRequest:
    generation_id: GenerationId
    turn_id: TurnId
    segment: SpeechSegment
    output_format: AudioFormat


__all__ = (
    "ContentFormat",
    "SegmentPurpose",
    "SpeechSegment",
    "TTSRequest",
)
