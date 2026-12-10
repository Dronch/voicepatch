from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .errors import ErrorInfo
from .generation import SpeechSegment
from .identifiers import (
    EventId,
    GenerationId,
    MessageId,
    SegmentId,
    SessionId,
    TurnId,
    UtteranceId,
)
from .playback import PlaybackAccuracy


class SessionOutcome(StrEnum):
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


class GenerationOutcome(StrEnum):
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"
    REPLACED = "replaced"


class PlaybackOutcome(StrEnum):
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


class CommandStatus(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class BackendSubscription(StrEnum):
    USER_SPEECH_STARTED = "user.speech.started"
    USER_SPEECH_PAUSED = "user.speech.paused"
    USER_SPEECH_RESUMED = "user.speech.resumed"
    USER_TRANSCRIPT_PARTIAL = "user.transcript.partial"


MANDATORY_BACKEND_EVENT_TYPES = frozenset(
    {
        "session.started",
        "session.closed",
        "user.utterance.committed",
        "generation.outcome",
        "playback.outcome",
    }
)


class _BackendEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    event_id: EventId
    session_id: SessionId
    occurred_at_ns: int = Field(ge=0)


class SessionStartedEvent(_BackendEvent):
    type: Literal["session.started"] = "session.started"


class SessionClosedEvent(_BackendEvent):
    type: Literal["session.closed"] = "session.closed"
    outcome: SessionOutcome
    error: ErrorInfo | None = None

    @model_validator(mode="after")
    def validate_error(self) -> Self:
        _validate_failure_error(self.outcome is SessionOutcome.FAILED, self.error)
        return self


class UserSpeechStartedEvent(_BackendEvent):
    type: Literal["user.speech.started"] = "user.speech.started"
    utterance_id: UtteranceId


class UserSpeechPausedEvent(_BackendEvent):
    type: Literal["user.speech.paused"] = "user.speech.paused"
    utterance_id: UtteranceId


class UserSpeechResumedEvent(_BackendEvent):
    type: Literal["user.speech.resumed"] = "user.speech.resumed"
    utterance_id: UtteranceId


class UserTranscriptPartialEvent(_BackendEvent):
    type: Literal["user.transcript.partial"] = "user.transcript.partial"
    utterance_id: UtteranceId
    text: str
    revision: int = Field(ge=0)
    stability: float | None = Field(default=None, ge=0.0, le=1.0)
    language: str | None = None

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text cannot be blank")
        return value

    @field_validator("language")
    @classmethod
    def validate_language(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("language cannot be blank")
        return value


class UserUtteranceCommittedEvent(_BackendEvent):
    type: Literal["user.utterance.committed"] = "user.utterance.committed"
    utterance_id: UtteranceId
    text: str
    final_revision: int = Field(ge=0)
    speech_started_at_ns: int = Field(ge=0)
    speech_ended_at_ns: int = Field(ge=0)
    language: str | None = None

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text cannot be blank")
        return value

    @field_validator("language")
    @classmethod
    def validate_language(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("language cannot be blank")
        return value

    @model_validator(mode="after")
    def validate_timestamps(self) -> Self:
        if self.speech_ended_at_ns < self.speech_started_at_ns:
            raise ValueError("speech cannot end before it starts")
        if self.occurred_at_ns < self.speech_ended_at_ns:
            raise ValueError("commit cannot occur before speech ends")
        return self


class GenerationOutcomeEvent(_BackendEvent):
    type: Literal["generation.outcome"] = "generation.outcome"
    turn_id: TurnId
    generation_id: GenerationId
    outcome: GenerationOutcome
    error: ErrorInfo | None = None

    @model_validator(mode="after")
    def validate_error(self) -> Self:
        _validate_failure_error(self.outcome is GenerationOutcome.FAILED, self.error)
        return self


class PlaybackOutcomeEvent(_BackendEvent):
    type: Literal["playback.outcome"] = "playback.outcome"
    turn_id: TurnId
    generation_id: GenerationId
    outcome: PlaybackOutcome
    played_segment_id: SegmentId | None = None
    played_content: str | None = None
    played_sample_count: int = Field(default=0, ge=0)
    accuracy: PlaybackAccuracy = PlaybackAccuracy.UNKNOWN
    error: ErrorInfo | None = None

    @field_validator("played_content")
    @classmethod
    def validate_played_content(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("played_content cannot be blank")
        return value

    @model_validator(mode="after")
    def validate_outcome(self) -> Self:
        _validate_failure_error(self.outcome is PlaybackOutcome.FAILED, self.error)
        if self.played_content is not None and self.accuracy is PlaybackAccuracy.UNKNOWN:
            raise ValueError("played_content requires a known accuracy")
        return self


type BackendEvent = Annotated[
    SessionStartedEvent
    | SessionClosedEvent
    | UserSpeechStartedEvent
    | UserSpeechPausedEvent
    | UserSpeechResumedEvent
    | UserTranscriptPartialEvent
    | UserUtteranceCommittedEvent
    | GenerationOutcomeEvent
    | PlaybackOutcomeEvent,
    Field(discriminator="type"),
]


class _BackendCommand(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    message_id: MessageId
    session_id: SessionId


class GenerationStartCommand(_BackendCommand):
    type: Literal["generation.start"] = "generation.start"
    turn_id: TurnId
    generation_id: GenerationId
    replaces_generation_id: GenerationId | None = None

    @model_validator(mode="after")
    def validate_replacement(self) -> Self:
        if self.replaces_generation_id == self.generation_id:
            raise ValueError("a generation cannot replace itself")
        return self


class GenerationSegmentCommand(_BackendCommand):
    type: Literal["generation.segment"] = "generation.segment"
    turn_id: TurnId
    generation_id: GenerationId
    segment: SpeechSegment


class GenerationFinishCommand(_BackendCommand):
    type: Literal["generation.finish"] = "generation.finish"
    turn_id: TurnId
    generation_id: GenerationId


class GenerationCancelCommand(_BackendCommand):
    type: Literal["generation.cancel"] = "generation.cancel"
    turn_id: TurnId
    generation_id: GenerationId


type BackendCommand = Annotated[
    GenerationStartCommand
    | GenerationSegmentCommand
    | GenerationFinishCommand
    | GenerationCancelCommand,
    Field(discriminator="type"),
]


class CommandResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    type: Literal["command.result"] = "command.result"
    message_id: MessageId
    session_id: SessionId
    resolved_at_ns: int = Field(ge=0)
    status: CommandStatus
    error: ErrorInfo | None = None

    @model_validator(mode="after")
    def validate_error(self) -> Self:
        _validate_failure_error(self.status is CommandStatus.REJECTED, self.error)
        return self


type JournalRecord = BackendEvent | BackendCommand | CommandResult


def _validate_failure_error(is_failure: bool, error: ErrorInfo | None) -> None:
    if is_failure and error is None:
        raise ValueError("a failed outcome requires error details")
    if not is_failure and error is not None:
        raise ValueError("error details require a failed outcome")


__all__ = (
    "MANDATORY_BACKEND_EVENT_TYPES",
    "BackendCommand",
    "BackendEvent",
    "BackendSubscription",
    "CommandResult",
    "CommandStatus",
    "GenerationCancelCommand",
    "GenerationFinishCommand",
    "GenerationOutcome",
    "GenerationOutcomeEvent",
    "GenerationSegmentCommand",
    "GenerationStartCommand",
    "JournalRecord",
    "PlaybackOutcome",
    "PlaybackOutcomeEvent",
    "SessionClosedEvent",
    "SessionOutcome",
    "SessionStartedEvent",
    "UserSpeechPausedEvent",
    "UserSpeechResumedEvent",
    "UserSpeechStartedEvent",
    "UserTranscriptPartialEvent",
    "UserUtteranceCommittedEvent",
)
