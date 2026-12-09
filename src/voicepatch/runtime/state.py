from dataclasses import dataclass, field
from enum import StrEnum
from typing import Self

from voicepatch.contracts import (
    ErrorInfo,
    GenerationId,
    SessionId,
    SessionOutcome,
    TurnId,
    UtteranceId,
)


class SessionLifecycle(StrEnum):
    CREATED = "created"
    ACTIVE = "active"
    DRAINING = "draining"
    TERMINATED = "terminated"


class UserSpeechPhase(StrEnum):
    IDLE = "idle"
    SPEAKING = "speaking"
    PAUSED = "paused"


class OutputPhase(StrEnum):
    IDLE = "idle"
    ACCEPTING = "accepting"
    FINISHING = "finishing"
    CANCELLING = "cancelling"


class BackendLinkPhase(StrEnum):
    CONNECTING = "connecting"
    CONNECTED = "connected"
    DISCONNECTED = "disconnected"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class UserSpeechState:
    phase: UserSpeechPhase = UserSpeechPhase.IDLE
    utterance_id: UtteranceId | None = None

    def __post_init__(self) -> None:
        if (self.phase is UserSpeechPhase.IDLE) != (self.utterance_id is None):
            raise ValueError("only non-idle speech state can own an utterance")


@dataclass(frozen=True, slots=True)
class ActiveGeneration:
    generation_id: GenerationId
    turn_id: TurnId
    next_segment_index: int = 0

    def __post_init__(self) -> None:
        if self.next_segment_index < 0:
            raise ValueError("next_segment_index must be non-negative")


@dataclass(frozen=True, slots=True)
class OutputState:
    phase: OutputPhase = OutputPhase.IDLE
    generation: ActiveGeneration | None = None

    def __post_init__(self) -> None:
        if (self.phase is OutputPhase.IDLE) != (self.generation is None):
            raise ValueError("only non-idle output state can own a generation")


@dataclass(frozen=True, slots=True)
class SessionState:
    session_id: SessionId
    lifecycle: SessionLifecycle = SessionLifecycle.CREATED
    user_speech: UserSpeechState = field(default_factory=UserSpeechState)
    output: OutputState = field(default_factory=OutputState)
    backend_link: BackendLinkPhase = BackendLinkPhase.CONNECTING
    terminal_outcome: SessionOutcome | None = None
    terminal_error: ErrorInfo | None = None

    def __post_init__(self) -> None:
        is_terminated = self.lifecycle is SessionLifecycle.TERMINATED
        if is_terminated != (self.terminal_outcome is not None):
            raise ValueError("only terminated session state can have a terminal outcome")
        if self.terminal_error is not None and self.terminal_outcome is not SessionOutcome.FAILED:
            raise ValueError("terminal error requires a failed session outcome")
        if self.terminal_outcome is SessionOutcome.FAILED and self.terminal_error is None:
            raise ValueError("failed session outcome requires terminal error details")
        if self.lifecycle is SessionLifecycle.CREATED and (
            self.user_speech.phase is not UserSpeechPhase.IDLE
            or self.output.phase is not OutputPhase.IDLE
        ):
            raise ValueError("created session cannot have active speech or output")
        if is_terminated and (
            self.user_speech.phase is not UserSpeechPhase.IDLE
            or self.output.phase is not OutputPhase.IDLE
            or self.backend_link is not BackendLinkPhase.CLOSED
        ):
            raise ValueError("terminated session must be quiescent")

    @classmethod
    def initial(cls, session_id: SessionId) -> Self:
        return cls(session_id=session_id)


__all__ = (
    "ActiveGeneration",
    "BackendLinkPhase",
    "OutputPhase",
    "OutputState",
    "SessionLifecycle",
    "SessionState",
    "UserSpeechPhase",
    "UserSpeechState",
)
