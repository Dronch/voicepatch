from dataclasses import dataclass
from enum import StrEnum

from .generation import SpeechSegment
from .identifiers import GenerationId, SessionId, TurnId


class PlaybackStage(StrEnum):
    GENERATED = "generated"
    SYNTHESIZED = "synthesized"
    QUEUED = "queued"
    SENT = "sent"
    ESTIMATED_PLAYED = "estimated_played"


class PlaybackAccuracy(StrEnum):
    EXACT_TRANSPORT_ACK = "exact_transport_ack"
    ESTIMATED_PLAYHEAD = "estimated_playhead"
    SEGMENT_BOUNDARY = "segment_boundary"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class PlaybackLedgerRecord:
    session_id: SessionId
    turn_id: TurnId
    generation_id: GenerationId
    segment: SpeechSegment
    stage: PlaybackStage
    recorded_at_ns: int
    audio_sample_count: int | None = None
    sent_sample_count: int = 0
    played_sample_count: int = 0
    accuracy: PlaybackAccuracy = PlaybackAccuracy.UNKNOWN

    def __post_init__(self) -> None:
        if self.recorded_at_ns < 0:
            raise ValueError("recorded_at_ns must be non-negative")
        if self.audio_sample_count is not None and self.audio_sample_count < 0:
            raise ValueError("audio_sample_count must be non-negative")
        if self.sent_sample_count < 0 or self.played_sample_count < 0:
            raise ValueError("sample progress must be non-negative")
        if self.played_sample_count > self.sent_sample_count:
            raise ValueError("played samples cannot exceed sent samples")
        if self.audio_sample_count is not None and self.sent_sample_count > self.audio_sample_count:
            raise ValueError("sent samples cannot exceed synthesized samples")


__all__ = (
    "PlaybackAccuracy",
    "PlaybackLedgerRecord",
    "PlaybackStage",
)
