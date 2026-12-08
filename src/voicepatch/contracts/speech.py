from dataclasses import dataclass
from enum import StrEnum


@dataclass(frozen=True, slots=True)
class SpeechObservation:
    timestamp_ns: int
    speech_probability: float

    def __post_init__(self) -> None:
        if self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be non-negative")
        if not 0.0 <= self.speech_probability <= 1.0:
            raise ValueError("speech_probability must be between zero and one")


class TranscriptKind(StrEnum):
    PARTIAL = "partial"
    FINAL = "final"


@dataclass(frozen=True, slots=True)
class TranscriptEvent:
    text: str
    kind: TranscriptKind
    revision: int
    timestamp_ns: int
    stability: float | None = None
    language: str | None = None

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("text cannot be blank")
        if self.revision < 0:
            raise ValueError("revision must be non-negative")
        if self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be non-negative")
        if self.stability is not None and not 0.0 <= self.stability <= 1.0:
            raise ValueError("stability must be between zero and one")
        if self.language is not None and not self.language.strip():
            raise ValueError("language cannot be blank")


__all__ = ("SpeechObservation", "TranscriptEvent", "TranscriptKind")
