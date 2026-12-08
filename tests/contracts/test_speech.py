import pytest

from voicepatch.contracts import SpeechObservation, TranscriptEvent, TranscriptKind


def test_speech_observation_rejects_invalid_probability() -> None:
    with pytest.raises(ValueError):
        SpeechObservation(timestamp_ns=0, speech_probability=1.1)


def test_transcript_event_rejects_invalid_stability() -> None:
    with pytest.raises(ValueError):
        TranscriptEvent(
            text="hello",
            kind=TranscriptKind.PARTIAL,
            revision=1,
            timestamp_ns=0,
            stability=-0.1,
        )
