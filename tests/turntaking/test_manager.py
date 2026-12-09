from voicepatch.contracts import AudioFormat, AudioFrame, SampleFormat, SpeechObservation
from voicepatch.testing import DeterministicIdentifierSource
from voicepatch.turntaking import (
    SpeechPaused,
    SpeechResumed,
    SpeechStarted,
    TurnEvent,
    TurnManager,
    UtteranceCommitted,
)

AUDIO_FORMAT = AudioFormat(sample_rate_hz=16_000)


def _frame(sequence: int) -> AudioFrame:
    return AudioFrame(
        data=b"\x00\x00" * 320,
        sample_rate_hz=AUDIO_FORMAT.sample_rate_hz,
        channels=AUDIO_FORMAT.channels,
        sample_format=SampleFormat.PCM_S16LE,
        timestamp_ns=sequence * 20_000_000,
        sequence=sequence,
    )


def _manager() -> TurnManager:
    return TurnManager(
        AUDIO_FORMAT,
        DeterministicIdentifierSource(),
        start_threshold=0.7,
        end_threshold=0.3,
        start_confirmation_ms=60,
        pause_notification_ms=40,
        utterance_endpoint_ms=100,
        pre_roll_ms=100,
    )


def _observe(
    manager: TurnManager,
    sequence: int,
    probability: float,
    *,
    output_active: bool = False,
) -> tuple[tuple[int, ...], tuple[TurnEvent, ...]]:
    frame = _frame(sequence)
    decision = manager.observe(
        frame,
        SpeechObservation(
            timestamp_ns=frame.timestamp_ns,
            speech_probability=probability,
        ),
        output_active=output_active,
    )
    return tuple(item.sequence for item in decision.stt_frames), decision.events


def test_short_noise_burst_does_not_create_an_utterance() -> None:
    manager = _manager()

    decisions = [
        _observe(manager, 0, 0.9),
        _observe(manager, 1, 0.9),
        _observe(manager, 2, 0.1),
    ]
    finished = manager.finish()

    assert all(frames == () and events == () for frames, events in decisions)
    assert finished.events == ()


def test_confirmed_speech_pauses_resumes_and_commits_once() -> None:
    manager = _manager()
    events: list[TurnEvent] = []
    routed_sequences: list[int] = []
    probabilities = [
        0.1,
        0.9,
        0.9,
        0.9,
        0.9,
        0.1,
        0.1,
        0.9,
        0.9,
        0.9,
        0.1,
        0.1,
        0.1,
        0.1,
        0.1,
    ]

    for sequence, probability in enumerate(probabilities):
        frames, emitted = _observe(manager, sequence, probability)
        routed_sequences.extend(frames)
        events.extend(emitted)
    committed = events[-1]
    finished = manager.finish()

    assert [type(event) for event in events] == [
        SpeechStarted,
        SpeechPaused,
        SpeechResumed,
        SpeechPaused,
        UtteranceCommitted,
    ]
    assert len({event.utterance_id for event in events}) == 1
    assert routed_sequences == list(range(15))
    assert isinstance(committed, UtteranceCommitted)
    assert committed.speech_started_at_ns == 20_000_000
    assert committed.speech_ended_at_ns == 200_000_000
    assert committed.committed_at_ns == 300_000_000
    assert finished.events == ()


def test_barge_in_is_signalled_only_after_speech_confirmation() -> None:
    manager = _manager()

    first = _observe(manager, 0, 0.9, output_active=True)
    second = _observe(manager, 1, 0.9, output_active=True)
    third = _observe(manager, 2, 0.9, output_active=True)
    started = third[1][0]

    assert first[1] == ()
    assert second[1] == ()
    assert len(third[1]) == 1
    assert isinstance(started, SpeechStarted)
    assert started.barge_in is True
