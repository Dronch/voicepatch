import asyncio
from collections.abc import Callable
from uuid import uuid4

import pytest

from voicepatch import (
    SessionRuntime,
    SessionRuntimeConfig,
    SessionRuntimeDependencies,
    STTInputMode,
)
from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    BackendSubscription,
    ConnectionId,
    ConversationId,
    ErrorCode,
    NegotiatedCapabilities,
    SampleFormat,
    SessionContext,
    SessionId,
    SpeechObservation,
    TranscriptEvent,
    TranscriptKind,
    UserUtteranceCommittedEvent,
)
from voicepatch.testing import (
    AsyncGate,
    AsyncOperationScenario,
    AsyncStreamScenario,
    DeterministicIdentifierSource,
    FakeBackendProvider,
    FakeMediaTransport,
    FakeSTTProvider,
    FakeTTSProvider,
    FakeVADProvider,
    InMemoryLedgerStore,
    ManualClock,
    RecordingEventJournal,
)

AUDIO_FORMAT = AudioFormat(sample_rate_hz=16_000)


def _frame(sequence: int, *, discontinuity: bool = False) -> AudioFrame:
    return AudioFrame(
        data=b"\x00\x00" * 320,
        sample_rate_hz=AUDIO_FORMAT.sample_rate_hz,
        channels=AUDIO_FORMAT.channels,
        sample_format=SampleFormat.PCM_S16LE,
        timestamp_ns=sequence * 20_000_000,
        sequence=sequence,
        discontinuity=discontinuity,
    )


def _config(
    mode: STTInputMode,
    *,
    capacity_ms: int = 100,
    max_overflows: int = 3,
    transcript_capacity_chars: int = 4_096,
) -> SessionRuntimeConfig:
    return SessionRuntimeConfig(
        input_audio_format=AUDIO_FORMAT,
        output_audio_format=AudioFormat(sample_rate_hz=24_000),
        stt_input_mode=mode,
        vad_start_threshold=0.7,
        vad_end_threshold=0.3,
        speech_start_confirmation_ms=80,
        pause_notification_ms=300,
        utterance_endpoint_ms=700,
        pre_roll_ms=min(40, capacity_ms),
        control_queue_capacity=16,
        command_result_cache_capacity=32,
        transcript_buffer_capacity_chars=transcript_capacity_chars,
        inbound_audio_queue_capacity_ms=capacity_ms,
        outbound_audio_queue_capacity_ms=400,
        max_consecutive_audio_overflows=max_overflows,
        operation_timeout_ms=1_000,
        shutdown_timeout_ms=2_000,
    )


def _context() -> SessionContext:
    return SessionContext(
        session_id=SessionId(uuid4()),
        conversation_id=ConversationId(uuid4()),
        connection_id=ConnectionId(uuid4()),
    )


def _runtime(
    frames: list[AudioFrame],
    probabilities: list[float],
    config: SessionRuntimeConfig,
    *,
    stream_end: AsyncOperationScenario | None = None,
    transcript_events: tuple[TranscriptEvent, ...] = (),
) -> tuple[SessionRuntime, FakeBackendProvider, FakeVADProvider, FakeSTTProvider]:
    context = _context()
    backend = FakeBackendProvider()
    vad = FakeVADProvider(
        SpeechObservation(
            timestamp_ns=index * 20_000_000,
            speech_probability=probability,
        )
        for index, probability in enumerate(probabilities)
    )
    stt = FakeSTTProvider(AsyncStreamScenario(transcript_events))
    runtime = SessionRuntime(
        context,
        NegotiatedCapabilities(),
        config,
        SessionRuntimeDependencies(
            transport=FakeMediaTransport(AsyncStreamScenario(frames, end=stream_end)),
            backend_provider=backend,
            vad_provider=vad,
            stt_provider=stt,
            tts_provider=FakeTTSProvider(),
            ledger_store=InMemoryLedgerStore(),
            event_journal=RecordingEventJournal(),
            clock=ManualClock(),
            identifiers=DeterministicIdentifierSource(),
        ),
        subscriptions=(BackendSubscription.USER_SPEECH_STARTED,),
    )
    return runtime, backend, vad, stt


async def _wait_until(predicate: Callable[[], bool]) -> None:
    for _ in range(100):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition did not become true")


@pytest.mark.asyncio
async def test_continuous_input_preserves_frame_order_for_vad_and_stt() -> None:
    frames = [_frame(sequence) for sequence in range(3)]
    runtime, _, vad, stt = _runtime(
        frames,
        [0.1, 0.8, 0.2],
        _config(STTInputMode.CONTINUOUS),
    )
    running = asyncio.create_task(runtime.run())
    await runtime.wait_started()
    await _wait_until(lambda: stt.sessions[0].input_finished)
    await runtime.request_shutdown()
    await running

    assert vad.sessions[0].observed_frames == frames
    assert stt.sessions[0].written_frames == frames


@pytest.mark.asyncio
async def test_isolated_overflow_marks_discontinuity_for_each_slow_consumer() -> None:
    runtime, _, vad, stt = _runtime(
        [_frame(sequence) for sequence in range(3)],
        [0.1, 0.1],
        _config(STTInputMode.CONTINUOUS, capacity_ms=40),
    )
    running = asyncio.create_task(runtime.run())
    await runtime.wait_started()
    await _wait_until(lambda: stt.sessions[0].input_finished)
    await runtime.request_shutdown()
    await running

    assert [frame.sequence for frame in vad.sessions[0].observed_frames] == [1, 2]
    assert [frame.sequence for frame in stt.sessions[0].written_frames] == [1, 2]
    assert vad.sessions[0].observed_frames[0].discontinuity
    assert stt.sessions[0].written_frames[0].discontinuity


@pytest.mark.asyncio
async def test_vad_gated_input_supplies_pre_roll_before_speech() -> None:
    runtime, backend, _, stt = _runtime(
        [_frame(sequence) for sequence in range(5)],
        [0.1, 0.9, 0.9, 0.9, 0.9],
        _config(STTInputMode.VAD_GATED),
    )
    running = asyncio.create_task(runtime.run())
    await runtime.wait_started()
    await _wait_until(lambda: stt.sessions[0].input_finished)
    await runtime.request_shutdown()
    await running

    assert [frame.sequence for frame in stt.sessions[0].written_frames] == [3, 4]
    assert [event.type for event in backend.sessions[0].sent_events] == [
        "session.started",
        "user.speech.started",
        "session.closed",
    ]


@pytest.mark.asyncio
async def test_acoustic_commit_materializes_accumulated_final_chunks() -> None:
    runtime, backend, _, stt = _runtime(
        [_frame(sequence) for sequence in range(5)],
        [0.1, 0.9, 0.9, 0.9, 0.9],
        _config(STTInputMode.VAD_GATED),
        transcript_events=(
            TranscriptEvent(
                text="hello",
                kind=TranscriptKind.FINAL,
                revision=0,
                timestamp_ns=60_000_000,
                language="en",
            ),
            TranscriptEvent(
                text="world",
                kind=TranscriptKind.FINAL,
                revision=1,
                timestamp_ns=80_000_000,
                language="en",
            ),
        ),
    )
    running = asyncio.create_task(runtime.run())
    await runtime.wait_started()
    await _wait_until(lambda: stt.sessions[0].input_finished)
    await runtime.request_shutdown()
    await running

    committed = [
        event
        for event in backend.sessions[0].sent_events
        if isinstance(event, UserUtteranceCommittedEvent)
    ]
    assert len(committed) == 1
    assert committed[0].text == "hello world"
    assert committed[0].final_revision == 1
    assert committed[0].language == "en"
    assert stt.sessions[0].recognition_epoch_count == 1


@pytest.mark.asyncio
async def test_transcript_buffer_overflow_fails_the_session() -> None:
    runtime, backend, _, _ = _runtime(
        [],
        [],
        _config(STTInputMode.CONTINUOUS, transcript_capacity_chars=5),
        transcript_events=(
            TranscriptEvent(
                text="too long",
                kind=TranscriptKind.FINAL,
                revision=0,
                timestamp_ns=0,
            ),
        ),
    )

    state = await runtime.run()

    closed = backend.sessions[0].sent_events[-1]
    assert state.terminal_error is not None
    assert state.terminal_error.code is ErrorCode.RESOURCE_EXHAUSTED
    assert closed.type == "session.closed"
    assert closed.error is not None
    assert closed.error.code is ErrorCode.RESOURCE_EXHAUSTED


@pytest.mark.asyncio
async def test_shutdown_finishes_confirmed_speech_and_cancels_live_media_input() -> None:
    stream_gate = AsyncGate()
    runtime, backend, _, _ = _runtime(
        [_frame(sequence) for sequence in range(4)],
        [0.9] * 4,
        _config(STTInputMode.VAD_GATED),
        stream_end=AsyncOperationScenario(gate=stream_gate),
    )
    running = asyncio.create_task(runtime.run())
    await runtime.wait_started()
    await stream_gate.wait_until_entered()
    await _wait_until(
        lambda: any(
            event.type == "user.speech.started" for event in backend.sessions[0].sent_events
        )
    )

    await runtime.request_shutdown()
    state = await running

    assert state.user_speech.utterance_id is None
    assert backend.sessions[0].sent_events[-1].type == "session.closed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("frames", "config", "expected_code"),
    [
        (
            [_frame(sequence) for sequence in range(3)],
            _config(STTInputMode.CONTINUOUS, capacity_ms=20, max_overflows=2),
            ErrorCode.RESOURCE_EXHAUSTED,
        ),
        (
            [_frame(0), _frame(2)],
            _config(STTInputMode.CONTINUOUS),
            ErrorCode.PROTOCOL_ERROR,
        ),
    ],
)
async def test_invalid_or_repeatedly_overloaded_input_fails_the_session(
    frames: list[AudioFrame],
    config: SessionRuntimeConfig,
    expected_code: ErrorCode,
) -> None:
    runtime, backend, vad, stt = _runtime(frames, [0.1] * len(frames), config)

    state = await runtime.run()

    closed = backend.sessions[0].sent_events[-1]
    assert state.terminal_error is not None
    assert state.terminal_error.code is expected_code
    assert closed.type == "session.closed"
    assert closed.error is not None
    assert closed.error.code is expected_code
    assert backend.sessions[0].closed
    assert vad.sessions[0].closed
    assert stt.sessions[0].closed
    assert not runtime.running
