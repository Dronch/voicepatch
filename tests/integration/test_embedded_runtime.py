import asyncio
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass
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
    CommandStatus,
    ConnectionId,
    ContentFormat,
    ConversationId,
    GenerationFinishCommand,
    GenerationId,
    GenerationOutcome,
    GenerationOutcomeEvent,
    GenerationSegmentCommand,
    GenerationStartCommand,
    MessageId,
    NegotiatedCapabilities,
    PlaybackOutcome,
    PlaybackOutcomeEvent,
    PlaybackStage,
    SampleFormat,
    SegmentId,
    SessionContext,
    SessionId,
    SpeechObservation,
    SpeechSegment,
    TranscriptEvent,
    TranscriptKind,
    TurnId,
    UserTranscriptPartialEvent,
    UserUtteranceCommittedEvent,
)
from voicepatch.runtime.state import SessionLifecycle
from voicepatch.testing import (
    AsyncGate,
    AsyncOperationScenario,
    AsyncStreamScenario,
    DeterministicIdentifierSource,
    FakeBackendProvider,
    FakeMediaTransport,
    FakeSTTProvider,
    FakeTTSGenerationScenario,
    FakeTTSProvider,
    FakeVADProvider,
    InMemoryLedgerStore,
    ManualClock,
    RecordingEventJournal,
)

INPUT_FORMAT = AudioFormat(sample_rate_hz=16_000)
OUTPUT_FORMAT = AudioFormat(sample_rate_hz=24_000)


@dataclass(frozen=True, slots=True)
class _ScenarioEvidence:
    event_types: tuple[str, ...]
    ledger_stages: tuple[PlaybackStage, ...]
    journal_types: tuple[str, ...]


def _config() -> SessionRuntimeConfig:
    return SessionRuntimeConfig(
        input_audio_format=INPUT_FORMAT,
        output_audio_format=OUTPUT_FORMAT,
        stt_input_mode=STTInputMode.CONTINUOUS,
        vad_start_threshold=0.7,
        vad_end_threshold=0.3,
        speech_start_confirmation_ms=40,
        pause_notification_ms=40,
        utterance_endpoint_ms=60,
        pre_roll_ms=40,
        control_queue_capacity=32,
        command_result_cache_capacity=16,
        transcript_buffer_capacity_chars=4_096,
        inbound_audio_queue_capacity_ms=200,
        outbound_audio_queue_capacity_ms=100,
        max_consecutive_audio_overflows=3,
        operation_timeout_ms=1_000,
        shutdown_timeout_ms=2_000,
    )


def _context() -> SessionContext:
    return SessionContext(
        session_id=SessionId(uuid4()),
        conversation_id=ConversationId(uuid4()),
        connection_id=ConnectionId(uuid4()),
    )


def _input_frame(sequence: int) -> AudioFrame:
    return AudioFrame(
        data=b"\x00\x00" * 320,
        sample_rate_hz=INPUT_FORMAT.sample_rate_hz,
        channels=INPUT_FORMAT.channels,
        sample_format=SampleFormat.PCM_S16LE,
        timestamp_ns=sequence * 20_000_000,
        sequence=sequence,
    )


def _output_frame(sequence: int = 0) -> AudioFrame:
    return AudioFrame(
        data=b"\x00\x00" * 480,
        sample_rate_hz=OUTPUT_FORMAT.sample_rate_hz,
        channels=OUTPUT_FORMAT.channels,
        sample_format=SampleFormat.PCM_S16LE,
        timestamp_ns=sequence * 20_000_000,
        sequence=sequence,
    )


def _commands(
    context: SessionContext,
) -> tuple[
    GenerationStartCommand,
    GenerationSegmentCommand,
    GenerationFinishCommand,
]:
    generation_id = GenerationId(uuid4())
    turn_id = TurnId(uuid4())
    start = GenerationStartCommand(
        message_id=MessageId(uuid4()),
        session_id=context.session_id,
        turn_id=turn_id,
        generation_id=generation_id,
    )
    segment = GenerationSegmentCommand(
        message_id=MessageId(uuid4()),
        session_id=context.session_id,
        turn_id=turn_id,
        generation_id=generation_id,
        segment=SpeechSegment(
            segment_id=SegmentId(uuid4()),
            index=0,
            content="Hello back",
            format=ContentFormat.PLAIN_TEXT,
        ),
    )
    finish = GenerationFinishCommand(
        message_id=MessageId(uuid4()),
        session_id=context.session_id,
        turn_id=turn_id,
        generation_id=generation_id,
    )
    return start, segment, finish


def _speech_observations() -> tuple[SpeechObservation, ...]:
    return tuple(
        SpeechObservation(
            timestamp_ns=sequence * 20_000_000,
            speech_probability=probability,
        )
        for sequence, probability in enumerate((0.9, 0.9, 0.1, 0.1, 0.1))
    )


async def _wait_until(predicate: Callable[[], bool]) -> None:
    for _ in range(200):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition did not become true")


def _owned_task_names(context: SessionContext) -> list[str]:
    prefix = f"voicepatch:{context.session_id}:"
    return [task.get_name() for task in asyncio.all_tasks() if task.get_name().startswith(prefix)]


async def _run_normal_flow() -> _ScenarioEvidence:
    context = _context()
    command_gate = AsyncGate()
    commands = _commands(context)
    backend = FakeBackendProvider(
        AsyncStreamScenario(
            commands,
            start=AsyncOperationScenario(gate=command_gate),
        )
    )
    transport = FakeMediaTransport(
        AsyncStreamScenario(tuple(_input_frame(sequence) for sequence in range(5)))
    )
    vad = FakeVADProvider(_speech_observations())
    stt = FakeSTTProvider(
        AsyncStreamScenario(
            (
                TranscriptEvent(
                    text="Hello",
                    kind=TranscriptKind.FINAL,
                    revision=0,
                    timestamp_ns=40_000_000,
                    language="en",
                ),
            )
        )
    )
    tts = FakeTTSProvider(
        (FakeTTSGenerationScenario(audio=AsyncStreamScenario((_output_frame(),))),)
    )
    ledger = InMemoryLedgerStore()
    journal = RecordingEventJournal()
    runtime = SessionRuntime(
        context,
        NegotiatedCapabilities(),
        _config(),
        SessionRuntimeDependencies(
            transport=transport,
            backend_provider=backend,
            vad_provider=vad,
            stt_provider=stt,
            tts_provider=tts,
            ledger_store=ledger,
            event_journal=journal,
            clock=ManualClock(),
            identifiers=DeterministicIdentifierSource(),
        ),
        subscriptions=(
            BackendSubscription.USER_SPEECH_STARTED,
            BackendSubscription.USER_SPEECH_PAUSED,
        ),
    )
    running = asyncio.create_task(runtime.run())
    await runtime.wait_started()
    await _wait_until(
        lambda: any(
            isinstance(event, UserUtteranceCommittedEvent)
            for event in backend.sessions[0].sent_events
        )
    )
    command_gate.release()
    await _wait_until(
        lambda: any(
            isinstance(event, GenerationOutcomeEvent) for event in backend.sessions[0].sent_events
        )
    )

    await runtime.request_shutdown()
    state = await running

    assert state.lifecycle is SessionLifecycle.TERMINATED
    assert [result.status for result in backend.sessions[0].sent_results] == [
        CommandStatus.ACCEPTED,
        CommandStatus.ACCEPTED,
        CommandStatus.ACCEPTED,
    ]
    assert transport.sent_audio == [_output_frame()]
    assert all(
        resource.closed
        for resource in (
            backend.sessions[0],
            vad.sessions[0],
            stt.sessions[0],
            tts.sessions[0],
            transport,
        )
    )
    assert ledger.flushed_sessions == [context.session_id]
    assert journal.flushed_sessions == [context.session_id]
    assert _owned_task_names(context) == []
    return _ScenarioEvidence(
        event_types=tuple(event.type for event in backend.sessions[0].sent_events),
        ledger_stages=tuple(record.stage for record in ledger.records),
        journal_types=tuple(record.type for record in journal.records),
    )


class _SplitAudioStream(AsyncStreamScenario[AudioFrame]):
    def __init__(self, frames: tuple[AudioFrame, ...], tail_gate: AsyncGate) -> None:
        super().__init__()
        self._frames = frames
        self._tail_gate = tail_gate

    async def iterate(self) -> AsyncGenerator[AudioFrame, None]:
        for frame in self._frames[:2]:
            yield frame
        await self._tail_gate.wait()
        for frame in self._frames[2:]:
            yield frame


@pytest.mark.asyncio
async def test_normal_flow_is_complete_and_deterministically_ordered() -> None:
    first = await _run_normal_flow()
    second = await _run_normal_flow()

    assert first == second
    assert first.event_types == (
        "session.started",
        "user.speech.started",
        "user.speech.paused",
        "user.utterance.committed",
        "generation.outcome",
        "session.closed",
    )
    assert first.ledger_stages == (
        PlaybackStage.GENERATED,
        PlaybackStage.SYNTHESIZED,
        PlaybackStage.QUEUED,
        PlaybackStage.SENT,
        PlaybackStage.ESTIMATED_PLAYED,
    )
    assert first.journal_types == (
        "session.started",
        "user.speech.started",
        "user.speech.paused",
        "user.utterance.committed",
        "generation.start",
        "command.result",
        "generation.segment",
        "command.result",
        "generation.finish",
        "command.result",
        "generation.outcome",
        "session.closed",
    )


@pytest.mark.asyncio
async def test_partial_transcript_is_emitted_for_negotiated_subscription() -> None:
    context = _context()
    tail_gate = AsyncGate()
    transcript_gate = AsyncGate()
    backend = FakeBackendProvider()
    transport = FakeMediaTransport(
        _SplitAudioStream(
            tuple(_input_frame(sequence) for sequence in range(5)),
            tail_gate,
        )
    )
    vad = FakeVADProvider(_speech_observations())
    stt = FakeSTTProvider(
        AsyncStreamScenario(
            (
                TranscriptEvent(
                    text="Hel",
                    kind=TranscriptKind.PARTIAL,
                    revision=0,
                    timestamp_ns=40_000_000,
                    stability=0.8,
                    language="en",
                ),
            ),
            start=AsyncOperationScenario(gate=transcript_gate),
        )
    )
    runtime = SessionRuntime(
        context,
        NegotiatedCapabilities(effective={"events.user.transcript.partial": True}),
        _config(),
        SessionRuntimeDependencies(
            transport=transport,
            backend_provider=backend,
            vad_provider=vad,
            stt_provider=stt,
            tts_provider=FakeTTSProvider(),
            ledger_store=InMemoryLedgerStore(),
            event_journal=RecordingEventJournal(),
            clock=ManualClock(),
            identifiers=DeterministicIdentifierSource(),
        ),
        subscriptions=(
            BackendSubscription.USER_SPEECH_STARTED,
            BackendSubscription.USER_TRANSCRIPT_PARTIAL,
        ),
    )
    running = asyncio.create_task(runtime.run())
    await runtime.wait_started()
    await tail_gate.wait_until_entered()
    await _wait_until(
        lambda: any(
            event.type == "user.speech.started" for event in backend.sessions[0].sent_events
        )
    )

    transcript_gate.release()
    await _wait_until(
        lambda: any(
            isinstance(event, UserTranscriptPartialEvent)
            for event in backend.sessions[0].sent_events
        )
    )
    tail_gate.release()
    await _wait_until(
        lambda: any(
            isinstance(event, UserUtteranceCommittedEvent)
            for event in backend.sessions[0].sent_events
        )
    )
    await runtime.request_shutdown()
    await running

    events = backend.sessions[0].sent_events
    partial = next(event for event in events if isinstance(event, UserTranscriptPartialEvent))
    committed = next(event for event in events if isinstance(event, UserUtteranceCommittedEvent))

    assert partial.text == "Hel"
    assert partial.revision == 0
    assert committed.text == "Hel"
    assert events.index(partial) < events.index(committed)


@pytest.mark.asyncio
async def test_confirmed_speech_interrupts_embedded_playback_and_cleans_up() -> None:
    context = _context()
    input_gate = AsyncGate()
    synthesis_gate = AsyncGate()
    commands = _commands(context)
    backend = FakeBackendProvider(AsyncStreamScenario(commands))
    transport = FakeMediaTransport(
        AsyncStreamScenario(
            tuple(_input_frame(sequence) for sequence in range(5)),
            start=AsyncOperationScenario(gate=input_gate),
        )
    )
    vad = FakeVADProvider(_speech_observations())
    stt = FakeSTTProvider(
        AsyncStreamScenario(
            (
                TranscriptEvent(
                    text="Stop",
                    kind=TranscriptKind.FINAL,
                    revision=0,
                    timestamp_ns=40_000_000,
                ),
            )
        )
    )
    tts = FakeTTSProvider(
        (
            FakeTTSGenerationScenario(
                audio=AsyncStreamScenario(
                    (_output_frame(),),
                    end=AsyncOperationScenario(gate=synthesis_gate),
                )
            ),
        )
    )
    ledger = InMemoryLedgerStore()
    runtime = SessionRuntime(
        context,
        NegotiatedCapabilities(),
        _config(),
        SessionRuntimeDependencies(
            transport=transport,
            backend_provider=backend,
            vad_provider=vad,
            stt_provider=stt,
            tts_provider=tts,
            ledger_store=ledger,
            event_journal=RecordingEventJournal(),
            clock=ManualClock(),
            identifiers=DeterministicIdentifierSource(),
        ),
    )
    running = asyncio.create_task(runtime.run())
    await runtime.wait_started()
    await _wait_until(lambda: transport.sent_audio == [_output_frame()])
    input_gate.release()
    await _wait_until(
        lambda: any(
            isinstance(event, GenerationOutcomeEvent) for event in backend.sessions[0].sent_events
        )
    )
    await _wait_until(
        lambda: any(
            isinstance(event, UserUtteranceCommittedEvent)
            for event in backend.sessions[0].sent_events
        )
    )

    await runtime.request_shutdown()
    state = await running

    events = backend.sessions[0].sent_events
    playback = [event for event in events if isinstance(event, PlaybackOutcomeEvent)]
    generation = [event for event in events if isinstance(event, GenerationOutcomeEvent)]
    assert state.lifecycle is SessionLifecycle.TERMINATED
    assert transport.break_count == 1
    assert transport.sent_audio == [_output_frame()]
    assert tts.sessions[0].generations[0].cancelled
    assert len(playback) == 1
    assert playback[0].outcome is PlaybackOutcome.INTERRUPTED
    assert playback[0].played_sample_count == 480
    assert len(generation) == 1
    assert generation[0].outcome is GenerationOutcome.CANCELLED
    assert events.index(playback[0]) < events.index(generation[0])
    assert [
        record.played_sample_count
        for record in ledger.records
        if record.stage is PlaybackStage.ESTIMATED_PLAYED
    ] == [480]
    assert all(
        resource.closed
        for resource in (
            backend.sessions[0],
            vad.sessions[0],
            stt.sessions[0],
            tts.sessions[0],
            transport,
        )
    )
    assert _owned_task_names(context) == []
