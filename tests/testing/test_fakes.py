import asyncio
from collections.abc import AsyncIterator
from uuid import uuid4

import pytest

from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    ConnectionId,
    ContentFormat,
    ConversationId,
    EventId,
    GenerationId,
    GenerationStartCommand,
    MessageId,
    NegotiatedCapabilities,
    PlaybackLedgerRecord,
    PlaybackStage,
    SampleFormat,
    SegmentId,
    SessionContext,
    SessionId,
    SessionStartedEvent,
    SpeechObservation,
    SpeechSegment,
    TranscriptEvent,
    TranscriptKind,
    TTSRequest,
    TurnId,
)
from voicepatch.ports import (
    AudioResamplerFactory,
    BackendProvider,
    EventJournal,
    LedgerStore,
    MediaTransport,
    STTProvider,
    TTSProvider,
    VADProvider,
)
from voicepatch.testing import (
    AsyncGate,
    AsyncOperationScenario,
    AsyncStreamScenario,
    FakeBackendProvider,
    FakeMediaTransport,
    FakeSTTProvider,
    FakeTTSGenerationScenario,
    FakeTTSProvider,
    FakeVADProvider,
    InMemoryLedgerStore,
    NoOpEventJournal,
    PassthroughResamplerFactory,
    RecordingEventJournal,
)

AUDIO_FORMAT = AudioFormat(sample_rate_hz=16_000)


def _frame(sequence: int = 0) -> AudioFrame:
    return AudioFrame(
        data=b"\x00\x00" * 320,
        sample_rate_hz=AUDIO_FORMAT.sample_rate_hz,
        channels=AUDIO_FORMAT.channels,
        sample_format=SampleFormat.PCM_S16LE,
        timestamp_ns=sequence * 20_000_000,
        sequence=sequence,
    )


def _context() -> SessionContext:
    return SessionContext(
        session_id=SessionId(uuid4()),
        conversation_id=ConversationId(uuid4()),
        connection_id=ConnectionId(uuid4()),
    )


async def _collect[T](items: AsyncIterator[T]) -> list[T]:
    return [item async for item in items]


def _require_port_conformance(
    media: MediaTransport,
    vad: VADProvider,
    stt: STTProvider,
    tts: TTSProvider,
    backend: BackendProvider,
    resampler: AudioResamplerFactory,
    ledger: LedgerStore,
    journal: EventJournal,
) -> None:
    return None


@pytest.mark.asyncio
async def test_fake_media_uses_explicit_gate_and_stream_error() -> None:
    gate = AsyncGate()
    stream_error = RuntimeError("incoming audio failed")
    media = FakeMediaTransport(
        AsyncStreamScenario((_frame(),), end=AsyncOperationScenario(error=stream_error)),
        send=AsyncOperationScenario(gate=gate),
    )

    send = asyncio.create_task(media.send_audio(_frame(1)))
    await gate.wait_until_entered()
    sent_while_blocked = list(media.sent_audio)
    gate.release()
    await send
    sent_after_release = list(media.sent_audio)
    incoming = media.incoming_audio()
    first_incoming = await anext(incoming)
    with pytest.raises(RuntimeError, match="incoming audio failed"):
        await anext(incoming)

    assert sent_while_blocked == []
    assert sent_after_release == [_frame(1)]
    assert first_incoming == _frame()


@pytest.mark.asyncio
async def test_fake_tts_cancel_stops_blocked_audio_stream() -> None:
    gate = AsyncGate()
    provider = FakeTTSProvider(
        (
            FakeTTSGenerationScenario(
                audio=AsyncStreamScenario(end=AsyncOperationScenario(gate=gate)),
            ),
        )
    )
    context = _context()
    session = await provider.open_session(context)
    generation = await session.start_generation(
        TTSRequest(
            generation_id=GenerationId(uuid4()),
            turn_id=TurnId(uuid4()),
            segment=SpeechSegment(
                segment_id=SegmentId(uuid4()),
                index=0,
                content="hello",
                format=ContentFormat.PLAIN_TEXT,
            ),
            output_format=AUDIO_FORMAT,
        )
    )
    audio = asyncio.create_task(_collect(generation.audio()))
    await gate.wait_until_entered()

    await generation.cancel()
    collected_audio = await audio

    assert collected_audio == []


@pytest.mark.asyncio
async def test_fake_providers_follow_scripts_and_track_lifecycle() -> None:
    context = _context()
    frame = _frame()
    observation = SpeechObservation(timestamp_ns=0, speech_probability=0.9)
    transcript = TranscriptEvent(
        text="hello",
        kind=TranscriptKind.FINAL,
        revision=0,
        timestamp_ns=20_000_000,
    )
    command = GenerationStartCommand(
        message_id=MessageId(uuid4()),
        session_id=context.session_id,
        turn_id=TurnId(uuid4()),
        generation_id=GenerationId(uuid4()),
    )
    event = SessionStartedEvent(
        event_id=EventId(uuid4()),
        session_id=context.session_id,
        occurred_at_ns=0,
    )
    segment = SpeechSegment(
        segment_id=SegmentId(uuid4()),
        index=0,
        content="hello",
        format=ContentFormat.PLAIN_TEXT,
    )
    tts_request = TTSRequest(
        generation_id=command.generation_id,
        turn_id=command.turn_id,
        segment=segment,
        output_format=AUDIO_FORMAT,
    )

    media = FakeMediaTransport(AsyncStreamScenario((frame,)))
    vad = FakeVADProvider((observation,))
    stt = FakeSTTProvider(AsyncStreamScenario((transcript,)))
    tts = FakeTTSProvider((FakeTTSGenerationScenario(audio=AsyncStreamScenario((frame,))),))
    backend = FakeBackendProvider(AsyncStreamScenario((command,)))
    resampler = PassthroughResamplerFactory()
    ledger = InMemoryLedgerStore()
    journal = RecordingEventJournal()
    _require_port_conformance(
        media,
        vad,
        stt,
        tts,
        backend,
        resampler,
        ledger,
        journal,
    )

    incoming_audio = await _collect(media.incoming_audio())
    await media.break_playback()

    vad_session = await vad.open_session(context, AUDIO_FORMAT)
    observed = await vad_session.observe(frame)

    stt_session = await stt.open_session(context, AUDIO_FORMAT, language="en")
    await stt_session.write(frame)
    await stt_session.finish_input()
    transcript_events = await _collect(stt_session.events())

    tts_session = await tts.open_session(context)
    generation = await tts_session.start_generation(tts_request)
    generated_audio = await _collect(generation.audio())
    await generation.cancel()

    backend_session = await backend.open_session(context, NegotiatedCapabilities())
    await backend_session.send_event(event)
    backend_commands = await _collect(backend_session.commands())

    await generation.aclose()
    await tts_session.aclose()
    await stt_session.aclose()
    await vad_session.aclose()
    await backend_session.aclose()
    await media.aclose()

    assert incoming_audio == [frame]
    assert observed == observation
    assert transcript_events == [transcript]
    assert generated_audio == [frame]
    assert backend_commands == [command]
    assert media.break_count == 1
    assert generation.cancelled
    assert generation.close_count == 1
    assert stt_session.written_frames == [frame]
    assert stt_session.input_finished
    assert vad_session.observed_frames == [frame]
    assert backend_session.sent_events == [event]
    assert all(
        resource.closed
        for resource in (
            generation,
            tts_session,
            stt_session,
            vad_session,
            backend_session,
            media,
        )
    )


@pytest.mark.asyncio
async def test_memory_adapters_and_passthrough_resampler_record_boundary_data() -> None:
    context = _context()
    segment = SpeechSegment(
        segment_id=SegmentId(uuid4()),
        index=0,
        content="hello",
        format=ContentFormat.PLAIN_TEXT,
    )
    record = PlaybackLedgerRecord(
        session_id=context.session_id,
        turn_id=TurnId(uuid4()),
        generation_id=GenerationId(uuid4()),
        segment=segment,
        stage=PlaybackStage.GENERATED,
        recorded_at_ns=0,
    )
    event = SessionStartedEvent(
        event_id=EventId(uuid4()),
        session_id=context.session_id,
        occurred_at_ns=0,
    )
    ledger = InMemoryLedgerStore()
    journal = RecordingEventJournal()
    no_op_journal = NoOpEventJournal()

    await ledger.append(record)
    await ledger.flush(context.session_id)
    await journal.append(event)
    await journal.flush(context.session_id)
    await no_op_journal.append(event)
    await no_op_journal.flush(context.session_id)

    resampler = PassthroughResamplerFactory().create(AUDIO_FORMAT, AUDIO_FORMAT)
    processed = resampler.process(_frame())
    flushed = resampler.flush()
    await ledger.aclose()
    await journal.aclose()
    await no_op_journal.aclose()

    with pytest.raises(ValueError, match="identical formats"):
        PassthroughResamplerFactory().create(
            AUDIO_FORMAT,
            AudioFormat(sample_rate_hz=24_000),
        )

    assert processed == (_frame(),)
    assert flushed == ()
    assert ledger.records == [record]
    assert ledger.flushed_sessions == [context.session_id]
    assert journal.records == [event]
    assert journal.flushed_sessions == [context.session_id]
    assert ledger.closed and journal.closed and no_op_journal.closed
