import asyncio
import contextlib
from collections.abc import Callable
from uuid import uuid4

import pytest

from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    ConnectionId,
    ContentFormat,
    ConversationId,
    ErrorCode,
    ErrorScope,
    GenerationId,
    GenerationOutcome,
    PlaybackAccuracy,
    PlaybackStage,
    SampleFormat,
    SegmentId,
    SessionContext,
    SessionId,
    SpeechSegment,
    TurnId,
)
from voicepatch.runtime.playback import PlaybackRuntime
from voicepatch.runtime.reducer import (
    FinishGeneration,
    GenerationTerminated,
    InterruptGeneration,
    StartGeneration,
    SynthesizeSegment,
)
from voicepatch.testing import (
    AsyncGate,
    AsyncOperationScenario,
    AsyncStreamScenario,
    DeterministicIdentifierSource,
    FakeMediaTransport,
    FakeTTSGenerationScenario,
    FakeTTSProvider,
    InMemoryLedgerStore,
    ManualClock,
    TelemetryRecorder,
)

OUTPUT_FORMAT = AudioFormat(sample_rate_hz=24_000)


def _frame(sequence: int) -> AudioFrame:
    return AudioFrame(
        data=b"\x00\x00" * 480,
        sample_rate_hz=OUTPUT_FORMAT.sample_rate_hz,
        channels=OUTPUT_FORMAT.channels,
        sample_format=SampleFormat.PCM_S16LE,
        timestamp_ns=sequence * 20_000_000,
        sequence=sequence,
    )


async def _wait_until(predicate: Callable[[], bool]) -> None:
    for _ in range(100):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition did not become true")


@pytest.mark.asyncio
async def test_playback_preserves_audio_order_and_records_ledger_progress() -> None:
    context = SessionContext(
        session_id=SessionId(uuid4()),
        conversation_id=ConversationId(uuid4()),
        connection_id=ConnectionId(uuid4()),
    )
    frames = (_frame(0), _frame(1))
    provider = FakeTTSProvider((FakeTTSGenerationScenario(audio=AsyncStreamScenario(frames)),))
    tts = await provider.open_session(context)
    transport = FakeMediaTransport()
    ledger = InMemoryLedgerStore()
    telemetry = TelemetryRecorder()
    terminations: list[GenerationTerminated] = []

    async def report(event: GenerationTerminated) -> None:
        terminations.append(event)

    runtime = PlaybackRuntime(
        context.session_id,
        OUTPUT_FORMAT,
        20,
        1_000,
        8,
        tts,
        transport,
        ledger,
        ManualClock(),
        DeterministicIdentifierSource(),
        report,
        lambda effect: None,
        telemetry,
    )
    generation_id = GenerationId(uuid4())
    turn_id = TurnId(uuid4())
    segment = SpeechSegment(
        segment_id=SegmentId(uuid4()),
        index=0,
        content="hello",
        format=ContentFormat.PLAIN_TEXT,
    )
    generation_worker = asyncio.create_task(runtime.run_generation_worker())
    playback_worker = asyncio.create_task(runtime.run_playback_worker())

    await runtime.apply(StartGeneration(generation_id, turn_id))
    await runtime.apply(SynthesizeSegment(generation_id, turn_id, segment))
    await runtime.apply(FinishGeneration(generation_id, turn_id))
    await _wait_until(lambda: bool(terminations))
    generation_worker.cancel()
    playback_worker.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await generation_worker
    with contextlib.suppress(asyncio.CancelledError):
        await playback_worker

    stages = [record.stage for record in ledger.records]
    estimated = [
        record for record in ledger.records if record.stage is PlaybackStage.ESTIMATED_PLAYED
    ]
    assert transport.sent_audio == list(frames)
    assert stages.count(PlaybackStage.GENERATED) == 1
    assert stages.count(PlaybackStage.SYNTHESIZED) == 2
    assert stages.count(PlaybackStage.QUEUED) == 2
    assert stages.count(PlaybackStage.SENT) == 2
    assert len(estimated) == 2
    assert estimated[-1].played_sample_count == 960
    assert estimated[-1].accuracy is PlaybackAccuracy.ESTIMATED_PLAYHEAD
    assert terminations[0].outcome is GenerationOutcome.COMPLETED
    assert provider.sessions[0].generations[0].closed
    metric_names = {metric.name for metric in telemetry.metrics}
    assert "voicepatch_tts_first_audio_ms" in metric_names
    assert "voicepatch_playback_samples_total" in metric_names


@pytest.mark.asyncio
async def test_slow_transport_fails_generation_at_backpressure_deadline() -> None:
    context = SessionContext(
        session_id=SessionId(uuid4()),
        conversation_id=ConversationId(uuid4()),
        connection_id=ConnectionId(uuid4()),
    )
    provider = FakeTTSProvider(
        (FakeTTSGenerationScenario(audio=AsyncStreamScenario((_frame(0), _frame(1), _frame(2)))),)
    )
    tts = await provider.open_session(context)
    send_gate = AsyncGate()
    transport = FakeMediaTransport(send=AsyncOperationScenario(gate=send_gate))
    clock = ManualClock()
    terminations: list[GenerationTerminated] = []

    async def report(event: GenerationTerminated) -> None:
        terminations.append(event)

    runtime = PlaybackRuntime(
        context.session_id,
        OUTPUT_FORMAT,
        20,
        100,
        8,
        tts,
        transport,
        InMemoryLedgerStore(),
        clock,
        DeterministicIdentifierSource(),
        report,
        lambda effect: None,
    )
    generation_id = GenerationId(uuid4())
    turn_id = TurnId(uuid4())
    segment = SpeechSegment(
        segment_id=SegmentId(uuid4()),
        index=0,
        content="hello",
        format=ContentFormat.PLAIN_TEXT,
    )
    generation_worker = asyncio.create_task(runtime.run_generation_worker())
    playback_worker = asyncio.create_task(runtime.run_playback_worker())

    await runtime.apply(StartGeneration(generation_id, turn_id))
    await runtime.apply(SynthesizeSegment(generation_id, turn_id, segment))
    await send_gate.wait_until_entered()
    await _wait_until(lambda: clock.pending_waiter_count >= 2)
    clock.advance_ns(100_000_000)
    await _wait_until(lambda: bool(terminations))
    await _wait_until(lambda: provider.sessions[0].generations[0].closed)
    await runtime.wait_generation_idle()
    generation_worker.cancel()
    playback_worker.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await generation_worker
    with contextlib.suppress(asyncio.CancelledError):
        await playback_worker

    assert transport.sent_audio == []
    assert len(terminations) == 1
    assert terminations[0].outcome is GenerationOutcome.FAILED
    assert terminations[0].error is not None
    assert terminations[0].error.code is ErrorCode.DEADLINE_EXCEEDED
    assert provider.sessions[0].generations[0].cancelled


@pytest.mark.asyncio
async def test_stalled_tts_fails_only_its_generation_without_replaying_pcm() -> None:
    context = SessionContext(
        session_id=SessionId(uuid4()),
        conversation_id=ConversationId(uuid4()),
        connection_id=ConnectionId(uuid4()),
    )
    stall = AsyncGate()
    provider = FakeTTSProvider(
        (
            FakeTTSGenerationScenario(
                audio=AsyncStreamScenario((_frame(0),), end=AsyncOperationScenario(gate=stall)),
            ),
            FakeTTSGenerationScenario(audio=AsyncStreamScenario((_frame(1),))),
        )
    )
    tts = await provider.open_session(context)
    transport = FakeMediaTransport()
    clock = ManualClock()
    telemetry = TelemetryRecorder()
    terminations: list[GenerationTerminated] = []

    async def report(event: GenerationTerminated) -> None:
        terminations.append(event)

    runtime = PlaybackRuntime(
        context.session_id,
        OUTPUT_FORMAT,
        100,
        100,
        8,
        tts,
        transport,
        InMemoryLedgerStore(),
        clock,
        DeterministicIdentifierSource(),
        report,
        lambda effect: None,
        telemetry,
    )
    turn_id = TurnId(uuid4())
    stalled_id = GenerationId(uuid4())
    next_id = GenerationId(uuid4())
    segment = SpeechSegment(
        segment_id=SegmentId(uuid4()), index=0, content="hello", format=ContentFormat.PLAIN_TEXT
    )

    async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
        generation_worker = tasks.create_task(runtime.run_generation_worker())
        playback_worker = tasks.create_task(runtime.run_playback_worker())
        try:
            await runtime.apply(StartGeneration(stalled_id, turn_id))
            await runtime.apply(SynthesizeSegment(stalled_id, turn_id, segment))
            await stall.wait_until_entered()
            await _wait_until(lambda: transport.sent_audio == [_frame(0)])
            clock.advance_ns(100_000_000)
            await _wait_until(lambda: len(terminations) == 1)
            await runtime.wait_generation_idle()
            await runtime.apply(StartGeneration(next_id, turn_id))
            await runtime.apply(SynthesizeSegment(next_id, turn_id, segment))
            await runtime.apply(FinishGeneration(next_id, turn_id))
            await _wait_until(lambda: len(terminations) == 2)
        finally:
            generation_worker.cancel()
            playback_worker.cancel()

    assert transport.sent_audio == [_frame(0), _frame(1)]
    failure, success = terminations
    assert failure.outcome is GenerationOutcome.FAILED
    assert failure.error is not None
    assert failure.error.code is ErrorCode.DEADLINE_EXCEEDED
    assert failure.error.scope is ErrorScope.GENERATION
    assert success.outcome is GenerationOutcome.COMPLETED
    assert all(generation.closed for generation in tts.generations)
    assert tts.generations[0].cancelled
    assert any(log.event == "playback.error" for log in telemetry.logs)
    assert clock.pending_waiter_count == 0


@pytest.mark.asyncio
async def test_barge_in_breaks_playback_once_and_reports_audible_prefix() -> None:
    context = SessionContext(
        session_id=SessionId(uuid4()),
        conversation_id=ConversationId(uuid4()),
        connection_id=ConnectionId(uuid4()),
    )
    synthesis_gate = AsyncGate()
    provider = FakeTTSProvider(
        (
            FakeTTSGenerationScenario(
                audio=AsyncStreamScenario(
                    (_frame(0),),
                    end=AsyncOperationScenario(gate=synthesis_gate),
                )
            ),
        )
    )
    tts = await provider.open_session(context)
    transport = FakeMediaTransport()
    ledger = InMemoryLedgerStore()
    telemetry = TelemetryRecorder()
    terminations: list[GenerationTerminated] = []
    clock = ManualClock()

    async def report(event: GenerationTerminated) -> None:
        terminations.append(event)

    runtime = PlaybackRuntime(
        context.session_id,
        OUTPUT_FORMAT,
        20,
        100,
        8,
        tts,
        transport,
        ledger,
        clock,
        DeterministicIdentifierSource(),
        report,
        lambda effect: None,
        telemetry,
    )
    generation_id = GenerationId(uuid4())
    turn_id = TurnId(uuid4())
    segment = SpeechSegment(
        segment_id=SegmentId(uuid4()),
        index=0,
        content="hello",
        format=ContentFormat.PLAIN_TEXT,
    )
    generation_worker = asyncio.create_task(runtime.run_generation_worker())
    playback_worker = asyncio.create_task(runtime.run_playback_worker())
    interruption = InterruptGeneration(generation_id, turn_id, confirmed_at_ns=0)

    await runtime.apply(StartGeneration(generation_id, turn_id))
    await runtime.apply(SynthesizeSegment(generation_id, turn_id, segment))
    await _wait_until(lambda: transport.sent_audio == [_frame(0)])
    clock.advance_ns(12_000_000)
    await runtime.apply(interruption)
    await runtime.apply(interruption)
    await _wait_until(lambda: provider.sessions[0].generations[0].closed)
    await runtime.wait_generation_idle()
    generation_worker.cancel()
    playback_worker.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await generation_worker
    with contextlib.suppress(asyncio.CancelledError):
        await playback_worker

    assert transport.break_count == 1
    assert transport.sent_audio == [_frame(0)]
    assert provider.sessions[0].generations[0].cancelled
    assert len(terminations) == 1
    assert terminations[0].outcome is GenerationOutcome.CANCELLED
    assert terminations[0].interruption is not None
    assert terminations[0].interruption.played_segment_id == segment.segment_id
    assert terminations[0].interruption.played_content is None
    assert terminations[0].interruption.played_sample_count == 480
    assert terminations[0].interruption.accuracy is PlaybackAccuracy.ESTIMATED_PLAYHEAD
    played_records = [
        record for record in ledger.records if record.stage is PlaybackStage.ESTIMATED_PLAYED
    ]
    assert played_records[-1].played_sample_count == 480
    metric_names = {metric.name for metric in telemetry.metrics}
    assert [
        metric.value for metric in telemetry.metrics if metric.name == "voicepatch_barge_in_stop_ms"
    ] == [12]
    assert any(log.event == "playback.break_sent" for log in telemetry.logs)
    assert "voicepatch_cancellations_total" in metric_names


@pytest.mark.asyncio
async def test_barge_in_break_is_bounded_by_operation_deadline() -> None:
    context = SessionContext(
        session_id=SessionId(uuid4()),
        conversation_id=ConversationId(uuid4()),
        connection_id=ConnectionId(uuid4()),
    )
    tts = await FakeTTSProvider().open_session(context)
    break_gate = AsyncGate()
    transport = FakeMediaTransport(break_playback=AsyncOperationScenario(gate=break_gate))
    clock = ManualClock()
    terminations: list[GenerationTerminated] = []

    async def report(event: GenerationTerminated) -> None:
        terminations.append(event)

    runtime = PlaybackRuntime(
        context.session_id,
        OUTPUT_FORMAT,
        20,
        100,
        8,
        tts,
        transport,
        InMemoryLedgerStore(),
        clock,
        DeterministicIdentifierSource(),
        report,
        lambda effect: None,
    )
    generation_id = GenerationId(uuid4())
    turn_id = TurnId(uuid4())
    interruption = InterruptGeneration(generation_id, turn_id)

    await runtime.apply(StartGeneration(generation_id, turn_id))
    interrupting = asyncio.create_task(runtime.apply(interruption))
    await break_gate.wait_until_entered()
    await runtime.apply(interruption)
    await _wait_until(lambda: clock.pending_waiter_count == 1)
    clock.advance_ns(100_000_000)
    await interrupting

    assert transport.break_count == 1
    assert len(terminations) == 1
    assert terminations[0].outcome is GenerationOutcome.FAILED
    assert terminations[0].error is not None
    assert terminations[0].error.code is ErrorCode.DEADLINE_EXCEEDED
