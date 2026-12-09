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
    CommandResult,
    CommandStatus,
    ConnectionId,
    ContentFormat,
    ConversationId,
    ErrorCode,
    GenerationId,
    GenerationSegmentCommand,
    GenerationStartCommand,
    MessageId,
    NegotiatedCapabilities,
    SegmentId,
    SessionContext,
    SessionId,
    SpeechSegment,
    TurnId,
)
from voicepatch.runtime.commands import CommandProcessor
from voicepatch.runtime.reducer import (
    BackendConnected,
    SessionActivated,
    StartGeneration,
    reduce_session,
)
from voicepatch.runtime.state import SessionState
from voicepatch.testing import (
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


def _active_state(session_id: SessionId | None = None) -> SessionState:
    state = SessionState.initial(session_id or SessionId(uuid4()))
    connected = reduce_session(state, BackendConnected())
    return reduce_session(connected.state, SessionActivated()).state


def _start_command(
    state: SessionState,
    *,
    message_id: MessageId | None = None,
    generation_id: GenerationId | None = None,
    replaces_generation_id: GenerationId | None = None,
) -> GenerationStartCommand:
    return GenerationStartCommand(
        message_id=message_id or MessageId(uuid4()),
        session_id=state.session_id,
        turn_id=TurnId(uuid4()),
        generation_id=generation_id or GenerationId(uuid4()),
        replaces_generation_id=replaces_generation_id,
    )


def _config() -> SessionRuntimeConfig:
    return SessionRuntimeConfig(
        input_audio_format=AudioFormat(sample_rate_hz=16_000),
        output_audio_format=AudioFormat(sample_rate_hz=24_000),
        stt_input_mode=STTInputMode.CONTINUOUS,
        vad_start_threshold=0.7,
        vad_end_threshold=0.3,
        speech_start_confirmation_ms=80,
        pause_notification_ms=300,
        utterance_endpoint_ms=700,
        pre_roll_ms=200,
        control_queue_capacity=16,
        command_result_cache_capacity=4,
        transcript_buffer_capacity_chars=4_096,
        inbound_audio_queue_capacity_ms=500,
        outbound_audio_queue_capacity_ms=400,
        max_consecutive_audio_overflows=3,
        operation_timeout_ms=1_000,
        shutdown_timeout_ms=2_000,
    )


async def _wait_until(predicate: Callable[[], bool]) -> None:
    for _ in range(100):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition did not become true")


def test_duplicate_command_reuses_result_without_repeating_effects() -> None:
    state = _active_state()
    processor = CommandProcessor(2, ManualClock(), DeterministicIdentifierSource())
    command = _start_command(state)

    first = processor.process(state, command)
    duplicate = processor.process(first.state, command)

    assert first.effects == (StartGeneration(command.generation_id, command.turn_id),)
    assert duplicate.duplicate
    assert duplicate.result is first.result
    assert duplicate.effects == ()
    assert duplicate.state is first.state


def test_reused_message_id_with_different_payload_is_rejected() -> None:
    state = _active_state()
    processor = CommandProcessor(2, ManualClock(), DeterministicIdentifierSource())
    message_id = MessageId(uuid4())
    first_command = _start_command(state, message_id=message_id)
    conflicting_command = _start_command(state, message_id=message_id)

    first = processor.process(state, first_command)
    conflict = processor.process(first.state, conflicting_command)

    assert conflict.result.status is CommandStatus.REJECTED
    assert conflict.result.error is not None
    assert conflict.result.error.code is ErrorCode.CONFLICT
    assert conflict.effects == ()


def test_command_result_cache_stays_bounded() -> None:
    state = _active_state()
    processor = CommandProcessor(2, ManualClock(), DeterministicIdentifierSource())
    commands = [_start_command(state) for _ in range(3)]

    current = state
    for command in commands:
        current = processor.process(current, command).state

    assert processor.cache_size == 2


def test_conflicting_start_and_stale_generation_are_rejected() -> None:
    state = _active_state()
    processor = CommandProcessor(4, ManualClock(), DeterministicIdentifierSource())
    original = _start_command(state)
    conflicting_command = _start_command(state)
    replacement_command = _start_command(
        state,
        replaces_generation_id=original.generation_id,
    )
    stale_segment = GenerationSegmentCommand(
        message_id=MessageId(uuid4()),
        session_id=state.session_id,
        turn_id=original.turn_id,
        generation_id=original.generation_id,
        segment=SpeechSegment(
            segment_id=SegmentId(uuid4()),
            index=0,
            content="stale",
            format=ContentFormat.PLAIN_TEXT,
        ),
    )

    started = processor.process(state, original)
    conflicting = processor.process(started.state, conflicting_command)
    replaced = processor.process(started.state, replacement_command)
    stale = processor.process(replaced.state, stale_segment)

    assert conflicting.result.error is not None
    assert conflicting.result.error.code is ErrorCode.CONFLICT
    assert replaced.result.status is CommandStatus.ACCEPTED
    assert stale.result.error is not None
    assert stale.result.error.code is ErrorCode.NOT_FOUND


@pytest.mark.asyncio
async def test_runtime_processes_commands_and_sends_idempotent_results() -> None:
    context = SessionContext(
        session_id=SessionId(uuid4()),
        conversation_id=ConversationId(uuid4()),
        connection_id=ConnectionId(uuid4()),
    )
    state = _active_state(context.session_id)
    start = _start_command(state)
    segment = GenerationSegmentCommand(
        message_id=MessageId(uuid4()),
        session_id=context.session_id,
        turn_id=start.turn_id,
        generation_id=start.generation_id,
        segment=SpeechSegment(
            segment_id=SegmentId(uuid4()),
            index=0,
            content="hello",
            format=ContentFormat.PLAIN_TEXT,
        ),
    )
    replacement = _start_command(
        state,
        replaces_generation_id=start.generation_id,
    )
    stale_segment = GenerationSegmentCommand(
        message_id=MessageId(uuid4()),
        session_id=context.session_id,
        turn_id=start.turn_id,
        generation_id=start.generation_id,
        segment=SpeechSegment(
            segment_id=SegmentId(uuid4()),
            index=1,
            content="stale",
            format=ContentFormat.PLAIN_TEXT,
        ),
    )
    commands = (start, start, segment, segment, replacement, stale_segment)
    backend = FakeBackendProvider(AsyncStreamScenario(commands))
    journal = RecordingEventJournal()
    transport = FakeMediaTransport()
    tts = FakeTTSProvider((FakeTTSGenerationScenario(audio=AsyncStreamScenario()),))
    runtime = SessionRuntime(
        context,
        NegotiatedCapabilities(),
        _config(),
        SessionRuntimeDependencies(
            transport=transport,
            backend_provider=backend,
            vad_provider=FakeVADProvider(),
            stt_provider=FakeSTTProvider(),
            tts_provider=tts,
            ledger_store=InMemoryLedgerStore(),
            event_journal=journal,
            clock=ManualClock(),
            identifiers=DeterministicIdentifierSource(),
        ),
    )
    running = asyncio.create_task(runtime.run())
    await runtime.wait_started()
    await _wait_until(lambda: len(backend.sessions[0].sent_results) == len(commands))
    state_after_commands = runtime.state
    await runtime.request_shutdown()
    await running

    results = backend.sessions[0].sent_results
    journaled_results = [record for record in journal.records if isinstance(record, CommandResult)]
    assert [result.status for result in results] == [
        CommandStatus.ACCEPTED,
        CommandStatus.ACCEPTED,
        CommandStatus.ACCEPTED,
        CommandStatus.ACCEPTED,
        CommandStatus.ACCEPTED,
        CommandStatus.REJECTED,
    ]
    assert results[1] == results[0]
    assert results[3] == results[2]
    assert results[-1].error is not None
    assert results[-1].error.code is ErrorCode.NOT_FOUND
    assert state_after_commands.output.generation is not None
    assert state_after_commands.output.generation.generation_id == replacement.generation_id
    assert state_after_commands.output.generation.next_segment_index == 0
    assert journaled_results == results
    assert len(tts.sessions[0].requests) == 1
    assert backend.sessions[0].closed
    assert tts.sessions[0].closed
    assert transport.closed
