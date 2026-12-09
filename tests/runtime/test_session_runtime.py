import asyncio
from dataclasses import dataclass
from uuid import uuid4

import pytest

from voicepatch import (
    SessionRuntime,
    SessionRuntimeConfig,
    SessionRuntimeDependencies,
    SessionRuntimeError,
    SessionStartupError,
    STTInputMode,
)
from voicepatch.contracts import (
    AudioFormat,
    ConnectionId,
    ConversationId,
    NegotiatedCapabilities,
    SessionContext,
    SessionId,
)
from voicepatch.runtime.state import BackendLinkPhase, SessionLifecycle
from voicepatch.runtime.timing import DeadlineExceeded
from voicepatch.testing import (
    AsyncGate,
    AsyncOperationScenario,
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


@dataclass(slots=True)
class _RuntimeFakes:
    transport: FakeMediaTransport
    backend: FakeBackendProvider
    vad: FakeVADProvider
    stt: FakeSTTProvider
    tts: FakeTTSProvider
    ledger: InMemoryLedgerStore
    journal: RecordingEventJournal
    clock: ManualClock

    def dependencies(self) -> SessionRuntimeDependencies:
        return SessionRuntimeDependencies(
            transport=self.transport,
            backend_provider=self.backend,
            vad_provider=self.vad,
            stt_provider=self.stt,
            tts_provider=self.tts,
            ledger_store=self.ledger,
            event_journal=self.journal,
            clock=self.clock,
            identifiers=DeterministicIdentifierSource(),
        )


def _config() -> SessionRuntimeConfig:
    return SessionRuntimeConfig(
        input_audio_format=AudioFormat(sample_rate_hz=16_000),
        output_audio_format=AudioFormat(sample_rate_hz=24_000),
        stt_input_mode=STTInputMode.VAD_GATED,
        vad_start_threshold=0.7,
        vad_end_threshold=0.3,
        speech_start_confirmation_ms=80,
        pause_notification_ms=300,
        utterance_endpoint_ms=700,
        pre_roll_ms=200,
        control_queue_capacity=16,
        command_result_cache_capacity=32,
        transcript_buffer_capacity_chars=4_096,
        inbound_audio_queue_capacity_ms=500,
        outbound_audio_queue_capacity_ms=400,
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


def _fakes(
    *,
    backend: FakeBackendProvider | None = None,
    vad: FakeVADProvider | None = None,
    tts: FakeTTSProvider | None = None,
) -> _RuntimeFakes:
    return _RuntimeFakes(
        transport=FakeMediaTransport(),
        backend=backend or FakeBackendProvider(),
        vad=vad or FakeVADProvider(),
        stt=FakeSTTProvider(),
        tts=tts or FakeTTSProvider(),
        ledger=InMemoryLedgerStore(),
        journal=RecordingEventJournal(),
        clock=ManualClock(),
    )


def _runtime(context: SessionContext, fakes: _RuntimeFakes) -> SessionRuntime:
    return SessionRuntime(
        context,
        NegotiatedCapabilities(),
        _config(),
        fakes.dependencies(),
    )


def _owned_task_names(context: SessionContext) -> list[str]:
    prefix = f"voicepatch:{context.session_id}:"
    return [task.get_name() for task in asyncio.all_tasks() if task.get_name().startswith(prefix)]


@pytest.mark.asyncio
async def test_session_runtime_completes_and_closes_owned_handles() -> None:
    context = _context()
    fakes = _fakes()
    runtime = _runtime(context, fakes)
    running = asyncio.create_task(runtime.run())
    await runtime.wait_started()

    await runtime.request_shutdown()
    state = await running

    backend_session = fakes.backend.sessions[0]
    assert state.lifecycle is SessionLifecycle.TERMINATED
    assert state.backend_link is BackendLinkPhase.CLOSED
    assert [event.type for event in backend_session.sent_events] == [
        "session.started",
        "session.closed",
    ]
    assert [event.type for event in fakes.journal.records] == [
        "session.started",
        "session.closed",
    ]
    assert all(
        resource.closed
        for resource in (
            fakes.tts.sessions[0],
            fakes.stt.sessions[0],
            fakes.vad.sessions[0],
            backend_session,
            fakes.transport,
        )
    )
    assert fakes.ledger.flushed_sessions == [context.session_id]
    assert fakes.journal.flushed_sessions == [context.session_id]
    assert fakes.clock.pending_waiter_count == 0
    assert _owned_task_names(context) == []


@pytest.mark.asyncio
async def test_partial_startup_failure_rolls_back_acquired_handles() -> None:
    context = _context()
    fakes = _fakes(
        vad=FakeVADProvider(
            open_session=AsyncOperationScenario(error=RuntimeError("VAD unavailable"))
        )
    )
    runtime = _runtime(context, fakes)

    with pytest.raises(SessionStartupError):
        await runtime.run()
    with pytest.raises(SessionStartupError, match="ended before startup"):
        await runtime.wait_started()

    assert fakes.backend.sessions[0].closed
    assert fakes.backend.sessions[0].close_count == 1
    assert fakes.transport.closed
    assert fakes.stt.sessions == []
    assert fakes.tts.sessions == []
    assert _owned_task_names(context) == []


@pytest.mark.asyncio
async def test_fatal_effect_failure_cancels_siblings_and_cleans_up() -> None:
    context = _context()
    fakes = _fakes(
        backend=FakeBackendProvider(
            send=AsyncOperationScenario(error=RuntimeError("backend send failed"))
        )
    )
    runtime = _runtime(context, fakes)

    with pytest.raises(SessionRuntimeError, match="session task failed"):
        await runtime.run()

    assert fakes.backend.sessions[0].closed
    assert fakes.vad.sessions[0].closed
    assert fakes.stt.sessions[0].closed
    assert fakes.tts.sessions[0].closed
    assert fakes.transport.closed
    assert _owned_task_names(context) == []


@pytest.mark.asyncio
async def test_caller_cancellation_cleans_up_session_resources() -> None:
    context = _context()
    fakes = _fakes()
    runtime = _runtime(context, fakes)
    running = asyncio.create_task(runtime.run())
    await runtime.wait_started()

    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    assert fakes.backend.sessions[0].closed
    assert fakes.vad.sessions[0].closed
    assert fakes.stt.sessions[0].closed
    assert fakes.tts.sessions[0].closed
    assert fakes.transport.closed
    assert _owned_task_names(context) == []


@pytest.mark.asyncio
async def test_shutdown_deadline_cancels_blocked_close_and_continues_cleanup() -> None:
    context = _context()
    close_gate = AsyncGate()
    fakes = _fakes(
        tts=FakeTTSProvider(
            close_session=AsyncOperationScenario(gate=close_gate),
        )
    )
    runtime = _runtime(context, fakes)
    running = asyncio.create_task(runtime.run())
    await runtime.wait_started()
    await runtime.request_shutdown()
    await close_gate.wait_until_entered()
    pending_before_deadline = fakes.clock.pending_waiter_count
    fakes.clock.advance_ns(_config().shutdown_timeout_ms * 1_000_000)

    with pytest.raises(DeadlineExceeded):
        await running

    assert pending_before_deadline == 1
    assert not fakes.tts.sessions[0].closed
    assert fakes.stt.sessions[0].closed
    assert fakes.vad.sessions[0].closed
    assert fakes.backend.sessions[0].closed
    assert fakes.transport.closed
    assert fakes.clock.pending_waiter_count == 0
    assert _owned_task_names(context) == []
