import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from uuid import uuid4

import pytest
from pydantic import ValidationError

from voicepatch import (
    AdmissionRejected,
    BackendAdmission,
    MediaAdmission,
    SessionRegistry,
    SessionRegistryConfig,
    SessionRegistryDependencies,
    SessionRuntimeConfig,
    STTInputMode,
)
from voicepatch.adapters.auth import RoutingScopeAuthorizer
from voicepatch.adapters.persistence.postgres import (
    PersistenceMode,
    PostgresPersistence,
    PostgresPersistenceConfig,
)
from voicepatch.contracts import (
    AudioFormat,
    BackendAttachmentRequest,
    BackendAuthentication,
    BackendPrincipal,
    ErrorCode,
    EventId,
    RoutingScopeId,
    SessionAuthentication,
    SessionClosedEvent,
    SessionId,
    SessionOutcome,
    SessionPrincipal,
    SessionStartedEvent,
)
from voicepatch.ports import BackendAttachmentAuthorizer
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
    TelemetryRecorder,
)

SCOPE = RoutingScopeId("tenant-1")


@dataclass(slots=True)
class _AdmissionPair:
    media: MediaAdmission
    backend: BackendAdmission
    transport: FakeMediaTransport
    connection: FakeBackendProvider


def _runtime_config() -> SessionRuntimeConfig:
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


def _registry(
    clock: ManualClock,
    *,
    pending_capacity: int = 2,
    authorizer: BackendAttachmentAuthorizer | None = None,
    persistence: PostgresPersistence | None = None,
    required: bool = False,
) -> SessionRegistry:
    return SessionRegistry(
        SessionRegistryConfig(
            pending_media_capacity=pending_capacity,
            pending_backend_capacity=pending_capacity,
            active_session_capacity=2,
            admission_timeout_ms=100,
        ),
        SessionRegistryDependencies(
            vad_provider=FakeVADProvider(),
            stt_provider=FakeSTTProvider(),
            tts_provider=FakeTTSProvider(),
            ledger_store=persistence if persistence is not None else InMemoryLedgerStore(),
            event_journal=persistence if persistence is not None else RecordingEventJournal(),
            clock=clock,
            identifiers=DeterministicIdentifierSource(),
            attachment_authorizer=authorizer or RoutingScopeAuthorizer(),
            persistence_admission=persistence if required else None,
        ),
    )


def _pair() -> _AdmissionPair:
    media_gate = AsyncGate()
    backend_gate = AsyncGate()
    transport = FakeMediaTransport(AsyncStreamScenario(end=AsyncOperationScenario(gate=media_gate)))
    connection = FakeBackendProvider(
        AsyncStreamScenario(end=AsyncOperationScenario(gate=backend_gate))
    )
    return _AdmissionPair(
        media=MediaAdmission(
            authentication=SessionAuthentication(
                principal=SessionPrincipal(),
                routing_scope=SCOPE,
            ),
            transport=transport,
            config=_runtime_config(),
        ),
        backend=BackendAdmission(
            authentication=BackendAuthentication(
                principal=BackendPrincipal(),
                routing_scopes=frozenset({SCOPE}),
            ),
            routing_scope=SCOPE,
            connection=connection,
        ),
        transport=transport,
        connection=connection,
    )


def test_postgres_config_reads_retry_overrides_and_validates_budget() -> None:
    overrides = {
        "VOICEPATCH_POSTGRES_WRITE_TIMEOUT_MS": "350",
        "VOICEPATCH_POSTGRES_RETRY_LIMIT": "0",
    }

    config = PostgresPersistenceConfig.from_env(overrides)
    with pytest.raises(ValidationError, match="write_timeout_ms"):
        PostgresPersistenceConfig.from_env(
            overrides | {"VOICEPATCH_POSTGRES_WRITE_TIMEOUT_MS": "0"}
        )

    assert config.write_timeout_ms == 350
    assert config.retry_limit == 0
    assert config.flush_timeout_ms == 1_500


class _FaultablePool:
    unavailable = False
    gate: AsyncGate | None = None

    async def open(self) -> None:
        pass

    async def close(self, seconds: float) -> None:
        pass

    @asynccontextmanager
    async def connection(self) -> AsyncIterator["_FaultablePool"]:
        if self.unavailable:
            raise OSError("database unavailable")
        if self.gate is not None:
            await self.gate.wait()
        yield self

    def pipeline(self) -> nullcontext[None]:
        return nullcontext(None)

    async def execute(self, query: str, params: Sequence[object]) -> None:
        pass


@pytest.mark.asyncio
async def test_postgres_queue_drops_excess_writes_while_database_is_stalled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = _FaultablePool()
    gate = AsyncGate()
    pool.gate = gate
    monkeypatch.setattr(PostgresPersistence, "_create_pool", lambda _: pool)
    telemetry = TelemetryRecorder()
    store = PostgresPersistence(
        "unused",
        PersistenceMode.BEST_EFFORT,
        ManualClock(),
        config=PostgresPersistenceConfig(queue_capacity=1),
        telemetry=telemetry,
    )
    session_id = SessionId(uuid4())
    records = [
        SessionStartedEvent(session_id=session_id, event_id=EventId(uuid4()), occurred_at_ns=0)
        for _ in range(3)
    ]
    await store.start()
    try:
        await store.append(records[0])
        await gate.wait_until_entered()
        await store.append(records[1])
        await store.append(records[2])
        gate.release()
        await store.flush(session_id)

        assert [
            (metric.value, dict(metric.attributes)["reason"])
            for metric in telemetry.metrics
            if metric.name == "voicepatch_persistence_writes_lost_total"
        ] == [(1, "queue_full")]
        assert (
            sum(
                metric.value
                for metric in telemetry.metrics
                if metric.name == "voicepatch_persistence_writes_confirmed_total"
            )
            == 2
        )
    finally:
        gate.release()
        await store.aclose()

    assert (
        max(
            metric.value
            for metric in telemetry.metrics
            if metric.name == "voicepatch_persistence_queue_depth"
        )
        == 1
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("required", [False, True])
async def test_registry_applies_durability_policy_when_database_fails(
    monkeypatch: pytest.MonkeyPatch, required: bool
) -> None:
    pool = _FaultablePool()
    monkeypatch.setattr(PostgresPersistence, "_create_pool", lambda _: pool)
    clock = ManualClock()
    telemetry = TelemetryRecorder()
    store = PostgresPersistence(
        "unused",
        PersistenceMode.REQUIRED if required else PersistenceMode.BEST_EFFORT,
        clock,
        config=PostgresPersistenceConfig(retry_limit=0),
        telemetry=telemetry,
    )
    registry = _registry(clock, persistence=store, required=required)
    pair = _pair()
    await store.start()
    try:
        assignment, _ = await asyncio.gather(
            registry.admit_media(pair.media), registry.admit_backend(pair.backend)
        )
        await assignment.runtime.wait_started()
        await store.flush(assignment.context.session_id)
        pool.unavailable = True

        await store.append(
            SessionStartedEvent(
                session_id=assignment.context.session_id,
                event_id=EventId(uuid4()),
                occurred_at_ns=0,
            )
        )
        if not required:
            await store.flush(assignment.context.session_id)
            assert assignment.runtime.running
            await assignment.runtime.request_shutdown()
        await asyncio.wait_for(registry.wait_drained(), timeout=2)

        closed = pair.connection.sessions[0].sent_events[-1]
        assert isinstance(closed, SessionClosedEvent)
        assert closed.outcome is (SessionOutcome.FAILED if required else SessionOutcome.COMPLETED)
        assert any(
            metric.name == "voicepatch_persistence_writes_lost_total"
            for metric in telemetry.metrics
        )
        if required:
            assert closed.error is not None and closed.error.code is ErrorCode.UNAVAILABLE
            next_pair = _pair()
            rejected = await asyncio.gather(
                registry.admit_media(next_pair.media),
                registry.admit_backend(next_pair.backend),
                return_exceptions=True,
            )
            assert all(
                isinstance(error, AdmissionRejected) and error.code is ErrorCode.UNAVAILABLE
                for error in rejected
            )
    finally:
        await registry.aclose()
        await store.aclose()

    assert registry.active_session_count == 0
    assert pair.transport.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("first_side", ["media", "backend"])
async def test_admission_pairs_either_arrival_order(first_side: str) -> None:
    clock = ManualClock()
    registry = _registry(clock)
    pair = _pair()
    if first_side == "media":
        first_task = asyncio.create_task(registry.admit_media(pair.media))
    else:
        first_task = asyncio.create_task(registry.admit_backend(pair.backend))
    await asyncio.sleep(0)
    if first_side == "media":
        second_task = asyncio.create_task(registry.admit_backend(pair.backend))
    else:
        second_task = asyncio.create_task(registry.admit_media(pair.media))
    first_assignment, second_assignment = await asyncio.gather(first_task, second_task)

    assert first_assignment is second_assignment
    assert registry.active_session_count == 1
    assert registry.pending_media_count == 0
    assert registry.pending_backend_count == 0

    await registry.aclose()

    assert pair.transport.closed
    assert pair.connection.closed
    assert registry.active_session_count == 0


@pytest.mark.asyncio
async def test_pending_queue_overflow_is_typed_and_closes_rejected_resource() -> None:
    registry = _registry(ManualClock(), pending_capacity=1)
    first = _pair()
    rejected = _pair()
    pending = asyncio.create_task(registry.admit_media(first.media))
    await asyncio.sleep(0)

    with pytest.raises(AdmissionRejected) as raised:
        await registry.admit_media(rejected.media)

    assert raised.value.code is ErrorCode.RESOURCE_EXHAUSTED
    assert rejected.transport.closed
    assert registry.pending_media_count == 1

    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    await registry.aclose()

    assert first.transport.closed
    assert registry.pending_media_count == 0


@pytest.mark.asyncio
async def test_admission_timeout_uses_clock_and_releases_queue_slot() -> None:
    clock = ManualClock()
    registry = _registry(clock)
    pair = _pair()
    pending = asyncio.create_task(registry.admit_backend(pair.backend))
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    assert clock.pending_waiter_count == 1
    clock.advance_ns(100_000_000)
    with pytest.raises(AdmissionRejected) as raised:
        await pending

    assert raised.value.code is ErrorCode.DEADLINE_EXCEEDED
    assert pair.connection.closed
    assert registry.pending_backend_count == 0

    await registry.aclose()


@pytest.mark.asyncio
async def test_cancelled_admission_releases_slot_for_next_pair() -> None:
    registry = _registry(ManualClock(), pending_capacity=1)
    cancelled = _pair()
    pending = asyncio.create_task(registry.admit_media(cancelled.media))
    await asyncio.sleep(0)

    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    replacement = _pair()
    media_task = asyncio.create_task(registry.admit_media(replacement.media))
    backend_task = asyncio.create_task(registry.admit_backend(replacement.backend))
    assignments = await asyncio.gather(media_task, backend_task)

    assert cancelled.transport.closed
    assert assignments[0] is assignments[1]
    assert registry.active_session_count == 1

    await registry.aclose()

    assert registry.active_session_count == 0


@pytest.mark.asyncio
async def test_cancellation_during_matching_closes_both_owned_connections() -> None:
    class GatedAuthorizer:
        def __init__(self) -> None:
            self.gate = AsyncGate()

        async def authorize_attachment(
            self,
            backend: BackendAuthentication,
            attachment: BackendAttachmentRequest,
        ) -> None:
            await self.gate.wait()

    authorizer = GatedAuthorizer()
    registry = _registry(ManualClock(), authorizer=authorizer)
    pair = _pair()
    media_task = asyncio.create_task(registry.admit_media(pair.media))
    backend_task = asyncio.create_task(registry.admit_backend(pair.backend))
    await authorizer.gate.wait_until_entered()

    media_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await media_task
    with pytest.raises(AdmissionRejected) as backend_rejection:
        await backend_task

    assert backend_rejection.value.code is ErrorCode.CANCELLED
    assert pair.transport.closed
    assert pair.connection.closed
    assert registry.active_session_count == 0
    assert registry.pending_media_count == 0
    assert registry.pending_backend_count == 0

    await registry.aclose()


@pytest.mark.asyncio
async def test_registry_drain_closes_admission_before_sessions_finish() -> None:
    registry = _registry(ManualClock())
    pair = _pair()
    media_task = asyncio.create_task(registry.admit_media(pair.media))
    backend_task = asyncio.create_task(registry.admit_backend(pair.backend))
    assignment, _ = await asyncio.gather(media_task, backend_task)
    await assignment.runtime.wait_started()

    await registry.begin_draining()
    with pytest.raises(AdmissionRejected) as rejected:
        await registry.admit_media(_pair().media)
    await registry.wait_drained()

    assert rejected.value.code is ErrorCode.UNAVAILABLE
    assert registry.active_session_count == 0
    assert pair.transport.closed
    assert pair.connection.closed

    await registry.aclose()
