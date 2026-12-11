import asyncio
from dataclasses import dataclass

import pytest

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
from voicepatch.contracts import (
    AudioFormat,
    BackendAttachmentRequest,
    BackendAuthentication,
    BackendPrincipal,
    ErrorCode,
    RoutingScopeId,
    SessionAuthentication,
    SessionPrincipal,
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
            ledger_store=InMemoryLedgerStore(),
            event_journal=RecordingEventJournal(),
            clock=clock,
            identifiers=DeterministicIdentifierSource(),
            attachment_authorizer=authorizer or RoutingScopeAuthorizer(),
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
