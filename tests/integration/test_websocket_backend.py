import asyncio
import json
import socket
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any
from uuid import UUID, uuid4

import pytest
import uvicorn
from benchmarks.llm.media_smoke import _connect
from starlette import status
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosedError, InvalidStatus

from voicepatch import (
    MediaAdmission,
    SessionAssignment,
    SessionRegistry,
    SessionRegistryConfig,
    SessionRegistryDependencies,
    SessionRuntimeConfig,
    STTInputMode,
)
from voicepatch.adapters.auth import RoutingScopeAuthorizer
from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    BackendAuthentication,
    BackendCommand,
    BackendPrincipal,
    ContentFormat,
    ErrorCode,
    ErrorScope,
    GenerationFinishCommand,
    GenerationId,
    GenerationSegmentCommand,
    GenerationStartCommand,
    MessageId,
    RoutingScopeId,
    SampleFormat,
    SegmentId,
    SessionAuthentication,
    SessionClosedEvent,
    SessionId,
    SessionOutcome,
    SessionPrincipal,
    SpeechObservation,
    SpeechSegment,
    SubjectId,
    TranscriptEvent,
    TranscriptKind,
    TurnId,
)
from voicepatch.observability import NO_OP_TELEMETRY
from voicepatch.ports import AuthenticationRejected, Telemetry
from voicepatch.runtime.identifiers import RandomIdentifierSource
from voicepatch.runtime.timing import SystemClock
from voicepatch.server import (
    BackendWebSocketConfig,
    BackendWebSocketEndpoint,
    MediaWebSocketEndpoint,
    WebSocketCredentials,
    create_websocket_app,
)
from voicepatch.testing import (
    AsyncStreamScenario,
    FakeMediaTransport,
    FakeSTTProvider,
    FakeTTSGenerationScenario,
    FakeTTSProvider,
    FakeVADProvider,
    InMemoryLedgerStore,
    RecordingEventJournal,
    TelemetryRecorder,
)

SCOPE = RoutingScopeId("tenant-1")
INPUT_FORMAT = AudioFormat(sample_rate_hz=16_000)
OUTPUT_FORMAT = AudioFormat(sample_rate_hz=24_000)
TRACEPARENT = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
TRACESTATE = "vendor=value"


class _BackendAuthenticator:
    async def authenticate_backend(
        self,
        credentials: WebSocketCredentials,
    ) -> BackendAuthentication:
        return BackendAuthentication(
            principal=BackendPrincipal(),
            routing_scopes=frozenset({SCOPE}),
        )


class _RejectingAuthenticator:
    def __init__(self, code: ErrorCode) -> None:
        self._code = code

    async def authenticate_backend(
        self,
        credentials: WebSocketCredentials,
    ) -> BackendAuthentication:
        raise AuthenticationRejected(self._code, "authentication rejected")


class _HeaderBackendAuthenticator:
    async def authenticate_backend(
        self,
        credentials: WebSocketCredentials,
    ) -> BackendAuthentication:
        headers = dict(credentials.headers)
        subject = headers.get("x-backend-subject", "backend-a")
        return BackendAuthentication(
            principal=BackendPrincipal(
                subject_id=SubjectId(subject),
                authentication_method="test",
                verified=True,
            ),
            routing_scopes=frozenset({SCOPE}),
        )


class _ReadyServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config) -> None:
        super().__init__(config)
        self.ready = asyncio.Event()

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets)
        self.ready.set()


@asynccontextmanager
async def _serve(app: Any) -> AsyncIterator[str]:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    listener.setblocking(False)
    port = listener.getsockname()[1]
    server = _ReadyServer(
        uvicorn.Config(
            app,
            log_level="critical",
            lifespan="off",
            ws="websockets-sansio",
        )
    )
    running = asyncio.create_task(server.serve(sockets=[listener]))
    await server.ready.wait()
    try:
        yield f"ws://127.0.0.1:{port}/v1/sessions"
    finally:
        server.should_exit = True
        await running
        listener.close()


def _runtime_config() -> SessionRuntimeConfig:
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


def _input_frame(sequence: int) -> AudioFrame:
    return AudioFrame(
        data=b"\x00\x00" * 320,
        sample_rate_hz=INPUT_FORMAT.sample_rate_hz,
        channels=1,
        sample_format=SampleFormat.PCM_S16LE,
        timestamp_ns=sequence * 20_000_000,
        sequence=sequence,
    )


def _output_frame() -> AudioFrame:
    return AudioFrame(
        data=b"\x00\x00" * 480,
        sample_rate_hz=OUTPUT_FORMAT.sample_rate_hz,
        channels=1,
        sample_format=SampleFormat.PCM_S16LE,
        timestamp_ns=0,
        sequence=0,
    )


def _registry(
    clock: SystemClock,
    *,
    event_journal: RecordingEventJournal | None = None,
) -> SessionRegistry:
    observations = tuple(
        SpeechObservation(
            timestamp_ns=sequence * 20_000_000,
            speech_probability=probability,
        )
        for sequence, probability in enumerate((0.9, 0.9, 0.1, 0.1, 0.1))
    )
    return SessionRegistry(
        SessionRegistryConfig(
            pending_media_capacity=4,
            pending_backend_capacity=4,
            active_session_capacity=4,
            admission_timeout_ms=2_000,
        ),
        SessionRegistryDependencies(
            vad_provider=FakeVADProvider(observations),
            stt_provider=FakeSTTProvider(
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
            ),
            tts_provider=FakeTTSProvider(
                (FakeTTSGenerationScenario(audio=AsyncStreamScenario((_output_frame(),))),)
            ),
            ledger_store=InMemoryLedgerStore(),
            event_journal=event_journal or RecordingEventJournal(),
            clock=clock,
            identifiers=RandomIdentifierSource(),
            attachment_authorizer=RoutingScopeAuthorizer(),
        ),
    )


def _app(
    registry: SessionRegistry,
    *,
    authenticator: (
        _BackendAuthenticator | _RejectingAuthenticator | _HeaderBackendAuthenticator | None
    ) = None,
    max_text_message_bytes: int = 64 * 1024,
    gateway_replay_capacity: int = 128,
    backend_disconnect_grace_ms: int = 10_000,
    telemetry: Telemetry = NO_OP_TELEMETRY,
) -> Any:
    endpoint = BackendWebSocketEndpoint(
        registry,
        authenticator or _BackendAuthenticator(),
        {"output.content.plain_text": True},
        RandomIdentifierSource(),
        config=BackendWebSocketConfig(
            max_text_message_bytes=max_text_message_bytes,
            inbound_message_capacity=8,
            gateway_replay_capacity=gateway_replay_capacity,
            backend_disconnect_grace_ms=backend_disconnect_grace_ms,
        ),
        telemetry=telemetry,
    )
    media = MediaWebSocketEndpoint(
        registry, _MediaAuthenticator(), lambda _: _runtime_config(), RandomIdentifierSource()
    )
    return create_websocket_app(backend=endpoint, media=media)


class _MediaAuthenticator:
    async def authenticate_session(self, credentials: object) -> SessionAuthentication:
        return SessionAuthentication(principal=SessionPrincipal(), routing_scope=SCOPE)


async def _receive_json(websocket: ClientConnection) -> dict[str, Any]:
    message = await websocket.recv()
    assert isinstance(message, str)
    value = json.loads(message)
    assert isinstance(value, dict)
    return value


async def _wait_until(predicate: Callable[[], bool]) -> None:
    for _ in range(200):
        if predicate():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition did not become true")


async def _assign_session(
    registry: SessionRegistry,
    websocket: ClientConnection,
    transport: FakeMediaTransport | None = None,
) -> SessionAssignment:
    await websocket.send('{"protocol_version":1,"type":"backend.connect"}')
    waiting = await _receive_json(websocket)
    media_task = asyncio.create_task(
        registry.admit_media(
            MediaAdmission(
                authentication=SessionAuthentication(
                    principal=SessionPrincipal(),
                    routing_scope=SCOPE,
                ),
                transport=transport or FakeMediaTransport(),
                config=_runtime_config(),
            )
        )
    )
    assigned = await _receive_json(websocket)
    assignment = await media_task
    started = await _receive_json(websocket)

    assert waiting["type"] == "backend.waiting"
    assert assigned["type"] == "session.assigned"
    assert started["payload"]["type"] == "session.started"
    return assignment


async def _receive_command_result(
    websocket: ClientConnection,
    message_id: MessageId,
) -> dict[str, Any]:
    while True:
        message = await _receive_json(websocket)
        if message["kind"] == "command_result" and message["payload"]["message_id"] == str(
            message_id
        ):
            return message


def _command_envelope(
    command: BackendCommand,
    sequence: int,
    *,
    traceparent: str | None = None,
    tracestate: str | None = None,
) -> str:
    return json.dumps(
        {
            "envelope_version": 1,
            "kind": "command",
            "id": str(command.message_id),
            "session_id": str(command.session_id),
            "sequence": sequence,
            "causation_id": None,
            "traceparent": traceparent,
            "tracestate": tracestate,
            "payload": command.model_dump(mode="json"),
        }
    )


@pytest.mark.asyncio
async def test_external_backend_websocket_runs_complete_session_flow() -> None:
    registry = _registry(SystemClock())
    telemetry = TelemetryRecorder()
    transport = FakeMediaTransport(
        AsyncStreamScenario(tuple(_input_frame(sequence) for sequence in range(5)))
    )
    media = MediaAdmission(
        authentication=SessionAuthentication(
            principal=SessionPrincipal(),
            routing_scope=SCOPE,
        ),
        transport=transport,
        config=_runtime_config(),
    )

    async with _serve(_app(registry, telemetry=telemetry)) as uri, connect(uri) as websocket:
        await websocket.send(
            json.dumps(
                {
                    "protocol_version": 1,
                    "type": "backend.connect",
                    "capabilities": {
                        "required": {"output.content.plain_text": True},
                        "preferred": {},
                    },
                    "subscriptions": ["user.speech.started", "user.speech.paused"],
                }
            )
        )
        waiting = await _receive_json(websocket)
        media_task = asyncio.create_task(registry.admit_media(media))
        assigned = await _receive_json(websocket)
        assignment = await media_task

        received_types: list[str] = []
        gateway_messages: list[dict[str, Any]] = []
        while "user.utterance.committed" not in received_types:
            message = await _receive_json(websocket)
            gateway_messages.append(message)
            if message["kind"] == "event":
                received_types.append(message["payload"]["type"])

        session_id = assignment.context.session_id
        turn_id = TurnId(uuid4())
        generation_id = GenerationId(uuid4())
        commands: tuple[BackendCommand, ...] = (
            GenerationStartCommand(
                message_id=MessageId(uuid4()),
                session_id=session_id,
                turn_id=turn_id,
                generation_id=generation_id,
            ),
            GenerationSegmentCommand(
                message_id=MessageId(uuid4()),
                session_id=session_id,
                turn_id=turn_id,
                generation_id=generation_id,
                segment=SpeechSegment(
                    segment_id=SegmentId(uuid4()),
                    index=0,
                    content="Hello back",
                    format=ContentFormat.PLAIN_TEXT,
                ),
            ),
            GenerationFinishCommand(
                message_id=MessageId(uuid4()),
                session_id=session_id,
                turn_id=turn_id,
                generation_id=generation_id,
            ),
        )
        for sequence, command in enumerate(commands, start=1):
            await websocket.send(
                _command_envelope(
                    command,
                    sequence,
                    traceparent=TRACEPARENT,
                    tracestate=TRACESTATE,
                )
            )

        results: list[dict[str, Any]] = []
        outcome: dict[str, Any] | None = None
        while len(results) < 3 or outcome is None:
            message = await _receive_json(websocket)
            gateway_messages.append(message)
            if message["kind"] == "command_result":
                results.append(message)
            else:
                received_types.append(message["payload"]["type"])
                if message["payload"]["type"] == "generation.outcome":
                    outcome = message
        await assignment.runtime.request_shutdown()
        while "session.closed" not in received_types:
            message = await _receive_json(websocket)
            gateway_messages.append(message)
            if message["kind"] == "event":
                received_types.append(message["payload"]["type"])

        assert waiting["type"] == "backend.waiting"
        assert assigned["type"] == "session.assigned"
        assert assigned["context"]["session_id"] == str(session_id)
        assert len(results) == 3
        assert "session.started" in received_types
        assert "user.utterance.committed" in received_types
        assert "generation.outcome" in received_types
        assert received_types[-1] == "session.closed"
        assert transport.sent_audio == [_output_frame()]
        assert [message["sequence"] for message in gateway_messages] == list(
            range(1, len(gateway_messages) + 1)
        )
        assert all(result["traceparent"] == TRACEPARENT for result in results)
        assert all(result["tracestate"] == TRACESTATE for result in results)
        assert outcome is not None
        assert outcome["causation_id"] == str(commands[-1].message_id)
        assert outcome["traceparent"] == TRACEPARENT
        assert outcome["tracestate"] == TRACESTATE
        assert (
            len([trace for trace in telemetry.traces if trace.name == "voicepatch.backend.command"])
            == 3
        )
        assert all(
            trace.traceparent == TRACEPARENT
            for trace in telemetry.traces
            if trace.name == "voicepatch.backend.command"
        )

    await _wait_until(lambda: registry.active_session_count == 0)
    await registry.aclose()


@pytest.mark.asyncio
async def test_exact_duplicate_reuses_result_and_conflict_closes_connection() -> None:
    journal = RecordingEventJournal()
    registry = _registry(SystemClock(), event_journal=journal)
    telemetry = TelemetryRecorder()

    async with _serve(_app(registry, telemetry=telemetry)) as uri, connect(uri) as websocket:
        assignment = await _assign_session(registry, websocket)
        command = GenerationStartCommand(
            message_id=MessageId(uuid4()),
            session_id=assignment.context.session_id,
            turn_id=TurnId(uuid4()),
            generation_id=GenerationId(uuid4()),
        )
        encoded = _command_envelope(
            command,
            1,
            traceparent=TRACEPARENT,
            tracestate=TRACESTATE,
        )

        await websocket.send(encoded)
        first = await _receive_command_result(websocket, command.message_id)
        await websocket.send(encoded)
        duplicate = await _receive_command_result(websocket, command.message_id)
        conflicting = command.model_copy(update={"generation_id": GenerationId(uuid4())})
        await websocket.send(
            _command_envelope(
                conflicting,
                1,
                traceparent=TRACEPARENT,
                tracestate=TRACESTATE,
            )
        )
        with pytest.raises(ConnectionClosedError) as closed:
            await websocket.recv()

        assert first["payload"] == duplicate["payload"]
        assert duplicate["sequence"] == first["sequence"] + 1
        assert sum(isinstance(record, GenerationStartCommand) for record in journal.records) == 1
        assert closed.value.rcvd is not None
        assert closed.value.rcvd.code == status.WS_1002_PROTOCOL_ERROR
        duplicate_metrics = [
            metric
            for metric in telemetry.metrics
            if metric.name == "voicepatch_backend_duplicates_total"
        ]
        assert len(duplicate_metrics) == 1
        assert duplicate_metrics[0].attributes == (("kind", "command"),)
        assert all(
            name not in {"traceparent", "tracestate", "session_id", "message_id"}
            for metric in telemetry.metrics
            for name, _ in metric.attributes
        )

    await _wait_until(lambda: registry.active_session_count == 0)
    await registry.aclose()


@pytest.mark.asyncio
async def test_backend_sequence_gap_closes_connection() -> None:
    registry = _registry(SystemClock())

    async with _serve(_app(registry)) as uri, connect(uri) as websocket:
        assignment = await _assign_session(registry, websocket)
        command = GenerationStartCommand(
            message_id=MessageId(uuid4()),
            session_id=assignment.context.session_id,
            turn_id=TurnId(uuid4()),
            generation_id=GenerationId(uuid4()),
        )

        await websocket.send(_command_envelope(command, 2))
        with pytest.raises(ConnectionClosedError) as closed:
            await websocket.recv()

        assert closed.value.rcvd is not None
        assert closed.value.rcvd.code == status.WS_1002_PROTOCOL_ERROR

    await _wait_until(lambda: registry.active_session_count == 0)
    await registry.aclose()


@pytest.mark.asyncio
async def test_shard_routes_pair_and_resume_without_replaying_pcm() -> None:
    journal = RecordingEventJournal()
    registry = _registry(SystemClock(), event_journal=journal)
    telemetry = TelemetryRecorder()
    other_registry = _registry(SystemClock())
    other_telemetry = TelemetryRecorder()

    async with (
        asyncio.timeout(8),
        _serve(_app(registry, telemetry=telemetry)) as uri,
        _serve(_app(other_registry, telemetry=other_telemetry)) as other_uri,
        AsyncExitStack() as cleanup,
    ):
        cleanup.push_async_callback(other_registry.aclose)
        cleanup.push_async_callback(registry.aclose)
        media = await cleanup.enter_async_context(
            connect(uri.removesuffix("/v1/sessions") + "/v1/media")
        )
        async with connect(uri) as websocket:
            await websocket.send('{"protocol_version":1,"type":"backend.connect"}')
            assert (await _receive_json(websocket))["type"] == "backend.waiting"
            async with connect(other_uri.removesuffix("/v1/sessions") + "/v1/media") as wrong_media:
                pending = asyncio.create_task(_connect(wrong_media))
                try:
                    await _wait_until(lambda: other_registry.pending_media_count == 1)
                    assert registry.pending_backend_count == 1
                    assert registry.active_session_count == other_registry.active_session_count == 0
                    media_session_id = await _connect(media)
                    assert other_registry.active_session_count == 0
                finally:
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)

            await media.send('{"protocol_version":1,"type":"media.start"}')
            assigned = await _receive_json(websocket)
            started = await _receive_json(websocket)
            assert assigned["type"] == "session.assigned"
            assert started["payload"]["type"] == "session.started"
            assert assigned["context"]["session_id"] == media_session_id == started["session_id"]
            session_id = SessionId(UUID(media_session_id))
            command = GenerationStartCommand(
                message_id=MessageId(uuid4()),
                session_id=session_id,
                turn_id=TurnId(uuid4()),
                generation_id=GenerationId(uuid4()),
            )
            await websocket.send(_command_envelope(command, 1))
            seen = await _receive_command_result(websocket, command.message_id)
            segment_command = GenerationSegmentCommand(
                message_id=MessageId(uuid4()),
                session_id=command.session_id,
                turn_id=command.turn_id,
                generation_id=command.generation_id,
                segment=SpeechSegment(
                    segment_id=SegmentId(uuid4()),
                    index=0,
                    content="hello",
                    format=ContentFormat.PLAIN_TEXT,
                ),
            )
            encoded = _command_envelope(segment_command, 2)
            await websocket.send(encoded)
            result = await _receive_command_result(websocket, segment_command.message_id)
            assert await media.recv() == _output_frame().data

        await _wait_until(
            lambda: any(
                metric.name == "voicepatch_backend_disconnects_total"
                for metric in telemetry.metrics
            )
        )

        resume = json.dumps(
            {
                "protocol_version": 1,
                "type": "backend.resume",
                "session_id": str(session_id),
                "resume_token": assigned["resume_token"],
                "last_gateway_sequence": seen["sequence"],
            }
        )
        async with connect(other_uri) as wrong_backend:
            await wrong_backend.send(resume)
            rejected = await _receive_json(wrong_backend)
            assert rejected["type"] == "connection.rejected"
            assert rejected["error"]["code"] == ErrorCode.FAILED_PRECONDITION
            with pytest.raises(ConnectionClosedError) as closed:
                await wrong_backend.recv()
            assert closed.value.rcvd is not None
            assert closed.value.rcvd.code == status.WS_1008_POLICY_VIOLATION

        async with connect(uri) as resumed_websocket:
            await resumed_websocket.send(resume)
            resumed = await _receive_json(resumed_websocket)
            replayed = await _receive_json(resumed_websocket)
            await resumed_websocket.send(encoded)
            duplicate = await _receive_command_result(resumed_websocket, segment_command.message_id)

            assert resumed["type"] == "session.resumed"
            assert resumed["session_id"] == media_session_id
            assert resumed["resume_token"] != assigned["resume_token"]
            assert resumed["next_backend_sequence"] == 3
            assert resumed["next_gateway_sequence"] == result["sequence"] + 1
            assert replayed == result
            assert duplicate["payload"] == result["payload"]
            assert duplicate["sequence"] == result["sequence"] + 1
            assert (
                sum(isinstance(record, GenerationSegmentCommand) for record in journal.records) == 1
            )
            assert any(
                metric.name == "voicepatch_backend_resumes_total"
                and metric.attributes == (("outcome", "accepted"),)
                for metric in telemetry.metrics
            )
            assert all(
                name not in {"session_id", "message_id", "resume_token"}
                for metric in telemetry.metrics
                for name, _ in metric.attributes
            )

            await resumed_websocket.send(
                _command_envelope(
                    GenerationFinishCommand(
                        message_id=MessageId(uuid4()),
                        session_id=session_id,
                        turn_id=command.turn_id,
                        generation_id=command.generation_id,
                    ),
                    3,
                )
            )
            while (message := await _receive_json(resumed_websocket))["payload"][
                "type"
            ] != "generation.outcome":
                pass
            assert message["payload"]["outcome"] == "completed"

            await media.send('{"protocol_version":1,"type":"media.stop"}')
            assert [message async for message in media] == []
            while (message := await _receive_json(resumed_websocket))["payload"][
                "type"
            ] != "session.closed":
                pass
            assert message["payload"]["outcome"] == "completed"

    assert registry.active_session_count == other_registry.active_session_count == 0
    assert any(
        metric.name == "voicepatch_backend_resumes_total"
        and metric.attributes == (("outcome", "unavailable"),)
        for metric in other_telemetry.metrics
    )


@pytest.mark.asyncio
async def test_backend_disconnect_without_resume_expires_and_releases_session() -> None:
    journal = RecordingEventJournal()
    registry = _registry(SystemClock(), event_journal=journal)
    telemetry = TelemetryRecorder()
    transport = FakeMediaTransport()
    app = _app(registry, backend_disconnect_grace_ms=20, telemetry=telemetry)

    try:
        async with _serve(app) as uri, asyncio.timeout(2):
            async with connect(uri) as websocket:
                assignment = await _assign_session(registry, websocket, transport)
            await registry.wait_drained()
    finally:
        await registry.aclose()

    closed = next(record for record in journal.records if isinstance(record, SessionClosedEvent))
    assert closed.outcome is SessionOutcome.FAILED
    assert closed.error is not None
    assert (closed.error.code, closed.error.scope) == (ErrorCode.UNAVAILABLE, ErrorScope.SESSION)
    assert transport.closed and registry.active_session_count == 0
    assert not any(
        task.get_name().startswith(f"voicepatch:{assignment.context.session_id}:")
        for task in asyncio.all_tasks()
    )
    assert any(
        metric.name == "voicepatch_backend_resume_grace_expirations_total"
        for metric in telemetry.metrics
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("resume_subject", "change_token", "expected_code"),
    [
        ("backend-a", True, ErrorCode.UNAUTHENTICATED),
        ("backend-b", False, ErrorCode.PERMISSION_DENIED),
    ],
)
async def test_backend_resume_rejects_invalid_identity(
    resume_subject: str,
    change_token: bool,
    expected_code: ErrorCode,
) -> None:
    registry = _registry(SystemClock())

    async with _serve(_app(registry, authenticator=_HeaderBackendAuthenticator())) as uri:
        async with connect(uri, additional_headers={"x-backend-subject": "backend-a"}) as websocket:
            await websocket.send('{"protocol_version":1,"type":"backend.connect"}')
            assert (await _receive_json(websocket))["type"] == "backend.waiting"
            media_task = asyncio.create_task(
                registry.admit_media(
                    MediaAdmission(
                        authentication=SessionAuthentication(
                            principal=SessionPrincipal(),
                            routing_scope=SCOPE,
                        ),
                        transport=FakeMediaTransport(),
                        config=_runtime_config(),
                    )
                )
            )
            assigned = await _receive_json(websocket)
            assignment = await media_task
            started = await _receive_json(websocket)

        for _ in range(10):
            await asyncio.sleep(0)

        token = "invalid-token" if change_token else assigned["resume_token"]
        async with connect(
            uri,
            additional_headers={"x-backend-subject": resume_subject},
        ) as resume_websocket:
            await resume_websocket.send(
                json.dumps(
                    {
                        "protocol_version": 1,
                        "type": "backend.resume",
                        "session_id": str(assignment.context.session_id),
                        "resume_token": token,
                        "last_gateway_sequence": started["sequence"],
                    }
                )
            )

            rejected = await _receive_json(resume_websocket)

            assert rejected["type"] == "connection.rejected"
            assert rejected["error"]["code"] == expected_code.value

        await assignment.runtime.request_shutdown()

    await _wait_until(lambda: registry.active_session_count == 0)
    await registry.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "expected_code"),
    [
        ("{", status.WS_1002_PROTOCOL_ERROR),
        ("x" * 513, status.WS_1009_MESSAGE_TOO_BIG),
    ],
)
async def test_invalid_backend_frame_closes_only_its_connection(
    message: str,
    expected_code: int,
) -> None:
    registry = _registry(SystemClock())

    async with _serve(_app(registry, max_text_message_bytes=512)) as uri:
        async with connect(uri) as websocket:
            await websocket.send('{"protocol_version":1,"type":"backend.connect"}')
            assert (await _receive_json(websocket))["type"] == "backend.waiting"

            await websocket.send(message)
            with pytest.raises(ConnectionClosedError) as closed:
                await websocket.recv()

            assert closed.value.rcvd is not None
            assert closed.value.rcvd.code == expected_code
        await _wait_until(lambda: registry.pending_backend_count == 0)
        async with connect(uri) as healthy:
            await healthy.send('{"protocol_version":1,"type":"backend.connect"}')
            assert (await _receive_json(healthy))["type"] == "backend.waiting"

    await _wait_until(lambda: registry.pending_backend_count == 0)
    await registry.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error_code", "status_code"),
    [
        (ErrorCode.UNAUTHENTICATED, status.HTTP_401_UNAUTHORIZED),
        (ErrorCode.PERMISSION_DENIED, status.HTTP_403_FORBIDDEN),
    ],
)
async def test_authentication_rejection_happens_before_websocket_handshake(
    error_code: ErrorCode,
    status_code: int,
) -> None:
    registry = _registry(SystemClock())

    async with _serve(_app(registry, authenticator=_RejectingAuthenticator(error_code))) as uri:
        with pytest.raises(InvalidStatus) as rejected:
            async with connect(uri):
                pass

        assert rejected.value.response.status_code == status_code
        assert registry.pending_backend_count == 0
        assert registry.active_session_count == 0

    await registry.aclose()
