import asyncio
import json
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, cast
from uuid import uuid4

import pytest
import uvicorn
from starlette import status
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosedError

from voicepatch import MediaAdmission, SessionAssignment, SessionRuntimeConfig, STTInputMode
from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    ConnectionId,
    ConversationId,
    ErrorCode,
    ErrorInfo,
    ErrorScope,
    NegotiatedCapabilities,
    RoutingScopeId,
    SampleFormat,
    SessionAuthentication,
    SessionContext,
    SessionId,
    SessionOutcome,
    SessionPrincipal,
)
from voicepatch.runtime.capabilities import negotiate_capabilities
from voicepatch.runtime.identifiers import RandomIdentifierSource
from voicepatch.server import (
    MediaWebSocketConfig,
    MediaWebSocketCredentials,
    MediaWebSocketEndpoint,
    create_websocket_app,
)
from voicepatch.testing import ManualClock, TelemetryRecorder

SCOPE = RoutingScopeId("tenant-1")
INPUT_FORMAT = AudioFormat(sample_rate_hz=16_000)
OUTPUT_FORMAT = AudioFormat(sample_rate_hz=24_000)


class _SessionAuthenticator:
    async def authenticate_session(
        self,
        credentials: MediaWebSocketCredentials,
    ) -> SessionAuthentication:
        return SessionAuthentication(
            principal=SessionPrincipal(),
            routing_scope=SCOPE,
        )


class _Runtime:
    def __init__(self) -> None:
        self.running = True
        self.shutdowns: list[tuple[SessionOutcome, object | None]] = []
        self.shutdown_requested = asyncio.Event()

    async def request_shutdown(
        self,
        outcome: SessionOutcome = SessionOutcome.COMPLETED,
        error: object | None = None,
    ) -> None:
        self.shutdowns.append((outcome, error))
        self.running = False
        self.shutdown_requested.set()


class _MediaAdmissionService:
    def __init__(self) -> None:
        self.admission: MediaAdmission | None = None
        self.runtime = _Runtime()

    async def admit_media(self, admission: MediaAdmission) -> SessionAssignment:
        self.admission = admission
        capabilities = negotiate_capabilities(
            admission.capabilities,
            admission.transport.capabilities,
        )
        return SessionAssignment(
            context=SessionContext(
                session_id=SessionId(uuid4()),
                conversation_id=admission.conversation_id or ConversationId(uuid4()),
                connection_id=ConnectionId(uuid4()),
                principal=admission.authentication.principal,
                transport_metadata=dict(admission.transport_metadata),
            ),
            backend_capabilities=NegotiatedCapabilities(),
            media_capabilities=capabilities,
            subscriptions=frozenset(),
            runtime=cast(Any, self.runtime),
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
            ws_per_message_deflate=False,
        )
    )
    running = asyncio.create_task(server.serve(sockets=[listener]))
    await server.ready.wait()
    try:
        yield f"ws://127.0.0.1:{port}/v1/media"
    finally:
        server.should_exit = True
        await running
        listener.close()


def _runtime_config(_: object) -> SessionRuntimeConfig:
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


def _connect_message() -> str:
    return json.dumps(
        {
            "protocol_version": 1,
            "type": "media.connect",
            "conversation_id": None,
            "external_call_id": None,
            "input_audio_format": {
                "sample_rate_hz": INPUT_FORMAT.sample_rate_hz,
                "channels": 1,
                "sample_format": "pcm_s16le",
            },
            "output_audio_format": {
                "sample_rate_hz": OUTPUT_FORMAT.sample_rate_hz,
                "channels": 1,
                "sample_format": "pcm_s16le",
            },
            "capabilities": {
                "required": {"media.playback.break": True},
                "preferred": {"media.playback.progress.diagnostic": True},
            },
            "transport_metadata": {"client": "test"},
        }
    )


async def _receive_json(websocket: ClientConnection) -> dict[str, Any]:
    message = await websocket.recv()
    assert isinstance(message, str)
    value = json.loads(message)
    assert isinstance(value, dict)
    return value


async def _connect_media(websocket: ClientConnection) -> None:
    await websocket.send(_connect_message())
    waiting = await _receive_json(websocket)
    accepted = await _receive_json(websocket)

    assert waiting["type"] == "media.waiting"
    assert accepted["type"] == "media.accepted"


async def _wait_for_clock_waiter(clock: ManualClock) -> None:
    for _ in range(20):
        if clock.pending_waiter_count:
            return
        await asyncio.sleep(0)
    raise AssertionError("media writer did not wait for its pacing deadline")


@pytest.mark.asyncio
async def test_media_websocket_streams_pcm_and_breaks_playback() -> None:
    admission = _MediaAdmissionService()
    telemetry = TelemetryRecorder()
    clock = ManualClock()
    endpoint = MediaWebSocketEndpoint(
        admission,
        _SessionAuthenticator(),
        _runtime_config,
        RandomIdentifierSource(),
        clock=clock,
        telemetry=telemetry,
    )

    async with _serve(create_websocket_app(media=endpoint)) as uri, connect(uri) as websocket:
        await _connect_media(websocket)
        assert admission.admission is not None
        transport = admission.admission.transport
        incoming = transport.incoming_audio()
        await websocket.send('{"protocol_version":1,"type":"media.start"}')

        await websocket.send(b"\x00\x00" * 160)
        first = await anext(incoming)
        await websocket.send(b"\x01\x00" * 160)
        second = await anext(incoming)
        outbound = AudioFrame(
            data=b"\x02\x00" * 240,
            sample_rate_hz=OUTPUT_FORMAT.sample_rate_hz,
            channels=1,
            sample_format=SampleFormat.PCM_S16LE,
            timestamp_ns=0,
            sequence=0,
        )
        next_outbound = AudioFrame(
            data=b"\x03\x00" * 240,
            sample_rate_hz=OUTPUT_FORMAT.sample_rate_hz,
            channels=1,
            sample_format=SampleFormat.PCM_S16LE,
            timestamp_ns=10_000_000,
            sequence=1,
        )
        cancelled_outbound = AudioFrame(
            data=b"\x04\x00" * 240,
            sample_rate_hz=OUTPUT_FORMAT.sample_rate_hz,
            channels=1,
            sample_format=SampleFormat.PCM_S16LE,
            timestamp_ns=20_000_000,
            sequence=2,
        )

        send_task = asyncio.create_task(transport.send_audio(outbound))
        sent = await websocket.recv()
        await send_task
        next_send_task = asyncio.create_task(transport.send_audio(next_outbound))
        await _wait_for_clock_waiter(clock)
        assert not next_send_task.done()
        clock.advance_ns(10_000_000)
        next_sent = await websocket.recv()
        await next_send_task
        cancelled_send_task = asyncio.create_task(transport.send_audio(cancelled_outbound))
        await _wait_for_clock_waiter(clock)
        break_task = asyncio.create_task(transport.break_playback())
        playback_break = await _receive_json(websocket)
        await break_task
        await cancelled_send_task
        await asyncio.sleep(0)
        for underrun_count in (2, 2, 3):
            await websocket.send(
                json.dumps(
                    {
                        "protocol_version": 1,
                        "type": "playback.progress",
                        "played_sample_count": 240,
                        "buffered_sample_count": 0,
                        "underrun_count": underrun_count,
                    }
                )
            )
        await websocket.send('{"protocol_version":1,"type":"media.stop"}')
        await admission.runtime.shutdown_requested.wait()

        assert first.sequence == 0
        assert first.timestamp_ns == 0
        assert second.sequence == 1
        assert second.timestamp_ns == 10_000_000
        assert sent == outbound.data
        assert next_sent == next_outbound.data
        assert playback_break == {
            "protocol_version": 1,
            "type": "playback.break",
            "sequence": 1,
        }
        assert clock.pending_waiter_count == 0
        assert admission.runtime.shutdowns == [(SessionOutcome.COMPLETED, None)]
        assert any(metric.name == "voicepatch_media_played_samples" for metric in telemetry.metrics)
        assert any(metric.name == "voicepatch_media_pacing_lag_ms" for metric in telemetry.metrics)
        assert [
            metric.value
            for metric in telemetry.metrics
            if metric.name == "voicepatch_media_underruns_total"
        ] == [2, 1]
        assert sum(log.event == "playback.buffer_underrun" for log in telemetry.logs) == 2


@pytest.mark.asyncio
async def test_media_disconnect_notifies_runtime_and_unblocks_audio_reader() -> None:
    admission = _MediaAdmissionService()
    endpoint = MediaWebSocketEndpoint(
        admission,
        _SessionAuthenticator(),
        _runtime_config,
        RandomIdentifierSource(),
    )

    async with _serve(create_websocket_app(media=endpoint)) as uri, asyncio.timeout(2):
        async with connect(uri) as websocket:
            await _connect_media(websocket)
            await websocket.send('{"protocol_version":1,"type":"media.start"}')
            assert admission.admission is not None
            transport = admission.admission.transport
            reader = asyncio.ensure_future(anext(aiter(transport.incoming_audio())))
        await admission.runtime.shutdown_requested.wait()
        with pytest.raises(RuntimeError, match="media connection closed"):
            await reader

    ((outcome, error),) = admission.runtime.shutdowns
    assert outcome is SessionOutcome.FAILED
    assert isinstance(error, ErrorInfo)
    assert (error.code, error.scope) == (ErrorCode.UNAVAILABLE, ErrorScope.SESSION)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "expected_code"),
    [
        (b"\x00", status.WS_1002_PROTOCOL_ERROR),
        (b"\x00\x00" * 3, status.WS_1009_MESSAGE_TOO_BIG),
    ],
)
async def test_media_websocket_rejects_invalid_pcm_before_data_plane(
    payload: bytes,
    expected_code: int,
) -> None:
    admission = _MediaAdmissionService()
    endpoint = MediaWebSocketEndpoint(
        admission,
        _SessionAuthenticator(),
        _runtime_config,
        RandomIdentifierSource(),
        config=MediaWebSocketConfig(max_binary_frame_bytes=4),
    )

    async with _serve(create_websocket_app(media=endpoint)) as uri, connect(uri) as websocket:
        await _connect_media(websocket)
        await websocket.send('{"protocol_version":1,"type":"media.start"}')

        await websocket.send(payload)
        with pytest.raises(ConnectionClosedError) as closed:
            await websocket.recv()
        await admission.runtime.shutdown_requested.wait()

        assert closed.value.rcvd is not None
        assert closed.value.rcvd.code == expected_code
        assert admission.admission is not None
        with pytest.raises(RuntimeError):
            await anext(admission.admission.transport.incoming_audio())
        assert admission.runtime.shutdowns[0][0] is SessionOutcome.FAILED


@pytest.mark.asyncio
async def test_media_websocket_rejects_runtime_format_mismatch() -> None:
    admission = _MediaAdmissionService()
    endpoint = MediaWebSocketEndpoint(
        admission,
        _SessionAuthenticator(),
        _runtime_config,
        RandomIdentifierSource(),
    )
    handshake = json.loads(_connect_message())
    handshake["input_audio_format"]["sample_rate_hz"] = 8_000

    async with _serve(create_websocket_app(media=endpoint)) as uri, connect(uri) as websocket:
        await websocket.send(json.dumps(handshake))

        rejected = await _receive_json(websocket)

        assert rejected["type"] == "connection.rejected"
        assert rejected["error"]["code"] == "invalid_argument"
        assert admission.admission is None
