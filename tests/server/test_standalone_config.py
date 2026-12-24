import asyncio
import json
import os
import signal
import socket
import sys
from contextlib import AsyncExitStack
from dataclasses import replace

import httpx
import pytest
from benchmarks.llm.media_smoke import _connect
from examples.backends.external.wire import BackendWireState, decode_message
from pydantic import ValidationError
from starlette.routing import Route, WebSocketRoute
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import InvalidStatus

from voicepatch.adapters.auth import RoutingScopeAuthorizer
from voicepatch.contracts import (
    BackendAuthentication,
    BackendPrincipal,
    JournalRecord,
    RoutingScopeId,
    SessionAuthentication,
    SessionId,
    SessionPrincipal,
    SessionStartedEvent,
)
from voicepatch.runtime.timing import SystemClock
from voicepatch.server import (
    StandaloneConfig,
    StandaloneDependencies,
    create_standalone_process,
)
from voicepatch.testing import (
    DeterministicIdentifierSource,
    FakeSTTProvider,
    FakeTTSProvider,
    FakeVADProvider,
    InMemoryLedgerStore,
    ManualClock,
    RecordingEventJournal,
    TelemetryRecorder,
)


class _MediaAuthenticator:
    async def authenticate_session(self, credentials: object) -> SessionAuthentication:
        return SessionAuthentication(
            principal=SessionPrincipal(),
            routing_scope=RoutingScopeId("local"),
        )


class _BackendAuthenticator:
    async def authenticate_backend(self, credentials: object) -> BackendAuthentication:
        return BackendAuthentication(
            principal=BackendPrincipal(),
            routing_scopes=frozenset({RoutingScopeId("local")}),
        )


def _environment() -> dict[str, str]:
    values = {
        "listener_host": "127.0.0.1",
        "listener_port": "8080",
        "process_shutdown_timeout_ms": "5000",
        "routing_scope": "local",
        "pending_media_capacity": "8",
        "pending_backend_capacity": "8",
        "active_session_capacity": "8",
        "admission_timeout_ms": "5000",
        "input_sample_rate_hz": "16000",
        "output_sample_rate_hz": "24000",
        "stt_input_mode": "continuous",
        "vad_start_threshold": "0.7",
        "vad_end_threshold": "0.3",
        "speech_start_confirmation_ms": "40",
        "pause_notification_ms": "300",
        "utterance_endpoint_ms": "700",
        "pre_roll_ms": "200",
        "control_queue_capacity": "32",
        "command_result_cache_capacity": "32",
        "transcript_buffer_capacity_chars": "4096",
        "inbound_audio_queue_capacity_ms": "500",
        "outbound_audio_queue_capacity_ms": "400",
        "max_consecutive_audio_overflows": "3",
        "operation_timeout_ms": "1000",
        "session_shutdown_timeout_ms": "2000",
        "backend_max_text_message_bytes": "65536",
        "backend_inbound_message_capacity": "64",
        "backend_authentication_timeout_ms": "5000",
        "backend_handshake_timeout_ms": "5000",
        "backend_inbound_sequence_capacity": "128",
        "backend_gateway_replay_capacity": "128",
        "backend_disconnect_grace_ms": "10000",
        "media_max_text_message_bytes": "65536",
        "media_max_binary_frame_bytes": "65536",
        "media_inbound_audio_capacity": "16",
        "media_outbound_audio_capacity": "16",
        "media_authentication_timeout_ms": "5000",
        "media_handshake_timeout_ms": "5000",
    }
    return {f"VOICEPATCH_{name.upper()}": value for name, value in values.items()}


def test_standalone_config_builds_typed_component_configs() -> None:
    environment = _environment() | {
        "VOICEPATCH_UTTERANCE_ENDPOINT_MS": "650",
        "VOICEPATCH_BACKEND_DISCONNECT_GRACE_MS": "8000",
        "VOICEPATCH_OUTBOUND_AUDIO_QUEUE_CAPACITY_MS": "300",
    }

    config = StandaloneConfig.from_env(environment)
    runtime = config.runtime_config()
    backend = config.backend_websocket_config()
    media = config.media_websocket_config()

    assert runtime.input_audio_format.sample_rate_hz == 16_000
    assert runtime.output_audio_format.sample_rate_hz == 24_000
    assert runtime.utterance_endpoint_ms == 650
    assert runtime.outbound_audio_queue_capacity_ms == 300
    assert backend.gateway_replay_capacity == 128
    assert backend.backend_disconnect_grace_ms == 8_000
    assert media.outbound_audio_capacity == 16


def test_standalone_config_rejects_missing_or_invalid_env_before_bind() -> None:
    missing = _environment()
    del missing["VOICEPATCH_CONTROL_QUEUE_CAPACITY"]
    invalid = _environment()
    invalid["VOICEPATCH_LISTENER_PORT"] = "70000"

    with pytest.raises(ValueError, match="VOICEPATCH_CONTROL_QUEUE_CAPACITY"):
        StandaloneConfig.from_env(missing)
    with pytest.raises(ValidationError):
        StandaloneConfig.from_env(invalid)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"VOICEPATCH_UTTERANCE_ENDPOINT_MS": "300"}, "pause notification"),
        ({"VOICEPATCH_INBOUND_AUDIO_QUEUE_CAPACITY_MS": "199"}, "pre-roll"),
        ({"VOICEPATCH_MEDIA_MAX_BINARY_FRAME_BYTES": "1"}, "media_max_binary_frame_bytes"),
    ],
)
def test_standalone_config_rejects_incompatible_limits_at_startup(
    overrides: dict[str, str], error: str
) -> None:
    environment = _environment() | overrides

    with pytest.raises(ValidationError, match=error):
        StandaloneConfig.from_env(environment)


def _dependencies() -> StandaloneDependencies:
    return StandaloneDependencies(
        vad_provider=FakeVADProvider(),
        stt_provider=FakeSTTProvider(),
        tts_provider=FakeTTSProvider(),
        ledger_store=InMemoryLedgerStore(),
        event_journal=RecordingEventJournal(),
        clock=ManualClock(),
        identifiers=DeterministicIdentifierSource(),
        attachment_authorizer=RoutingScopeAuthorizer(),
        media_authenticator=_MediaAuthenticator(),
        backend_authenticator=_BackendAuthenticator(),
        backend_capabilities={"output.content.plain_text": True},
        telemetry=TelemetryRecorder(),
    )


def test_standalone_composition_has_no_implicit_operational_routes() -> None:
    config = StandaloneConfig.from_env(_environment())
    process = create_standalone_process(config, _dependencies())

    websocket_paths = {
        route.path for route in process.app.routes if isinstance(route, WebSocketRoute)
    }
    http_paths = {route.path for route in process.app.routes if isinstance(route, Route)}

    assert websocket_paths == {"/v1/media", "/v1/sessions"}
    assert not http_paths


class _DrainJournal(RecordingEventJournal):
    def __init__(self) -> None:
        super().__init__()
        self.started_sessions: list[SessionId] = []

    async def start(self) -> None:
        pass

    async def append(self, event: JournalRecord) -> None:
        if isinstance(event, SessionStartedEvent):
            self.started_sessions.append(event.session_id)
        await super().append(event)

    async def flush(self, session_id: SessionId) -> None:
        if session_id == self.started_sessions[0]:
            await super().flush(session_id)
            print("ordinary session flushed", flush=True)
            return
        try:
            await asyncio.Future[None]()
        finally:
            print("stalled flush cancelled", flush=True)

    async def aclose(self) -> None:
        await super().aclose()
        print("journal closed", flush=True)


async def _serve_sigterm_fixture() -> None:
    journal = _DrainJournal()
    process = create_standalone_process(
        StandaloneConfig.from_env(),
        replace(_dependencies(), clock=SystemClock(), event_journal=journal),
        operational_http=True,
        resources=(journal,),
    )
    await process.run()


async def _wait_for_readiness(client: httpx.AsyncClient, code: int) -> None:
    async with asyncio.timeout(5):
        while True:
            try:
                if (await client.get("/readyz")).status_code == code:
                    return
            except httpx.ConnectError:
                pass
            await asyncio.sleep(0.02)


async def _wait_for_session(backend: ClientConnection, wire: BackendWireState) -> None:
    async for raw in backend:
        message = decode_message(raw)
        if "protocol_version" in message:
            wire.accept_handshake(message)
            continue
        accepted = wire.accept_envelope(message)
        await backend.send(json.dumps(accepted.acknowledgement))
        if accepted.payload["type"] == "session.started":
            return
    raise AssertionError("backend disconnected before session.started")


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX SIGTERM")
async def test_sigterm_keeps_probes_online_and_bounds_session_cleanup() -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    ws = f"ws://127.0.0.1:{port}"
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import runpy, sys; runpy.run_path(sys.argv[1], run_name='__main__')",
        __file__,
        env={
            **os.environ,
            **_environment(),
            "VOICEPATCH_LISTENER_PORT": str(port),
            "VOICEPATCH_PROCESS_SHUTDOWN_TIMEOUT_MS": "1600",
            "VOICEPATCH_SESSION_SHUTDOWN_TIMEOUT_MS": "10000",
        },
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        async with (
            asyncio.timeout(10),
            httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client,
            AsyncExitStack() as websocket_stack,
        ):
            await _wait_for_readiness(client, 200)
            connections: list[ClientConnection] = []
            for _ in range(2):
                backend = await websocket_stack.enter_async_context(connect(ws + "/v1/sessions"))
                media = await websocket_stack.enter_async_context(connect(ws + "/v1/media"))
                connections.extend((backend, media))
                wire = BackendWireState()
                await backend.send(json.dumps(wire.handshake_request()))
                await _connect(media)
                await media.send(json.dumps({"protocol_version": 1, "type": "media.start"}))
                await _wait_for_session(backend, wire)

            started = asyncio.get_running_loop().time()
            process.send_signal(signal.SIGTERM)
            await _wait_for_readiness(client, 503)
            live = await client.get("/livez")
            for endpoint in ("/v1/media", "/v1/sessions"):
                with pytest.raises(InvalidStatus) as rejected:
                    async with connect(ws + endpoint):
                        pytest.fail("WebSocket admitted during drain")
                assert rejected.value.response.status_code == 503
            output, _ = await asyncio.wait_for(process.communicate(), timeout=3)
            elapsed = asyncio.get_running_loop().time() - started
            await asyncio.gather(*(connection.wait_closed() for connection in connections))

        assert live.status_code == 200
        assert process.returncode == 0, output.decode()
        assert 1.0 <= elapsed < 2.5
        assert output.index(b"ordinary session flushed") < output.index(b"journal closed")
        assert output.index(b"stalled flush cancelled") < output.index(b"journal closed")
    finally:
        if process.returncode is None:
            process.kill()
            await process.communicate()


if __name__ == "__main__":
    asyncio.run(_serve_sigterm_fixture())
