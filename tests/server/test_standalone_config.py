import pytest
from pydantic import ValidationError
from starlette.routing import Route, WebSocketRoute

from voicepatch.adapters.auth import RoutingScopeAuthorizer
from voicepatch.contracts import (
    BackendAuthentication,
    BackendPrincipal,
    RoutingScopeId,
    SessionAuthentication,
    SessionPrincipal,
)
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
    config = StandaloneConfig.from_env(_environment())

    runtime = config.runtime_config()
    backend = config.backend_websocket_config()
    media = config.media_websocket_config()

    assert runtime.input_audio_format.sample_rate_hz == 16_000
    assert runtime.output_audio_format.sample_rate_hz == 24_000
    assert backend.gateway_replay_capacity == 128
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


def test_standalone_composition_has_no_implicit_operational_routes() -> None:
    config = StandaloneConfig.from_env(_environment())
    process = create_standalone_process(
        config,
        StandaloneDependencies(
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
        ),
    )

    websocket_paths = {
        route.path for route in process.app.routes if isinstance(route, WebSocketRoute)
    }
    http_paths = {route.path for route in process.app.routes if isinstance(route, Route)}

    assert websocket_paths == {"/v1/media", "/v1/sessions"}
    assert not http_paths
