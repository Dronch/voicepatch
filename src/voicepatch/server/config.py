import os
from collections.abc import Mapping
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from voicepatch import SessionRegistryConfig, SessionRuntimeConfig, STTInputMode
from voicepatch.contracts import AudioFormat, RoutingScopeId, SampleFormat

from .backend import BackendWebSocketConfig
from .media import MediaWebSocketConfig

ENV_PREFIX = "VOICEPATCH_"


class StandaloneConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    listener_host: str
    listener_port: int = Field(ge=1, le=65_535)
    process_shutdown_timeout_ms: int = Field(gt=0)
    routing_scope: RoutingScopeId

    pending_media_capacity: int = Field(gt=0)
    pending_backend_capacity: int = Field(gt=0)
    active_session_capacity: int = Field(gt=0)
    admission_timeout_ms: int = Field(gt=0)

    input_sample_rate_hz: int = Field(gt=0)
    output_sample_rate_hz: int = Field(gt=0)
    stt_input_mode: STTInputMode
    vad_start_threshold: float = Field(gt=0.0, le=1.0)
    vad_end_threshold: float = Field(ge=0.0, lt=1.0)
    speech_start_confirmation_ms: int = Field(gt=0)
    pause_notification_ms: int = Field(gt=0)
    utterance_endpoint_ms: int = Field(gt=0)
    pre_roll_ms: int = Field(gt=0)
    control_queue_capacity: int = Field(gt=0)
    command_result_cache_capacity: int = Field(gt=0)
    transcript_buffer_capacity_chars: int = Field(gt=0)
    inbound_audio_queue_capacity_ms: int = Field(gt=0)
    outbound_audio_queue_capacity_ms: int = Field(gt=0)
    max_consecutive_audio_overflows: int = Field(gt=0)
    operation_timeout_ms: int = Field(gt=0)
    session_shutdown_timeout_ms: int = Field(gt=0)

    backend_max_text_message_bytes: int = Field(gt=0)
    backend_inbound_message_capacity: int = Field(gt=0)
    backend_authentication_timeout_ms: int = Field(gt=0)
    backend_handshake_timeout_ms: int = Field(gt=0)
    backend_inbound_sequence_capacity: int = Field(gt=0)
    backend_gateway_replay_capacity: int = Field(gt=0)
    backend_disconnect_grace_ms: int = Field(gt=0)

    media_max_text_message_bytes: int = Field(gt=0)
    media_max_binary_frame_bytes: int = Field(ge=SampleFormat.PCM_S16LE.bytes_per_sample)
    media_inbound_audio_capacity: int = Field(gt=0)
    media_outbound_audio_capacity: int = Field(gt=0)
    media_authentication_timeout_ms: int = Field(gt=0)
    media_handshake_timeout_ms: int = Field(gt=0)

    @field_validator("listener_host", "routing_scope")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value cannot be blank")
        return value

    @model_validator(mode="after")
    def validate_runtime_limits(self) -> Self:
        self.runtime_config()
        return self

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Self:
        source = os.environ if environ is None else environ
        names = {field: f"{ENV_PREFIX}{field.upper()}" for field in cls.model_fields}
        missing = [env_name for field, env_name in names.items() if env_name not in source]
        if missing:
            raise ValueError(f"missing environment variables: {', '.join(sorted(missing))}")
        return cls.model_validate({field: source[env_name] for field, env_name in names.items()})

    def registry_config(self) -> SessionRegistryConfig:
        return SessionRegistryConfig(
            pending_media_capacity=self.pending_media_capacity,
            pending_backend_capacity=self.pending_backend_capacity,
            active_session_capacity=self.active_session_capacity,
            admission_timeout_ms=self.admission_timeout_ms,
        )

    def runtime_config(self) -> SessionRuntimeConfig:
        return SessionRuntimeConfig(
            input_audio_format=AudioFormat(sample_rate_hz=self.input_sample_rate_hz),
            output_audio_format=AudioFormat(sample_rate_hz=self.output_sample_rate_hz),
            stt_input_mode=self.stt_input_mode,
            vad_start_threshold=self.vad_start_threshold,
            vad_end_threshold=self.vad_end_threshold,
            speech_start_confirmation_ms=self.speech_start_confirmation_ms,
            pause_notification_ms=self.pause_notification_ms,
            utterance_endpoint_ms=self.utterance_endpoint_ms,
            pre_roll_ms=self.pre_roll_ms,
            control_queue_capacity=self.control_queue_capacity,
            command_result_cache_capacity=self.command_result_cache_capacity,
            transcript_buffer_capacity_chars=self.transcript_buffer_capacity_chars,
            inbound_audio_queue_capacity_ms=self.inbound_audio_queue_capacity_ms,
            outbound_audio_queue_capacity_ms=self.outbound_audio_queue_capacity_ms,
            max_consecutive_audio_overflows=self.max_consecutive_audio_overflows,
            operation_timeout_ms=self.operation_timeout_ms,
            shutdown_timeout_ms=self.session_shutdown_timeout_ms,
        )

    def backend_websocket_config(self) -> BackendWebSocketConfig:
        return BackendWebSocketConfig(
            max_text_message_bytes=self.backend_max_text_message_bytes,
            inbound_message_capacity=self.backend_inbound_message_capacity,
            authentication_timeout_ms=self.backend_authentication_timeout_ms,
            handshake_timeout_ms=self.backend_handshake_timeout_ms,
            inbound_sequence_capacity=self.backend_inbound_sequence_capacity,
            gateway_replay_capacity=self.backend_gateway_replay_capacity,
            backend_disconnect_grace_ms=self.backend_disconnect_grace_ms,
        )

    def media_websocket_config(self) -> MediaWebSocketConfig:
        return MediaWebSocketConfig(
            max_text_message_bytes=self.media_max_text_message_bytes,
            max_binary_frame_bytes=self.media_max_binary_frame_bytes,
            inbound_audio_capacity=self.media_inbound_audio_capacity,
            outbound_audio_capacity=self.media_outbound_audio_capacity,
            authentication_timeout_ms=self.media_authentication_timeout_ms,
            handshake_timeout_ms=self.media_handshake_timeout_ms,
        )


__all__ = ("StandaloneConfig",)
