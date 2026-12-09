from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from voicepatch.contracts import AudioFormat


class STTInputMode(StrEnum):
    CONTINUOUS = "continuous"
    VAD_GATED = "vad_gated"


class SessionRuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    input_audio_format: AudioFormat
    output_audio_format: AudioFormat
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
    shutdown_timeout_ms: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_consistency(self) -> Self:
        if self.vad_end_threshold >= self.vad_start_threshold:
            raise ValueError("vad_end_threshold must be lower than vad_start_threshold")
        if self.pause_notification_ms >= self.utterance_endpoint_ms:
            raise ValueError("pause notification must precede utterance endpointing")
        if self.pre_roll_ms > self.inbound_audio_queue_capacity_ms:
            raise ValueError("pre-roll cannot exceed inbound audio queue capacity")
        _validate_sample_capacity(
            self.input_audio_format,
            self.pre_roll_ms,
            "pre_roll_ms",
        )
        _validate_sample_capacity(
            self.input_audio_format,
            self.inbound_audio_queue_capacity_ms,
            "inbound_audio_queue_capacity_ms",
        )
        _validate_sample_capacity(
            self.output_audio_format,
            self.outbound_audio_queue_capacity_ms,
            "outbound_audio_queue_capacity_ms",
        )
        return self


def _validate_sample_capacity(audio_format: AudioFormat, capacity_ms: int, field: str) -> None:
    if audio_format.sample_rate_hz * capacity_ms < 1_000:
        raise ValueError(f"{field} must hold at least one audio sample")


__all__ = ("STTInputMode", "SessionRuntimeConfig")
