from typing import Any

import pytest
from pydantic import ValidationError

from voicepatch.contracts import AudioFormat
from voicepatch.runtime.config import SessionRuntimeConfig, STTInputMode


def _config_values() -> dict[str, Any]:
    return {
        "input_audio_format": AudioFormat(sample_rate_hz=16_000),
        "output_audio_format": AudioFormat(sample_rate_hz=24_000),
        "stt_input_mode": STTInputMode.VAD_GATED,
        "vad_start_threshold": 0.7,
        "vad_end_threshold": 0.3,
        "speech_start_confirmation_ms": 80,
        "pause_notification_ms": 300,
        "utterance_endpoint_ms": 700,
        "pre_roll_ms": 200,
        "control_queue_capacity": 64,
        "command_result_cache_capacity": 128,
        "transcript_buffer_capacity_chars": 4_096,
        "inbound_audio_queue_capacity_ms": 500,
        "outbound_audio_queue_capacity_ms": 400,
        "max_consecutive_audio_overflows": 3,
        "operation_timeout_ms": 2_000,
        "shutdown_timeout_ms": 5_000,
    }


def test_session_runtime_config_accepts_explicit_consistent_limits() -> None:
    config = SessionRuntimeConfig(**_config_values())

    assert config.stt_input_mode is STTInputMode.VAD_GATED


@pytest.mark.parametrize(
    "overrides",
    [
        {"vad_end_threshold": 0.7},
        {"pause_notification_ms": 700},
        {"pre_roll_ms": 501},
        {"control_queue_capacity": 0},
        {"command_result_cache_capacity": 0},
        {"transcript_buffer_capacity_chars": 0},
    ],
)
def test_session_runtime_config_rejects_inconsistent_limits(
    overrides: dict[str, Any],
) -> None:
    values = _config_values() | overrides

    with pytest.raises(ValidationError):
        SessionRuntimeConfig(**values)
