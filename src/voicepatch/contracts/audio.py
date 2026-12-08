from dataclasses import dataclass
from enum import StrEnum


class SampleFormat(StrEnum):
    PCM_S16LE = "pcm_s16le"

    @property
    def bytes_per_sample(self) -> int:
        return 2


@dataclass(frozen=True, slots=True)
class AudioFormat:
    sample_rate_hz: int
    channels: int = 1
    sample_format: SampleFormat = SampleFormat.PCM_S16LE

    def __post_init__(self) -> None:
        _validate_format(self.sample_rate_hz, self.channels, self.sample_format)

    @property
    def frame_width_bytes(self) -> int:
        return self.channels * self.sample_format.bytes_per_sample


@dataclass(frozen=True, slots=True)
class AudioFrame:
    data: bytes
    sample_rate_hz: int
    channels: int
    sample_format: SampleFormat
    timestamp_ns: int
    sequence: int
    discontinuity: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.data, bytes):
            raise TypeError("data must be immutable bytes")
        if not self.data:
            raise ValueError("data must contain at least one audio sample")
        _validate_format(self.sample_rate_hz, self.channels, self.sample_format)
        if self.timestamp_ns < 0:
            raise ValueError("timestamp_ns must be non-negative")
        if self.sequence < 0:
            raise ValueError("sequence must be non-negative")
        if len(self.data) % self.frame_width_bytes:
            raise ValueError("data length must align to the audio frame width")

    @property
    def frame_width_bytes(self) -> int:
        return self.channels * self.sample_format.bytes_per_sample

    @property
    def sample_count(self) -> int:
        return len(self.data) // self.frame_width_bytes


def _validate_format(
    sample_rate_hz: int,
    channels: int,
    sample_format: SampleFormat,
) -> None:
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    if channels != 1:
        raise ValueError("canonical audio must be mono")
    if sample_format is not SampleFormat.PCM_S16LE:
        raise ValueError("canonical audio must use PCM S16LE")


__all__ = ("AudioFormat", "AudioFrame", "SampleFormat")
