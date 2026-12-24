import math
from enum import StrEnum

import numpy as np
import samplerate  # type: ignore[import-not-found]

from voicepatch.contracts import AudioFormat
from voicepatch.ports import AudioResampler

from ._stream import IdentityResampler, StreamingPcmResampler

DRAIN_MARGIN_OUTPUT_SAMPLES = 128


class ResamplingQuality(StrEnum):
    FASTEST = "sinc_fastest"
    MEDIUM = "sinc_medium"
    BEST = "sinc_best"


class LibsamplerateResampler(StreamingPcmResampler):
    def __init__(
        self,
        input_format: AudioFormat,
        output_format: AudioFormat,
        quality: ResamplingQuality = ResamplingQuality.MEDIUM,
    ) -> None:
        if input_format == output_format:
            raise ValueError("libsamplerate resampler requires different sample rates")
        super().__init__(input_format, output_format)
        self._ratio = output_format.sample_rate_hz / input_format.sample_rate_hz
        self._native = samplerate.Resampler(quality.value, channels=1)

    def _convert(self, data: bytes) -> bytes:
        return _encode_pcm(self._native.process(_decode_pcm(data), self._ratio, False))

    def _drain(self, remaining_samples: int) -> bytes:
        if remaining_samples <= 0:
            return b""
        drain_input_count = math.ceil(
            (remaining_samples + DRAIN_MARGIN_OUTPUT_SAMPLES) / self._ratio
        )
        padding = np.zeros(drain_input_count, dtype=np.float32)
        drained = self._native.process(padding, self._ratio, True)
        return _encode_pcm(drained[:remaining_samples])

    def _reset_native(self) -> None:
        self._native.reset()


class LibsamplerateResamplerFactory:
    def __init__(
        self,
        quality: ResamplingQuality = ResamplingQuality.MEDIUM,
    ) -> None:
        self._quality = quality

    def create(
        self,
        input_format: AudioFormat,
        output_format: AudioFormat,
    ) -> AudioResampler:
        if input_format == output_format:
            return IdentityResampler(input_format)
        return LibsamplerateResampler(input_format, output_format, self._quality)


def _decode_pcm(data: bytes) -> np.ndarray[tuple[int], np.dtype[np.float32]]:
    integer_samples = np.frombuffer(data, dtype="<i2")
    return integer_samples.astype(np.float32) / 32_768.0


def _encode_pcm(samples: np.ndarray[tuple[int], np.dtype[np.float32]]) -> bytes:
    clipped = np.clip(samples, -1.0, 32_767 / 32_768)
    integers = np.rint(clipped * 32_768).astype("<i2")
    return integers.tobytes()


__all__ = (
    "LibsamplerateResampler",
    "LibsamplerateResamplerFactory",
    "ResamplingQuality",
)
