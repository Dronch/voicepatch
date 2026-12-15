import math
from enum import StrEnum

import numpy as np
import samplerate  # type: ignore[import-not-found]

from voicepatch.contracts import AudioFormat, AudioFrame
from voicepatch.ports import AudioResampler

NANOSECONDS_PER_SECOND = 1_000_000_000
DRAIN_MARGIN_OUTPUT_SAMPLES = 128


class ResamplingQuality(StrEnum):
    FASTEST = "sinc_fastest"
    MEDIUM = "sinc_medium"
    BEST = "sinc_best"


class LibsamplerateResampler:
    def __init__(
        self,
        input_format: AudioFormat,
        output_format: AudioFormat,
        quality: ResamplingQuality = ResamplingQuality.MEDIUM,
    ) -> None:
        if input_format == output_format:
            raise ValueError("libsamplerate resampler requires different sample rates")
        self._input_format = input_format
        self._output_format = output_format
        self._quality = quality
        self._ratio = output_format.sample_rate_hz / input_format.sample_rate_hz
        self._native = samplerate.Resampler(quality.value, channels=1)
        self._origin_timestamp_ns: int | None = None
        self._input_sample_count = 0
        self._output_sample_count = 0
        self._next_sequence = 0
        self._pending_discontinuity = False
        self._reset_pending = False
        self._flushed = False

    def process(self, frame: AudioFrame) -> tuple[AudioFrame, ...]:
        if self._flushed:
            raise RuntimeError("resampler input is already flushed")
        self._validate_frame_format(frame)

        if frame.discontinuity and self._origin_timestamp_ns is not None:
            self._reset_stream(mark_discontinuity=True)
        if self._origin_timestamp_ns is None:
            self._start_stream(frame)
        else:
            self._validate_timestamp(frame)

        input_samples = _decode_pcm(frame.data)
        output_samples = self._native.process(input_samples, self._ratio, False)
        self._input_sample_count += frame.sample_count
        expected_output_count = (
            self._input_sample_count * self._output_format.sample_rate_hz
        ) // self._input_format.sample_rate_hz
        if self._output_sample_count + len(output_samples) > expected_output_count:
            raise RuntimeError("resampler produced more samples than the input duration permits")
        return self._emit(output_samples)

    def flush(self) -> tuple[AudioFrame, ...]:
        if self._flushed:
            return ()
        self._flushed = True
        if self._origin_timestamp_ns is None:
            return ()

        expected_output_count = (
            self._input_sample_count * self._output_format.sample_rate_hz
        ) // self._input_format.sample_rate_hz
        remaining_samples = expected_output_count - self._output_sample_count
        if remaining_samples <= 0:
            return ()

        drain_input_count = math.ceil(
            (remaining_samples + DRAIN_MARGIN_OUTPUT_SAMPLES) / self._ratio
        )
        padding = np.zeros(drain_input_count, dtype=np.float32)
        drained = self._native.process(padding, self._ratio, True)
        if len(drained) < remaining_samples:
            raise RuntimeError("resampler did not produce the complete stream tail")
        return self._emit(drained[:remaining_samples])

    def reset(self) -> None:
        self._reset_stream(mark_discontinuity=True)

    def _start_stream(self, frame: AudioFrame) -> None:
        self._origin_timestamp_ns = frame.timestamp_ns
        self._next_sequence = frame.sequence
        self._pending_discontinuity = frame.discontinuity or self._reset_pending
        self._reset_pending = False

    def _reset_stream(self, *, mark_discontinuity: bool) -> None:
        self._native.reset()
        self._origin_timestamp_ns = None
        self._input_sample_count = 0
        self._output_sample_count = 0
        self._next_sequence = 0
        self._pending_discontinuity = False
        self._reset_pending = mark_discontinuity
        self._flushed = False

    def _validate_frame_format(self, frame: AudioFrame) -> None:
        if (
            frame.sample_rate_hz != self._input_format.sample_rate_hz
            or frame.channels != self._input_format.channels
            or frame.sample_format is not self._input_format.sample_format
        ):
            raise ValueError("audio frame format does not match resampler input")

    def _validate_timestamp(self, frame: AudioFrame) -> None:
        if self._origin_timestamp_ns is None:
            raise RuntimeError("resampler stream has no timestamp origin")
        expected_timestamp_ns = (
            self._origin_timestamp_ns
            + (self._input_sample_count * NANOSECONDS_PER_SECOND)
            // self._input_format.sample_rate_hz
        )
        tolerance_ns = math.ceil(NANOSECONDS_PER_SECOND / self._input_format.sample_rate_hz)
        if abs(frame.timestamp_ns - expected_timestamp_ns) > tolerance_ns:
            raise ValueError("timestamp discontinuity must be marked on the input frame")

    def _emit(
        self, samples: np.ndarray[tuple[int], np.dtype[np.float32]]
    ) -> tuple[AudioFrame, ...]:
        if not len(samples):
            return ()
        if self._origin_timestamp_ns is None:
            raise RuntimeError("resampler stream has no timestamp origin")
        frame = AudioFrame(
            data=_encode_pcm(samples),
            sample_rate_hz=self._output_format.sample_rate_hz,
            channels=self._output_format.channels,
            sample_format=self._output_format.sample_format,
            timestamp_ns=self._origin_timestamp_ns
            + (self._output_sample_count * NANOSECONDS_PER_SECOND)
            // self._output_format.sample_rate_hz,
            sequence=self._next_sequence,
            discontinuity=self._pending_discontinuity,
        )
        self._output_sample_count += frame.sample_count
        self._next_sequence += 1
        self._pending_discontinuity = False
        return (frame,)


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
            return _IdentityResampler(input_format)
        return LibsamplerateResampler(input_format, output_format, self._quality)


class _IdentityResampler:
    def __init__(self, audio_format: AudioFormat) -> None:
        self._audio_format = audio_format
        self._flushed = False

    def process(self, frame: AudioFrame) -> tuple[AudioFrame, ...]:
        if self._flushed:
            raise RuntimeError("resampler input is already flushed")
        if (
            frame.sample_rate_hz != self._audio_format.sample_rate_hz
            or frame.channels != self._audio_format.channels
            or frame.sample_format is not self._audio_format.sample_format
        ):
            raise ValueError("audio frame format does not match resampler input")
        return (frame,)

    def flush(self) -> tuple[AudioFrame, ...]:
        self._flushed = True
        return ()

    def reset(self) -> None:
        self._flushed = False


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
