import math
from abc import ABC, abstractmethod

from voicepatch.contracts import AudioFormat, AudioFrame

NANOSECONDS_PER_SECOND = 1_000_000_000


class StreamingPcmResampler(ABC):
    def __init__(self, input_format: AudioFormat, output_format: AudioFormat) -> None:
        self._input_format = input_format
        self._output_format = output_format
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
            self.reset()
        if self._origin_timestamp_ns is None:
            self._start_stream(frame)
        else:
            self._validate_timestamp(frame)

        output = self._convert(frame.data)
        self._input_sample_count += frame.sample_count
        expected_output_count = (
            self._input_sample_count * self._output_format.sample_rate_hz
        ) // self._input_format.sample_rate_hz
        if (
            self._output_sample_count + len(output) // self._output_format.frame_width_bytes
            > expected_output_count
        ):
            raise RuntimeError("resampler produced more samples than the input duration permits")
        return self._emit(output)

    def flush(self) -> tuple[AudioFrame, ...]:
        if self._flushed:
            return ()
        self._flushed = True
        remaining_samples = (
            self._input_sample_count
            * self._output_format.sample_rate_hz
            // self._input_format.sample_rate_hz
            - self._output_sample_count
        )
        drained = self._drain(remaining_samples)
        remaining_bytes = remaining_samples * self._output_format.frame_width_bytes
        if len(drained) < remaining_bytes:
            raise RuntimeError("resampler did not produce the complete stream tail")
        return self._emit(drained[:remaining_bytes])

    def reset(self) -> None:
        self._reset_native()
        self._origin_timestamp_ns = None
        self._input_sample_count = 0
        self._output_sample_count = 0
        self._next_sequence = 0
        self._pending_discontinuity = False
        self._reset_pending = True
        self._flushed = False

    def _start_stream(self, frame: AudioFrame) -> None:
        self._origin_timestamp_ns = frame.timestamp_ns
        self._next_sequence = frame.sequence
        self._pending_discontinuity = frame.discontinuity or self._reset_pending
        self._reset_pending = False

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

    def _emit(self, data: bytes) -> tuple[AudioFrame, ...]:
        if not data:
            return ()
        if self._origin_timestamp_ns is None:
            raise RuntimeError("resampler stream has no timestamp origin")
        frame = AudioFrame(
            data=data,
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

    @abstractmethod
    def _convert(self, data: bytes) -> bytes: ...

    @abstractmethod
    def _drain(self, remaining_samples: int) -> bytes: ...

    @abstractmethod
    def _reset_native(self) -> None: ...


class IdentityResampler:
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
