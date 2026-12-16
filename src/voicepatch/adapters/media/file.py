from __future__ import annotations

import asyncio
import time
import wave
from collections.abc import AsyncIterator
from enum import StrEnum
from pathlib import Path

from voicepatch.contracts import AudioFormat, AudioFrame, CapabilityMap, SampleFormat
from voicepatch.ports import Clock

NANOSECONDS_PER_SECOND = 1_000_000_000


class FileMediaTiming(StrEnum):
    ACCELERATED = "accelerated"
    REALTIME = "realtime"


class FileMediaTransport:
    def __init__(
        self,
        input_path: Path,
        output_path: Path,
        *,
        timing: FileMediaTiming = FileMediaTiming.ACCELERATED,
        frame_duration_ms: int = 20,
        trailing_silence_ms: int = 0,
        input_speed: float | None = None,
        clock: Clock | None = None,
    ) -> None:
        if frame_duration_ms <= 0:
            raise ValueError("frame_duration_ms must be positive")
        if trailing_silence_ms < 0:
            raise ValueError("trailing_silence_ms must be non-negative")
        if input_speed is not None and input_speed <= 0:
            raise ValueError("input_speed must be positive")
        self._input_path = input_path
        self._output_path = output_path
        self._timing = timing
        self._frame_duration_ms = frame_duration_ms
        self._trailing_silence_ms = trailing_silence_ms
        self._input_speed = input_speed
        self._clock = clock or _SystemClock()
        self._input_format = _read_wave_format(input_path)
        if self._input_format.sample_rate_hz * frame_duration_ms % 1_000:
            raise ValueError("frame duration must contain a whole number of samples")
        self._output_writer: wave.Wave_write | None = None
        self._output_format: AudioFormat | None = None
        self._output_started_at_ns: int | None = None
        self._output_sample_count = 0
        self._closed = False
        self.break_count = 0
        self.input_started_at_ns: int | None = None
        self.input_finished_at_ns: int | None = None
        self.first_output_at_ns: int | None = None
        self.last_output_at_ns: int | None = None

    @property
    def capabilities(self) -> CapabilityMap:
        return {}

    @property
    def input_format(self) -> AudioFormat:
        return self._input_format

    @property
    def output_format(self) -> AudioFormat | None:
        return self._output_format

    @property
    def output_sample_count(self) -> int:
        return self._output_sample_count

    def incoming_audio(self) -> AsyncIterator[AudioFrame]:
        return self._incoming_audio()

    async def send_audio(self, frame: AudioFrame) -> None:
        self._ensure_open()
        frame_format = AudioFormat(
            sample_rate_hz=frame.sample_rate_hz,
            channels=frame.channels,
            sample_format=frame.sample_format,
        )
        if self._output_format is None:
            self._output_format = frame_format
            self._output_started_at_ns = self._clock.monotonic_ns()
            self.first_output_at_ns = self._output_started_at_ns
            self._output_writer = await asyncio.to_thread(
                _open_wave_writer,
                self._output_path,
                frame_format,
            )
        elif frame_format != self._output_format:
            raise ValueError("output audio format changed within one file session")

        if self._timing is FileMediaTiming.REALTIME:
            assert self._output_started_at_ns is not None
            await self._clock.sleep_until_ns(
                self._output_started_at_ns
                + self._output_sample_count * NANOSECONDS_PER_SECOND // frame.sample_rate_hz
            )

        assert self._output_writer is not None
        await asyncio.to_thread(self._output_writer.writeframesraw, frame.data)
        self._output_sample_count += frame.sample_count
        self.last_output_at_ns = self._clock.monotonic_ns()

    async def break_playback(self) -> None:
        self._ensure_open()
        self.break_count += 1

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._output_writer is not None:
            await asyncio.to_thread(self._output_writer.close)
            self._output_writer = None

    async def _incoming_audio(self) -> AsyncIterator[AudioFrame]:
        self._ensure_open()
        frame_sample_count = self._input_format.sample_rate_hz * self._frame_duration_ms // 1_000
        silence_sample_count = (
            self._input_format.sample_rate_hz * self._trailing_silence_ms // 1_000
        )
        reader = await asyncio.to_thread(wave.open, str(self._input_path), "rb")
        sequence = 0
        sample_offset = 0
        started_at_ns = self._clock.monotonic_ns()
        self.input_started_at_ns = started_at_ns
        try:
            while True:
                data = await asyncio.to_thread(reader.readframes, frame_sample_count)
                if not data:
                    break
                await self._pace_input(started_at_ns, sample_offset)
                yield _audio_frame(data, self._input_format, sample_offset, sequence)
                sample_offset += len(data) // self._input_format.frame_width_bytes
                sequence += 1

            while silence_sample_count:
                current_sample_count = min(frame_sample_count, silence_sample_count)
                await self._pace_input(started_at_ns, sample_offset)
                yield _audio_frame(
                    bytes(current_sample_count * self._input_format.frame_width_bytes),
                    self._input_format,
                    sample_offset,
                    sequence,
                )
                sample_offset += current_sample_count
                sequence += 1
                silence_sample_count -= current_sample_count
        finally:
            self.input_finished_at_ns = self._clock.monotonic_ns()
            await asyncio.to_thread(reader.close)

    async def _pace_input(self, started_at_ns: int, sample_offset: int) -> None:
        speed = 1.0 if self._timing is FileMediaTiming.REALTIME else self._input_speed
        if speed is not None:
            await self._clock.sleep_until_ns(
                started_at_ns
                + int(
                    sample_offset
                    * NANOSECONDS_PER_SECOND
                    / self._input_format.sample_rate_hz
                    / speed
                )
            )

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("file media transport is closed")


class _SystemClock:
    def monotonic_ns(self) -> int:
        return time.monotonic_ns()

    async def sleep_until_ns(self, deadline_ns: int) -> None:
        remaining_ns = deadline_ns - self.monotonic_ns()
        if remaining_ns > 0:
            await asyncio.sleep(remaining_ns / NANOSECONDS_PER_SECOND)


def _read_wave_format(path: Path) -> AudioFormat:
    with wave.open(str(path), "rb") as reader:
        if reader.getcomptype() != "NONE":
            raise ValueError("input WAVE must contain uncompressed PCM")
        if reader.getsampwidth() != SampleFormat.PCM_S16LE.bytes_per_sample:
            raise ValueError("input WAVE must use 16-bit PCM")
        return AudioFormat(
            sample_rate_hz=reader.getframerate(),
            channels=reader.getnchannels(),
            sample_format=SampleFormat.PCM_S16LE,
        )


def _open_wave_writer(path: Path, audio_format: AudioFormat) -> wave.Wave_write:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = wave.open(str(path), "wb")  # noqa: SIM115
    writer.setnchannels(audio_format.channels)
    writer.setsampwidth(audio_format.sample_format.bytes_per_sample)
    writer.setframerate(audio_format.sample_rate_hz)
    return writer


def _audio_frame(
    data: bytes,
    audio_format: AudioFormat,
    sample_offset: int,
    sequence: int,
) -> AudioFrame:
    return AudioFrame(
        data=data,
        sample_rate_hz=audio_format.sample_rate_hz,
        channels=audio_format.channels,
        sample_format=audio_format.sample_format,
        timestamp_ns=sample_offset * NANOSECONDS_PER_SECOND // audio_format.sample_rate_hz,
        sequence=sequence,
    )


__all__ = ("FileMediaTiming", "FileMediaTransport")
