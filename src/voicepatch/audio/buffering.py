import asyncio
from collections import deque
from dataclasses import dataclass, replace
from fractions import Fraction

from voicepatch.contracts import AudioFormat, AudioFrame


class AudioQueueClosed(RuntimeError):
    pass


class AudioQueueEmpty(RuntimeError):
    pass


class AudioFrameTooLarge(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class DroppedAudio:
    frame_count: int
    sample_count: int
    sample_rate_hz: int

    @property
    def duration_ms(self) -> Fraction:
        return Fraction(self.sample_count * 1_000, self.sample_rate_hz)


class InboundAudioQueue:
    def __init__(self, audio_format: AudioFormat, capacity_ms: int) -> None:
        self._audio_format = audio_format
        self._capacity_samples = _capacity_samples(audio_format, capacity_ms)
        self._frames: deque[AudioFrame] = deque()
        self._sample_count = 0
        self._getters: deque[asyncio.Future[None]] = deque()
        self._closed = False

    @property
    def audio_format(self) -> AudioFormat:
        return self._audio_format

    @property
    def capacity_samples(self) -> int:
        return self._capacity_samples

    @property
    def queued_sample_count(self) -> int:
        return self._sample_count

    @property
    def queued_duration_ms(self) -> Fraction:
        return Fraction(self._sample_count * 1_000, self._audio_format.sample_rate_hz)

    @property
    def closed(self) -> bool:
        return self._closed

    def qsize(self) -> int:
        return len(self._frames)

    def put(self, frame: AudioFrame) -> DroppedAudio:
        if self._closed:
            raise AudioQueueClosed
        _validate_frame_format(frame, self._audio_format)
        if frame.sample_count > self._capacity_samples:
            raise AudioFrameTooLarge("audio frame exceeds queue capacity")

        dropped_frames = 0
        dropped_samples = 0
        while self._sample_count + frame.sample_count > self._capacity_samples:
            dropped = self._frames.popleft()
            self._sample_count -= dropped.sample_count
            dropped_frames += 1
            dropped_samples += dropped.sample_count

        if dropped_frames:
            if self._frames:
                self._frames[0] = replace(self._frames[0], discontinuity=True)
            else:
                frame = replace(frame, discontinuity=True)

        self._frames.append(frame)
        self._sample_count += frame.sample_count
        _wake_next(self._getters)
        return DroppedAudio(
            frame_count=dropped_frames,
            sample_count=dropped_samples,
            sample_rate_hz=self._audio_format.sample_rate_hz,
        )

    async def get(self) -> AudioFrame:
        while not self._frames:
            if self._closed:
                raise AudioQueueClosed
            waiter = asyncio.get_running_loop().create_future()
            self._getters.append(waiter)
            try:
                await waiter
            finally:
                _remove_waiter(self._getters, waiter)
                if self._frames:
                    _wake_next(self._getters)

        return self._pop_frame()

    def get_nowait(self) -> AudioFrame:
        if self._frames:
            return self._pop_frame()
        if self._closed:
            raise AudioQueueClosed
        raise AudioQueueEmpty

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _wake_all(self._getters)

    def _pop_frame(self) -> AudioFrame:
        frame = self._frames.popleft()
        self._sample_count -= frame.sample_count
        return frame


class AudioPreRollBuffer:
    def __init__(self, audio_format: AudioFormat, capacity_ms: int) -> None:
        self._audio_format = audio_format
        self._capacity_samples = _capacity_samples(audio_format, capacity_ms)
        self._frames: deque[AudioFrame] = deque()
        self._sample_count = 0

    @property
    def sample_count(self) -> int:
        return self._sample_count

    @property
    def duration_ms(self) -> Fraction:
        return Fraction(self._sample_count * 1_000, self._audio_format.sample_rate_hz)

    def append(self, frame: AudioFrame) -> None:
        _validate_frame_format(frame, self._audio_format)
        if frame.sample_count > self._capacity_samples:
            raise AudioFrameTooLarge("audio frame exceeds pre-roll capacity")

        while self._sample_count + frame.sample_count > self._capacity_samples:
            removed = self._frames.popleft()
            self._sample_count -= removed.sample_count
        self._frames.append(frame)
        self._sample_count += frame.sample_count

    def frames(self) -> tuple[AudioFrame, ...]:
        return tuple(self._frames)

    def clear(self) -> None:
        self._frames.clear()
        self._sample_count = 0


def _capacity_samples(audio_format: AudioFormat, capacity_ms: int) -> int:
    if capacity_ms <= 0:
        raise ValueError("capacity_ms must be positive")
    capacity_samples = audio_format.sample_rate_hz * capacity_ms // 1_000
    if capacity_samples == 0:
        raise ValueError("capacity_ms must hold at least one audio sample")
    return capacity_samples


def _validate_frame_format(frame: AudioFrame, expected: AudioFormat) -> None:
    if (
        frame.sample_rate_hz != expected.sample_rate_hz
        or frame.channels != expected.channels
        or frame.sample_format is not expected.sample_format
    ):
        raise ValueError("audio frame format does not match buffer format")


def _remove_waiter(
    waiters: deque[asyncio.Future[None]],
    waiter: asyncio.Future[None],
) -> None:
    try:
        waiters.remove(waiter)
    except ValueError:
        return


def _wake_next(waiters: deque[asyncio.Future[None]]) -> None:
    while waiters:
        waiter = waiters.popleft()
        if not waiter.done():
            waiter.set_result(None)
            return


def _wake_all(waiters: deque[asyncio.Future[None]]) -> None:
    while waiters:
        waiter = waiters.popleft()
        if not waiter.done():
            waiter.set_result(None)


__all__ = (
    "AudioFrameTooLarge",
    "AudioPreRollBuffer",
    "AudioQueueClosed",
    "AudioQueueEmpty",
    "DroppedAudio",
    "InboundAudioQueue",
)
