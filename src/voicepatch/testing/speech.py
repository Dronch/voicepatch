import asyncio
import contextlib
from collections import deque
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from typing import Any

from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    CapabilityMap,
    SessionContext,
    SpeechObservation,
    TranscriptEvent,
    TTSRequest,
)

from .scenarios import AsyncOperationScenario, AsyncStreamScenario, ensure_open, run_scenario


class FakeVADSession:
    def __init__(
        self,
        observations: Iterable[SpeechObservation],
        *,
        observe: AsyncOperationScenario | None = None,
        close: AsyncOperationScenario | None = None,
    ) -> None:
        self._observations = deque(observations)
        self._observe_scenario = observe
        self._close_scenario = close
        self.observed_frames: list[AudioFrame] = []
        self.close_count = 0
        self.closed = False

    async def observe(self, frame: AudioFrame) -> SpeechObservation:
        ensure_open(self.closed, "VAD session")
        await run_scenario(self._observe_scenario)
        if not self._observations:
            raise AssertionError("fake VAD observation script is exhausted")
        self.observed_frames.append(frame)
        return self._observations.popleft()

    async def aclose(self) -> None:
        self.close_count += 1
        if self.closed:
            return
        await run_scenario(self._close_scenario)
        self.closed = True


class FakeVADProvider:
    def __init__(
        self,
        observations: Iterable[SpeechObservation] = (),
        *,
        capabilities: CapabilityMap | None = None,
        open_session: AsyncOperationScenario | None = None,
        observe: AsyncOperationScenario | None = None,
        close_session: AsyncOperationScenario | None = None,
    ) -> None:
        self._observations = tuple(observations)
        self._capabilities: CapabilityMap = dict(capabilities or {})
        self._open_scenario = open_session
        self._observe_scenario = observe
        self._close_scenario = close_session
        self.open_requests: list[tuple[SessionContext, AudioFormat]] = []
        self.sessions: list[FakeVADSession] = []

    @property
    def capabilities(self) -> CapabilityMap:
        return self._capabilities

    async def open_session(
        self,
        context: SessionContext,
        audio_format: AudioFormat,
    ) -> FakeVADSession:
        self.open_requests.append((context, audio_format))
        await run_scenario(self._open_scenario)
        session = FakeVADSession(
            self._observations,
            observe=self._observe_scenario,
            close=self._close_scenario,
        )
        self.sessions.append(session)
        return session


class FakeSTTSession:
    def __init__(
        self,
        events: AsyncStreamScenario[TranscriptEvent],
        *,
        write: AsyncOperationScenario | None = None,
        finish: AsyncOperationScenario | None = None,
        close: AsyncOperationScenario | None = None,
    ) -> None:
        self._events = events
        self._write_scenario = write
        self._finish_scenario = finish
        self._close_scenario = close
        self.written_frames: list[AudioFrame] = []
        self.recognition_epoch_count = 0
        self.finish_count = 0
        self.close_count = 0
        self.input_finished = False
        self.closed = False

    async def write(self, frame: AudioFrame) -> None:
        ensure_open(self.closed, "STT session")
        if self.input_finished:
            raise RuntimeError("STT input is already finished")
        await run_scenario(self._write_scenario)
        self.written_frames.append(frame)

    def events(self) -> AsyncIterator[TranscriptEvent]:
        return self._iterate_events()

    async def start_recognition_epoch(self) -> None:
        ensure_open(self.closed, "STT session")
        if self.input_finished:
            return
        self.recognition_epoch_count += 1

    async def finish_input(self) -> None:
        ensure_open(self.closed, "STT session")
        self.finish_count += 1
        if self.input_finished:
            return
        await run_scenario(self._finish_scenario)
        self.input_finished = True

    async def aclose(self) -> None:
        self.close_count += 1
        if self.closed:
            return
        await run_scenario(self._close_scenario)
        self.closed = True

    async def _iterate_events(self) -> AsyncIterator[TranscriptEvent]:
        ensure_open(self.closed, "STT session")
        async for event in self._events.iterate():
            ensure_open(self.closed, "STT session")
            yield event


class FakeSTTProvider:
    def __init__(
        self,
        events: AsyncStreamScenario[TranscriptEvent] | None = None,
        *,
        capabilities: CapabilityMap | None = None,
        open_session: AsyncOperationScenario | None = None,
        write: AsyncOperationScenario | None = None,
        finish: AsyncOperationScenario | None = None,
        close_session: AsyncOperationScenario | None = None,
    ) -> None:
        self._events = events or AsyncStreamScenario()
        self._capabilities: CapabilityMap = dict(capabilities or {})
        self._open_scenario = open_session
        self._write_scenario = write
        self._finish_scenario = finish
        self._close_scenario = close_session
        self.open_requests: list[tuple[SessionContext, AudioFormat, str | None]] = []
        self.sessions: list[FakeSTTSession] = []

    @property
    def capabilities(self) -> CapabilityMap:
        return self._capabilities

    async def open_session(
        self,
        context: SessionContext,
        audio_format: AudioFormat,
        language: str | None = None,
    ) -> FakeSTTSession:
        self.open_requests.append((context, audio_format, language))
        await run_scenario(self._open_scenario)
        session = FakeSTTSession(
            self._events,
            write=self._write_scenario,
            finish=self._finish_scenario,
            close=self._close_scenario,
        )
        self.sessions.append(session)
        return session


@dataclass(frozen=True, slots=True)
class FakeTTSGenerationScenario:
    audio: AsyncStreamScenario[AudioFrame]
    cancel: AsyncOperationScenario | None = None
    close: AsyncOperationScenario | None = None


class FakeTTSGeneration:
    def __init__(self, scenario: FakeTTSGenerationScenario) -> None:
        self._scenario = scenario
        self._cancelled_event = asyncio.Event()
        self.cancel_count = 0
        self.close_count = 0
        self.cancelled = False
        self.closed = False

    def audio(self) -> AsyncIterator[AudioFrame]:
        return self._iterate_audio()

    async def cancel(self) -> None:
        ensure_open(self.closed, "TTS generation")
        self.cancel_count += 1
        if self.cancelled:
            return
        await run_scenario(self._scenario.cancel)
        self.cancelled = True
        self._cancelled_event.set()

    async def aclose(self) -> None:
        self.close_count += 1
        if self.closed:
            return
        await run_scenario(self._scenario.close)
        self.closed = True

    async def _iterate_audio(self) -> AsyncIterator[AudioFrame]:
        ensure_open(self.closed, "TTS generation")
        iterator = self._scenario.audio.iterate()
        next_audio: asyncio.Task[AudioFrame] | None = None
        cancelled: asyncio.Task[bool] | None = None
        try:
            while not self.cancelled:
                next_audio = asyncio.create_task(anext(iterator))
                cancelled = asyncio.create_task(self._cancelled_event.wait())
                done, _ = await asyncio.wait(
                    (next_audio, cancelled),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if cancelled in done:
                    return
                await _cancel_and_wait(cancelled)
                cancelled = None
                completed_audio = next_audio
                next_audio = None
                try:
                    frame = completed_audio.result()
                except StopAsyncIteration:
                    return
                ensure_open(self.closed, "TTS generation")
                yield frame
        finally:
            if next_audio is not None:
                await _cancel_and_wait(next_audio)
            if cancelled is not None:
                await _cancel_and_wait(cancelled)
            await iterator.aclose()


class FakeTTSSession:
    def __init__(
        self,
        generations: Iterable[FakeTTSGenerationScenario],
        *,
        start: AsyncOperationScenario | None = None,
        close: AsyncOperationScenario | None = None,
    ) -> None:
        self._generation_scenarios = deque(generations)
        self._start_scenario = start
        self._close_scenario = close
        self.requests: list[TTSRequest] = []
        self.generations: list[FakeTTSGeneration] = []
        self.close_count = 0
        self.closed = False

    async def start_generation(self, request: TTSRequest) -> FakeTTSGeneration:
        ensure_open(self.closed, "TTS session")
        await run_scenario(self._start_scenario)
        if not self._generation_scenarios:
            raise AssertionError("fake TTS generation script is exhausted")
        generation = FakeTTSGeneration(self._generation_scenarios.popleft())
        self.requests.append(request)
        self.generations.append(generation)
        return generation

    async def aclose(self) -> None:
        self.close_count += 1
        if self.closed:
            return
        await run_scenario(self._close_scenario)
        self.closed = True


class FakeTTSProvider:
    def __init__(
        self,
        generations: Iterable[FakeTTSGenerationScenario] = (),
        *,
        capabilities: CapabilityMap | None = None,
        open_session: AsyncOperationScenario | None = None,
        start_generation: AsyncOperationScenario | None = None,
        close_session: AsyncOperationScenario | None = None,
    ) -> None:
        self._generation_scenarios = tuple(generations)
        self._capabilities: CapabilityMap = dict(capabilities or {})
        self._open_scenario = open_session
        self._start_scenario = start_generation
        self._close_scenario = close_session
        self.open_requests: list[SessionContext] = []
        self.sessions: list[FakeTTSSession] = []

    @property
    def capabilities(self) -> CapabilityMap:
        return self._capabilities

    async def open_session(self, context: SessionContext) -> FakeTTSSession:
        self.open_requests.append(context)
        await run_scenario(self._open_scenario)
        session = FakeTTSSession(
            self._generation_scenarios,
            start=self._start_scenario,
            close=self._close_scenario,
        )
        self.sessions.append(session)
        return session


class PassthroughResampler:
    def __init__(self, audio_format: AudioFormat) -> None:
        self._audio_format = audio_format

    def process(self, frame: AudioFrame) -> tuple[AudioFrame, ...]:
        if (
            frame.sample_rate_hz != self._audio_format.sample_rate_hz
            or frame.channels != self._audio_format.channels
            or frame.sample_format is not self._audio_format.sample_format
        ):
            raise ValueError("audio frame format does not match passthrough resampler")
        return (frame,)

    def flush(self) -> tuple[AudioFrame, ...]:
        return ()

    def reset(self) -> None:
        return None


class PassthroughResamplerFactory:
    def create(
        self,
        input_format: AudioFormat,
        output_format: AudioFormat,
    ) -> PassthroughResampler:
        if input_format != output_format:
            raise ValueError("passthrough resampler requires identical formats")
        return PassthroughResampler(input_format)


async def _cancel_and_wait(task: asyncio.Future[Any]) -> None:
    if not task.done():
        task.cancel()
    with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration):
        await task


__all__ = (
    "FakeSTTProvider",
    "FakeSTTSession",
    "FakeTTSGeneration",
    "FakeTTSGenerationScenario",
    "FakeTTSProvider",
    "FakeTTSSession",
    "FakeVADProvider",
    "FakeVADSession",
    "PassthroughResampler",
    "PassthroughResamplerFactory",
)
