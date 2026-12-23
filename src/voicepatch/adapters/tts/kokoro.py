from __future__ import annotations

import asyncio
import importlib
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt

from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    CapabilityMap,
    ContentFormat,
    SampleFormat,
    SessionContext,
    TTSRequest,
)
from voicepatch.ports import TTSGeneration, TTSSession

SAMPLE_RATE_HZ = 24_000
FRAME_SAMPLE_COUNT = 480
NANOSECONDS_PER_SECOND = 1_000_000_000
KOKORO_82M_V1_MANIFEST_PATH = Path(__file__).with_name("kokoro-82m-v1.0.json")
type FloatArray = npt.NDArray[np.float32]
type ProgressCallback = Callable[[FloatArray, float], int]


class _GeneratedAudio(Protocol):
    samples: FloatArray
    sample_rate: int


class _OfflineTts(Protocol):
    sample_rate: int
    num_speakers: int

    def generate(
        self,
        text: str,
        sid: int = 0,
        speed: float = 1.0,
        callback: ProgressCallback | None = None,
    ) -> _GeneratedAudio: ...


class _KeywordFactory(Protocol):
    def __call__(self, **kwargs: object) -> object: ...


class _OfflineTtsFactory(Protocol):
    def __call__(self, config: object) -> _OfflineTts: ...


class _SherpaModule(Protocol):
    OfflineTtsKokoroModelConfig: _KeywordFactory
    OfflineTtsModelConfig: _KeywordFactory
    OfflineTtsConfig: _KeywordFactory
    OfflineTts: _OfflineTtsFactory


class _BoundedSynthesis:
    def __init__(self, concurrency: int) -> None:
        if concurrency <= 0:
            raise ValueError("synthesis concurrency must be positive")
        self._capacity = asyncio.Semaphore(concurrency)

    async def run[T](self, operation: Callable[[], T]) -> T:
        await self._capacity.acquire()
        task = asyncio.create_task(asyncio.to_thread(operation))
        task.add_done_callback(self._release)
        return await asyncio.shield(task)

    def _release(self, task: asyncio.Task[object]) -> None:
        self._capacity.release()
        if not task.cancelled():
            task.exception()


class KokoroTTSProvider:
    def __init__(
        self,
        *,
        model_path: Path,
        voices_path: Path,
        voice_map_path: Path,
        tokens_path: Path,
        lexicon_path: Path,
        thread_count: int = 4,
        synthesis_concurrency: int = 1,
        frame_queue_capacity: int = 8,
        default_voice_id: str = "af_heart",
        lazy_initialization: bool = False,
    ) -> None:
        if thread_count <= 0:
            raise ValueError("thread_count must be positive")
        if frame_queue_capacity <= 0:
            raise ValueError("frame_queue_capacity must be positive")
        self._paths = (
            model_path,
            voices_path,
            voice_map_path,
            tokens_path,
            lexicon_path,
        )
        self._thread_count = thread_count
        self._frame_queue_capacity = frame_queue_capacity
        self._default_voice_id = default_voice_id
        self._lazy_initialization = lazy_initialization
        self._synthesis = _BoundedSynthesis(synthesis_concurrency)
        self._model: _OfflineTts | None = None
        self._voice_ids: dict[str, int] = {}
        self._startup_lock = asyncio.Lock()
        self._capabilities: CapabilityMap = {
            "tts.provider": "sherpa-onnx",
            "tts.model": "kokoro-82m-v1.0",
            "tts.languages": ["en"],
            "tts.streaming": "sentence_callback",
            "tts.playback_alignment": "estimated",
            "audio.sample_rates_hz": [SAMPLE_RATE_HZ],
            "audio.channels": 1,
            "audio.sample_format": SampleFormat.PCM_S16LE.value,
        }

    @property
    def capabilities(self) -> CapabilityMap:
        return self._capabilities

    @property
    def ready(self) -> bool:
        return self._model is not None

    async def start(self) -> None:
        if self._model is not None:
            return
        async with self._startup_lock:
            if self._model is None:
                model, voice_ids = await self._synthesis.run(self._load_and_warm)
                if self._default_voice_id not in voice_ids:
                    raise ValueError(f"unknown default Kokoro voice: {self._default_voice_id}")
                self._model = model
                self._voice_ids = voice_ids

    async def aclose(self) -> None:
        async with self._startup_lock:
            self._model = None
            self._voice_ids = {}

    async def open_session(self, context: SessionContext) -> TTSSession:
        if self._model is None and self._lazy_initialization:
            await self.start()
        if self._model is None:
            raise RuntimeError("Kokoro TTS provider must be started before opening sessions")
        return _KokoroTTSSession(
            self._model,
            self._synthesis,
            self._voice_ids,
            self._default_voice_id,
            self._frame_queue_capacity,
        )

    def _load_and_warm(self) -> tuple[_OfflineTts, dict[str, int]]:
        for path in self._paths:
            if not path.is_file():
                raise FileNotFoundError(f"Kokoro artifact does not exist: {path}")
        model_path, voices_path, voice_map_path, tokens_path, lexicon_path = self._paths
        module = cast(_SherpaModule, importlib.import_module("sherpa_onnx"))
        kokoro = module.OfflineTtsKokoroModelConfig(
            model=str(model_path),
            voices=str(voices_path),
            tokens=str(tokens_path),
            lexicon=str(lexicon_path),
        )
        model_config = module.OfflineTtsModelConfig(
            kokoro=kokoro,
            num_threads=self._thread_count,
            debug=False,
            provider="cpu",
        )
        config = module.OfflineTtsConfig(
            model=model_config,
            max_num_sentences=1,
            silence_scale=0.2,
        )
        model = module.OfflineTts(config)
        if model.sample_rate != SAMPLE_RATE_HZ:
            raise ValueError(f"Kokoro model sample rate must be {SAMPLE_RATE_HZ} Hz")
        voice_ids = _load_voice_ids(voice_map_path)
        if len(voice_ids) != model.num_speakers:
            raise ValueError("Kokoro voice map does not match model speaker count")
        if self._default_voice_id not in voice_ids:
            raise ValueError(f"unknown default Kokoro voice: {self._default_voice_id}")
        model.generate("Hello.", sid=voice_ids[self._default_voice_id], speed=1.0)
        return model, voice_ids


class _KokoroTTSSession:
    def __init__(
        self,
        model: _OfflineTts,
        synthesis: _BoundedSynthesis,
        voice_ids: dict[str, int],
        default_voice_id: str,
        frame_queue_capacity: int,
    ) -> None:
        self._model = model
        self._synthesis = synthesis
        self._voice_ids = voice_ids
        self._default_voice_id = default_voice_id
        self._frame_queue_capacity = frame_queue_capacity
        self._generations: set[_KokoroTTSGeneration] = set()
        self._closed = False

    async def start_generation(self, request: TTSRequest) -> TTSGeneration:
        if self._closed:
            raise RuntimeError("Kokoro TTS session is closed")
        _validate_request(request)
        voice_id = request.segment.voice_id or self._default_voice_id
        try:
            speaker_id = self._voice_ids[voice_id]
        except KeyError as error:
            raise ValueError(f"unknown Kokoro voice: {voice_id}") from error
        generation = _KokoroTTSGeneration(
            self._model,
            self._synthesis,
            request.segment.content,
            speaker_id,
            self._frame_queue_capacity,
        )
        self._generations.add(generation)
        generation.add_close_callback(self._generations.discard)
        return generation

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        generations = tuple(self._generations)
        self._generations.clear()
        await asyncio.gather(*(generation.aclose() for generation in generations))


@dataclass(frozen=True, slots=True)
class _GenerationFinished:
    error: BaseException | None = None


class _KokoroTTSGeneration:
    def __init__(
        self,
        model: _OfflineTts,
        synthesis: _BoundedSynthesis,
        text: str,
        speaker_id: int,
        queue_capacity: int,
    ) -> None:
        self._model = model
        self._synthesis = synthesis
        self._text = text
        self._speaker_id = speaker_id
        self._queue: asyncio.Queue[AudioFrame | _GenerationFinished] = asyncio.Queue(
            queue_capacity + 1
        )
        self._audio_slots = asyncio.Semaphore(queue_capacity)
        self._cancelled = Event()
        self._audio_started = False
        self._closed = False
        self._worker: asyncio.Task[None] | None = None
        self._close_callbacks: list[Callable[[_KokoroTTSGeneration], object]] = []
        self._pcm_remainder = bytearray()
        self._sequence = 0
        self._sample_count = 0

    def audio(self) -> AsyncIterator[AudioFrame]:
        if self._audio_started:
            raise RuntimeError("Kokoro TTS audio can only be consumed once")
        self._audio_started = True
        return self._iterate_audio()

    async def cancel(self) -> None:
        if self._closed or self._cancelled.is_set():
            return
        self._cancelled.set()
        self._clear_queue()
        self._queue.put_nowait(_GenerationFinished())

    async def aclose(self) -> None:
        if self._closed:
            return
        await self.cancel()
        self._closed = True
        for callback in self._close_callbacks:
            callback(self)
        self._close_callbacks.clear()

    def add_close_callback(self, callback: Callable[[_KokoroTTSGeneration], object]) -> None:
        self._close_callbacks.append(callback)

    async def _iterate_audio(self) -> AsyncIterator[AudioFrame]:
        if self._cancelled.is_set():
            return
        loop = asyncio.get_running_loop()
        self._worker = asyncio.create_task(self._run(loop))
        while True:
            item = await self._queue.get()
            if isinstance(item, _GenerationFinished):
                if item.error is not None:
                    raise item.error
                return
            self._audio_slots.release()
            if self._cancelled.is_set():
                return
            yield item

    async def _run(self, loop: asyncio.AbstractEventLoop) -> None:
        try:
            await self._synthesis.run(lambda: self._generate(loop))
            if not self._cancelled.is_set():
                await self._flush_remainder()
                await self._queue.put(_GenerationFinished())
        except BaseException as error:
            if not self._cancelled.is_set():
                await self._queue.put(_GenerationFinished(error))

    def _generate(self, loop: asyncio.AbstractEventLoop) -> None:
        self._model.generate(
            self._text,
            sid=self._speaker_id,
            speed=1.0,
            callback=lambda samples, progress: self._on_audio(loop, samples),
        )

    def _on_audio(self, loop: asyncio.AbstractEventLoop, samples: FloatArray) -> int:
        if self._cancelled.is_set():
            return 0
        pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32_767).astype("<i2")
        self._pcm_remainder.extend(pcm.tobytes())
        frame_bytes = FRAME_SAMPLE_COUNT * 2
        while len(self._pcm_remainder) >= frame_bytes:
            data = bytes(self._pcm_remainder[:frame_bytes])
            del self._pcm_remainder[:frame_bytes]
            future = asyncio.run_coroutine_threadsafe(self._enqueue(data), loop)
            if not future.result():
                return 0
        return 1

    async def _enqueue(self, data: bytes) -> bool:
        if self._cancelled.is_set():
            return False
        await self._audio_slots.acquire()
        if self._cancelled.is_set():
            self._audio_slots.release()
            return False
        self._queue.put_nowait(self._frame(data))
        return not self._cancelled.is_set()

    async def _flush_remainder(self) -> None:
        if not self._pcm_remainder or self._cancelled.is_set():
            return
        data = bytes(self._pcm_remainder)
        self._pcm_remainder.clear()
        await self._enqueue(data)

    def _frame(self, data: bytes) -> AudioFrame:
        frame = AudioFrame(
            data=data,
            sample_rate_hz=SAMPLE_RATE_HZ,
            channels=1,
            sample_format=SampleFormat.PCM_S16LE,
            timestamp_ns=self._sample_count * NANOSECONDS_PER_SECOND // SAMPLE_RATE_HZ,
            sequence=self._sequence,
        )
        self._sequence += 1
        self._sample_count += frame.sample_count
        return frame

    def _clear_queue(self) -> None:
        while not self._queue.empty():
            if isinstance(self._queue.get_nowait(), AudioFrame):
                self._audio_slots.release()


def _validate_request(request: TTSRequest) -> None:
    if request.output_format != AudioFormat(sample_rate_hz=SAMPLE_RATE_HZ):
        raise ValueError("Kokoro TTS requires 24000 Hz mono PCM S16LE output")
    if request.segment.format is not ContentFormat.PLAIN_TEXT:
        raise ValueError("Kokoro TTS supports only plain text")
    if request.segment.language not in (None, "en"):
        raise ValueError("the reference Kokoro model supports only English")


def _load_voice_ids(path: Path) -> dict[str, int]:
    voice_ids: dict[str, int] = {}
    speaker_ids: set[int] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        speaker_id_text, separator, voice_id = line.partition("=")
        if not separator or not voice_id or not speaker_id_text.isdecimal():
            raise ValueError("invalid Kokoro voice map")
        speaker_id = int(speaker_id_text)
        if voice_id in voice_ids or speaker_id in speaker_ids:
            raise ValueError("duplicate Kokoro voice map entry")
        voice_ids[voice_id] = speaker_id
        speaker_ids.add(speaker_id)
    if not voice_ids:
        raise ValueError("Kokoro voice map must not be empty")
    return voice_ids


__all__ = ("KOKORO_82M_V1_MANIFEST_PATH", "KokoroTTSProvider")
