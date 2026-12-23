from __future__ import annotations

import asyncio
import importlib
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt

from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    CapabilityMap,
    SampleFormat,
    SessionContext,
    TranscriptEvent,
    TranscriptKind,
)
from voicepatch.ports import STTSession

NANOSECONDS_PER_SECOND = 1_000_000_000
SUPPORTED_SAMPLE_RATE_HZ = 16_000
SHERPA_STREAMING_ZIPFORMER_EN_MANIFEST_PATH = Path(__file__).with_name(
    "sherpa-streaming-zipformer-en-2023-06-26-int8.json"
)
type FloatArray = npt.NDArray[np.float32]


class _RecognizerStream(Protocol):
    def accept_waveform(self, sample_rate: int, samples: FloatArray) -> None: ...

    def input_finished(self) -> None: ...


class _OnlineRecognizer(Protocol):
    def create_stream(self) -> _RecognizerStream: ...

    def is_ready(self, stream: _RecognizerStream) -> bool: ...

    def decode_stream(self, stream: _RecognizerStream) -> None: ...

    def get_result(self, stream: _RecognizerStream) -> str: ...


class _OnlineRecognizerFactory(Protocol):
    def from_transducer(
        self,
        *,
        tokens: str,
        encoder: str,
        decoder: str,
        joiner: str,
        num_threads: int,
        sample_rate: int,
        feature_dim: int,
        decoding_method: str,
        provider: str,
    ) -> _OnlineRecognizer: ...


class _BoundedInference:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("inference capacity must be positive")
        self._capacity = asyncio.Semaphore(capacity)

    async def run[T](self, operation: Callable[[], T]) -> T:
        await self._capacity.acquire()
        task = asyncio.create_task(asyncio.to_thread(operation))
        task.add_done_callback(self._release)
        return await asyncio.shield(task)

    def _release(self, task: asyncio.Task[object]) -> None:
        self._capacity.release()
        if not task.cancelled():
            task.exception()


class SherpaSTTProvider:
    def __init__(
        self,
        *,
        encoder_path: Path,
        decoder_path: Path,
        joiner_path: Path,
        tokens_path: Path,
        thread_count: int = 1,
        inference_concurrency: int = 1,
        event_queue_capacity: int = 32,
        lazy_initialization: bool = False,
    ) -> None:
        if thread_count <= 0:
            raise ValueError("thread_count must be positive")
        if event_queue_capacity <= 0:
            raise ValueError("event_queue_capacity must be positive")
        self._paths = (encoder_path, decoder_path, joiner_path, tokens_path)
        self._thread_count = thread_count
        self._event_queue_capacity = event_queue_capacity
        self._lazy_initialization = lazy_initialization
        self._inference = _BoundedInference(inference_concurrency)
        self._recognizer: _OnlineRecognizer | None = None
        self._startup_lock = asyncio.Lock()
        self._capabilities: CapabilityMap = {
            "stt.provider": "sherpa-onnx",
            "stt.streaming": True,
            "stt.languages": ["en"],
            "stt.partial_results": True,
            "audio.sample_rates_hz": [SUPPORTED_SAMPLE_RATE_HZ],
            "audio.channels": 1,
            "audio.sample_format": SampleFormat.PCM_S16LE.value,
        }

    @property
    def capabilities(self) -> CapabilityMap:
        return self._capabilities

    @property
    def ready(self) -> bool:
        return self._recognizer is not None

    async def start(self) -> None:
        if self._recognizer is not None:
            return
        async with self._startup_lock:
            if self._recognizer is None:
                self._recognizer = await self._inference.run(self._load_recognizer)

    async def aclose(self) -> None:
        async with self._startup_lock:
            self._recognizer = None

    async def open_session(
        self,
        context: SessionContext,
        audio_format: AudioFormat,
        language: str | None = None,
    ) -> STTSession:
        if audio_format.sample_rate_hz != SUPPORTED_SAMPLE_RATE_HZ:
            raise ValueError("Sherpa STT supports only 16000 Hz audio")
        if language not in (None, "en"):
            raise ValueError("the reference Sherpa STT model supports only English")
        if self._recognizer is None and self._lazy_initialization:
            await self.start()
        if self._recognizer is None:
            raise RuntimeError("Sherpa STT provider must be started before opening sessions")
        return _SherpaSTTSession(
            self._recognizer,
            self._inference,
            audio_format,
            language or "en",
            self._event_queue_capacity,
        )

    def _load_recognizer(self) -> _OnlineRecognizer:
        for path in self._paths:
            if not path.is_file():
                raise FileNotFoundError(f"Sherpa STT artifact does not exist: {path}")
        encoder, decoder, joiner, tokens = self._paths
        factory = cast(
            _OnlineRecognizerFactory,
            importlib.import_module("sherpa_onnx").OnlineRecognizer,
        )
        recognizer = factory.from_transducer(
            tokens=str(tokens),
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            num_threads=self._thread_count,
            sample_rate=SUPPORTED_SAMPLE_RATE_HZ,
            feature_dim=80,
            decoding_method="greedy_search",
            provider="cpu",
        )
        stream = recognizer.create_stream()
        stream.accept_waveform(
            SUPPORTED_SAMPLE_RATE_HZ,
            np.zeros(SUPPORTED_SAMPLE_RATE_HZ, dtype=np.float32),
        )
        stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        return recognizer


class _SherpaSTTSession:
    def __init__(
        self,
        recognizer: _OnlineRecognizer,
        inference: _BoundedInference,
        audio_format: AudioFormat,
        language: str,
        event_queue_capacity: int,
    ) -> None:
        self._recognizer = recognizer
        self._inference = inference
        self._audio_format = audio_format
        self._language = language
        self._events: asyncio.Queue[TranscriptEvent | None] = asyncio.Queue(event_queue_capacity)
        self._stream = recognizer.create_stream()
        self._lock = asyncio.Lock()
        self._closed = False
        self._input_finished = False
        self._events_started = False
        self._revision = 0
        self._last_partial = ""
        self._last_timestamp_ns = 0

    async def write(self, frame: AudioFrame) -> None:
        async with self._lock:
            self._ensure_writable()
            self._validate_frame(frame)
            if frame.discontinuity:
                self._stream = self._recognizer.create_stream()
                self._last_partial = ""
            self._last_timestamp_ns = (
                frame.timestamp_ns
                + (frame.sample_count * NANOSECONDS_PER_SECOND) // frame.sample_rate_hz
            )
            samples = np.frombuffer(frame.data, dtype="<i2").astype(np.float32) / 32_768.0
            stream = self._stream
            try:
                transcript = await self._inference.run(
                    lambda: self._accept_and_decode(stream, samples)
                )
            except asyncio.CancelledError:
                if self._stream is stream:
                    self._stream = self._recognizer.create_stream()
                    self._last_partial = ""
                raise
            if transcript and transcript != self._last_partial:
                self._last_partial = transcript
                await self._emit(transcript, TranscriptKind.PARTIAL)

    def events(self) -> AsyncIterator[TranscriptEvent]:
        if self._events_started:
            raise RuntimeError("Sherpa STT events can only be consumed once")
        self._events_started = True
        return self._iterate_events()

    async def start_recognition_epoch(self) -> None:
        async with self._lock:
            self._ensure_open()
            if self._input_finished:
                return
            self._stream = self._recognizer.create_stream()
            self._last_partial = ""

    async def finish_input(self) -> None:
        async with self._lock:
            self._ensure_open()
            if self._input_finished:
                return
            self._input_finished = True
            transcript = await self._inference.run(self._finish_and_decode)
            if transcript:
                await self._emit(transcript, TranscriptKind.FINAL)
            await self._events.put(None)

    async def aclose(self) -> None:
        async with self._lock:
            if self._closed:
                return
            self._closed = True
            self._input_finished = True
            self._last_partial = ""
            while not self._events.empty():
                self._events.get_nowait()
            self._events.put_nowait(None)

    def _accept_and_decode(self, stream: _RecognizerStream, samples: FloatArray) -> str:
        stream.accept_waveform(SUPPORTED_SAMPLE_RATE_HZ, samples)
        self._decode_ready(stream)
        return self._recognizer.get_result(stream).strip()

    def _finish_and_decode(self) -> str:
        self._stream.input_finished()
        self._decode_ready(self._stream)
        return self._recognizer.get_result(self._stream).strip()

    def _decode_ready(self, stream: _RecognizerStream) -> None:
        while self._recognizer.is_ready(stream):
            self._recognizer.decode_stream(stream)

    async def _emit(self, text: str, kind: TranscriptKind) -> None:
        await self._events.put(
            TranscriptEvent(
                text=text,
                kind=kind,
                revision=self._revision,
                timestamp_ns=self._last_timestamp_ns,
                language=self._language,
            )
        )
        self._revision += 1

    async def _iterate_events(self) -> AsyncIterator[TranscriptEvent]:
        while (event := await self._events.get()) is not None:
            yield event

    def _validate_frame(self, frame: AudioFrame) -> None:
        if (
            frame.sample_rate_hz != self._audio_format.sample_rate_hz
            or frame.channels != self._audio_format.channels
            or frame.sample_format is not self._audio_format.sample_format
        ):
            raise ValueError("audio frame format does not match Sherpa STT session")

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Sherpa STT session is closed")

    def _ensure_writable(self) -> None:
        self._ensure_open()
        if self._input_finished:
            raise RuntimeError("Sherpa STT input is already finished")


__all__ = ("SHERPA_STREAMING_ZIPFORMER_EN_MANIFEST_PATH", "SherpaSTTProvider")
