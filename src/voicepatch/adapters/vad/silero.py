from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt
import onnxruntime as ort  # type: ignore[import-untyped]

from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    CapabilityMap,
    SampleFormat,
    SessionContext,
    SpeechObservation,
)
from voicepatch.ports import VADSession

NANOSECONDS_PER_SECOND = 1_000_000_000
SUPPORTED_SAMPLE_RATES = frozenset({8_000, 16_000})
SILERO_VAD_V6_3_MANIFEST_PATH = Path(__file__).with_name("silero-vad-v6.3.json")

type FloatArray = npt.NDArray[np.float32]


class _SileroModel(Protocol):
    def infer(
        self, samples: FloatArray, state: FloatArray, sample_rate_hz: int
    ) -> tuple[float, FloatArray]: ...


@dataclass(frozen=True, slots=True)
class _InferenceResult:
    probability: float
    state: FloatArray
    context: FloatArray


class _OnnxSileroModel:
    def __init__(self, path: Path, *, thread_count: int) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"Silero VAD model does not exist: {path}")
        options = ort.SessionOptions()
        options.inter_op_num_threads = thread_count
        options.intra_op_num_threads = thread_count
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._session = ort.InferenceSession(
            path,
            sess_options=options,
            providers=("CPUExecutionProvider",),
        )

    def infer(
        self,
        samples: FloatArray,
        state: FloatArray,
        sample_rate_hz: int,
    ) -> tuple[float, FloatArray]:
        output, next_state = self._session.run(
            ("output", "stateN"),
            {
                "input": samples,
                "state": state,
                "sr": np.asarray(sample_rate_hz, dtype=np.int64),
            },
        )
        return float(output[0, 0]), next_state


class SileroVADProvider:
    def __init__(
        self,
        model_path: Path,
        *,
        thread_count: int = 1,
        lazy_initialization: bool = False,
    ) -> None:
        if thread_count <= 0:
            raise ValueError("thread_count must be positive")
        self._model_path = model_path
        self._thread_count = thread_count
        self._lazy_initialization = lazy_initialization
        self._model: _SileroModel | None = None
        self._startup_lock = asyncio.Lock()
        self._capabilities: CapabilityMap = {
            "vad.provider": "silero",
            "vad.model_version": "6.3",
            "audio.sample_rates_hz": [8_000, 16_000],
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
                self._model = await asyncio.to_thread(
                    _load_and_warm_model,
                    self._model_path,
                    self._thread_count,
                )

    async def aclose(self) -> None:
        async with self._startup_lock:
            self._model = None

    async def open_session(
        self,
        context: SessionContext,
        audio_format: AudioFormat,
    ) -> VADSession:
        if audio_format.sample_rate_hz not in SUPPORTED_SAMPLE_RATES:
            raise ValueError("Silero VAD supports only 8000 Hz and 16000 Hz audio")
        if self._model is None and self._lazy_initialization:
            await self.start()
        if self._model is None:
            raise RuntimeError("Silero VAD provider must be started before opening sessions")
        return _SileroVADSession(self._model, audio_format)


class _SileroVADSession:
    def __init__(self, model: _SileroModel, audio_format: AudioFormat) -> None:
        self._model = model
        self._audio_format = audio_format
        self._chunk_sample_count = 512 if audio_format.sample_rate_hz == 16_000 else 256
        self._context_sample_count = 64 if audio_format.sample_rate_hz == 16_000 else 32
        self._lock = asyncio.Lock()
        self._closed = False
        self._origin_timestamp_ns: int | None = None
        self._received_sample_count = 0
        self._pending_samples = np.empty(0, dtype=np.float32)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_sample_count), dtype=np.float32)
        self._last_probability = 0.0

    async def observe(self, frame: AudioFrame) -> SpeechObservation:
        async with self._lock:
            self._ensure_open()
            self._validate_frame(frame)
            if frame.discontinuity:
                self._reset(frame.timestamp_ns)
            elif self._origin_timestamp_ns is None:
                self._origin_timestamp_ns = frame.timestamp_ns
            else:
                self._validate_timestamp(frame)

            frame_samples = _decode_pcm(frame.data)
            pending_samples = np.concatenate((self._pending_samples, frame_samples))
            complete_sample_count = (
                len(pending_samples) // self._chunk_sample_count
            ) * self._chunk_sample_count
            if complete_sample_count:
                chunks = pending_samples[:complete_sample_count].reshape(
                    -1, self._chunk_sample_count
                )
                result = await asyncio.to_thread(
                    _run_inference,
                    self._model,
                    chunks,
                    self._state.copy(),
                    self._context.copy(),
                    self._audio_format.sample_rate_hz,
                )
                self._ensure_open()
                self._state = result.state
                self._context = result.context
                self._last_probability = result.probability
            self._pending_samples = pending_samples[complete_sample_count:].copy()
            self._received_sample_count += frame.sample_count
            return SpeechObservation(
                timestamp_ns=self._frame_end_timestamp_ns(),
                speech_probability=self._last_probability,
            )

    async def aclose(self) -> None:
        async with self._lock:
            if self._closed:
                return
            self._closed = True
            self._origin_timestamp_ns = None
            self._received_sample_count = 0
            self._pending_samples = np.empty(0, dtype=np.float32)
            self._state = np.empty((0, 0, 0), dtype=np.float32)
            self._context = np.empty((0, 0), dtype=np.float32)
            self._last_probability = 0.0

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Silero VAD session is closed")

    def _validate_frame(self, frame: AudioFrame) -> None:
        if (
            frame.sample_rate_hz != self._audio_format.sample_rate_hz
            or frame.channels != self._audio_format.channels
            or frame.sample_format is not self._audio_format.sample_format
        ):
            raise ValueError("audio frame format does not match Silero VAD session")

    def _validate_timestamp(self, frame: AudioFrame) -> None:
        if self._origin_timestamp_ns is None:
            raise RuntimeError("Silero VAD stream has no timestamp origin")
        expected_timestamp_ns = (
            self._origin_timestamp_ns
            + (self._received_sample_count * NANOSECONDS_PER_SECOND)
            // self._audio_format.sample_rate_hz
        )
        tolerance_ns = math.ceil(NANOSECONDS_PER_SECOND / self._audio_format.sample_rate_hz)
        if abs(frame.timestamp_ns - expected_timestamp_ns) > tolerance_ns:
            raise ValueError("timestamp discontinuity must be marked on the input frame")

    def _reset(self, timestamp_ns: int) -> None:
        self._origin_timestamp_ns = timestamp_ns
        self._received_sample_count = 0
        self._pending_samples = np.empty(0, dtype=np.float32)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_sample_count), dtype=np.float32)
        self._last_probability = 0.0

    def _frame_end_timestamp_ns(self) -> int:
        if self._origin_timestamp_ns is None:
            raise RuntimeError("Silero VAD stream has no timestamp origin")
        return (
            self._origin_timestamp_ns
            + (self._received_sample_count * NANOSECONDS_PER_SECOND)
            // self._audio_format.sample_rate_hz
        )


def _run_inference(
    model: _SileroModel,
    chunks: FloatArray,
    state: FloatArray,
    context: FloatArray,
    sample_rate_hz: int,
) -> _InferenceResult:
    probability = 0.0
    for chunk in chunks:
        model_input = np.concatenate((context, chunk.reshape(1, -1)), axis=1)
        probability, state = model.infer(model_input, state, sample_rate_hz)
        context = model_input[:, -context.shape[1] :].copy()
    return _InferenceResult(probability=probability, state=state, context=context)


def _load_and_warm_model(path: Path, thread_count: int) -> _SileroModel:
    model = _OnnxSileroModel(path, thread_count=thread_count)
    for sample_rate_hz, chunk_sample_count, context_sample_count in (
        (8_000, 256, 32),
        (16_000, 512, 64),
    ):
        model.infer(
            np.zeros((1, chunk_sample_count + context_sample_count), dtype=np.float32),
            np.zeros((2, 1, 128), dtype=np.float32),
            sample_rate_hz,
        )
    return model


def _decode_pcm(data: bytes) -> FloatArray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32_768.0


__all__ = (
    "SILERO_VAD_V6_3_MANIFEST_PATH",
    "SileroVADProvider",
)
