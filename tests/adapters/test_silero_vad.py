import asyncio
from collections import deque
from pathlib import Path
from threading import Event
from uuid import UUID

import numpy as np
import numpy.typing as npt
import pytest

from voicepatch.adapters.vad import SILERO_VAD_V6_3_MANIFEST_PATH, SileroVADProvider
from voicepatch.artifacts import load_artifact_manifest
from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    ConnectionId,
    ConversationId,
    SampleFormat,
    SessionContext,
    SessionId,
)

type FloatArray = npt.NDArray[np.float32]


class _FakeModel:
    def __init__(self, probabilities: tuple[float, ...]) -> None:
        self._probabilities = deque(probabilities)
        self.inputs: list[FloatArray] = []
        self.states: list[FloatArray] = []

    def infer(
        self,
        samples: FloatArray,
        state: FloatArray,
        sample_rate_hz: int,
    ) -> tuple[float, FloatArray]:
        self.inputs.append(samples.copy())
        self.states.append(state.copy())
        return self._probabilities.popleft(), state + 1


class _BlockingModel:
    def __init__(self) -> None:
        self.started = Event()
        self.release = Event()
        self.call_count = 0

    def infer(
        self,
        samples: FloatArray,
        state: FloatArray,
        sample_rate_hz: int,
    ) -> tuple[float, FloatArray]:
        self.call_count += 1
        if self.call_count <= 2:
            return 0.0, state
        self.started.set()
        if not self.release.wait(timeout=2):
            raise TimeoutError("test inference was not released")
        return 0.1, state


def _context() -> SessionContext:
    identifier = UUID(int=1)
    return SessionContext(
        session_id=SessionId(identifier),
        conversation_id=ConversationId(identifier),
        connection_id=ConnectionId(identifier),
    )


def _frame(
    sample_count: int,
    *,
    timestamp_ns: int,
    sequence: int,
    discontinuity: bool = False,
) -> AudioFrame:
    return AudioFrame(
        data=np.zeros(sample_count, dtype="<i2").tobytes(),
        sample_rate_hz=16_000,
        channels=1,
        sample_format=SampleFormat.PCM_S16LE,
        timestamp_ns=timestamp_ns,
        sequence=sequence,
        discontinuity=discontinuity,
    )


@pytest.mark.asyncio
async def test_silero_session_buffers_frames_and_resets_on_discontinuity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _FakeModel((0.0, 0.0, 0.8, 0.1))
    monkeypatch.setattr(
        "voicepatch.adapters.vad.silero._OnnxSileroModel",
        lambda path, thread_count: model,
    )
    provider = SileroVADProvider(Path("model.onnx"))
    initially_ready = provider.ready
    await provider.start()
    await provider.start()
    session = await provider.open_session(_context(), AudioFormat(sample_rate_hz=16_000))

    initial = await session.observe(_frame(320, timestamp_ns=0, sequence=0))
    detected = await session.observe(_frame(320, timestamp_ns=20_000_000, sequence=1))
    reset = await session.observe(
        _frame(
            512,
            timestamp_ns=1_000_000_000,
            sequence=2,
            discontinuity=True,
        )
    )

    assert not initially_ready
    assert initial.speech_probability == 0.0
    assert initial.timestamp_ns == 20_000_000
    assert detected.speech_probability == 0.8
    assert detected.timestamp_ns == 40_000_000
    assert reset.speech_probability == 0.1
    assert reset.timestamp_ns == 1_032_000_000
    assert provider.ready
    assert [samples.shape for samples in model.inputs[2:]] == [(1, 576), (1, 576)]
    assert np.count_nonzero(model.states[2]) == 0
    assert np.count_nonzero(model.states[3]) == 0
    assert provider.capabilities["audio.sample_rates_hz"] == [8_000, 16_000]
    assert provider.capabilities["audio.sample_format"] == "pcm_s16le"


@pytest.mark.asyncio
async def test_silero_session_rejects_unmarked_gap_and_use_after_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _FakeModel((0.0, 0.0, 0.1))
    monkeypatch.setattr(
        "voicepatch.adapters.vad.silero._OnnxSileroModel",
        lambda path, thread_count: model,
    )
    provider = SileroVADProvider(Path("model.onnx"))
    await provider.start()
    session = await provider.open_session(_context(), AudioFormat(sample_rate_hz=16_000))
    frame = _frame(320, timestamp_ns=0, sequence=0)

    await session.observe(frame)
    with pytest.raises(ValueError, match="timestamp discontinuity"):
        await session.observe(_frame(320, timestamp_ns=1_000_000_000, sequence=1))
    await session.aclose()
    await session.aclose()

    with pytest.raises(RuntimeError, match="closed"):
        await session.observe(frame)


@pytest.mark.asyncio
async def test_silero_provider_rejects_unsupported_sample_rate() -> None:
    provider = SileroVADProvider(Path("model.onnx"))

    with pytest.raises(ValueError, match="only 8000 Hz and 16000 Hz"):
        await provider.open_session(_context(), AudioFormat(sample_rate_hz=24_000))


@pytest.mark.asyncio
async def test_silero_provider_requires_start_unless_lazy_initialization_is_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _FakeModel((0.0, 0.0))
    monkeypatch.setattr(
        "voicepatch.adapters.vad.silero._OnnxSileroModel",
        lambda path, thread_count: model,
    )
    provider = SileroVADProvider(Path("model.onnx"))

    with pytest.raises(RuntimeError, match="must be started"):
        await provider.open_session(_context(), AudioFormat(sample_rate_hz=16_000))

    lazy_provider = SileroVADProvider(Path("model.onnx"), lazy_initialization=True)
    session = await lazy_provider.open_session(_context(), AudioFormat(sample_rate_hz=16_000))

    assert lazy_provider.ready
    await session.aclose()


@pytest.mark.asyncio
async def test_cancelled_inference_does_not_delay_session_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _BlockingModel()
    monkeypatch.setattr(
        "voicepatch.adapters.vad.silero._OnnxSileroModel",
        lambda path, thread_count: model,
    )
    provider = SileroVADProvider(Path("model.onnx"))
    await provider.start()
    session = await provider.open_session(_context(), AudioFormat(sample_rate_hz=16_000))
    observation = asyncio.create_task(session.observe(_frame(512, timestamp_ns=0, sequence=0)))
    assert await asyncio.to_thread(model.started.wait, 1)

    observation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await observation
    await asyncio.wait_for(session.aclose(), timeout=0.1)
    model.release.set()


def test_silero_manifest_pins_the_reviewed_model() -> None:
    manifest = load_artifact_manifest(SILERO_VAD_V6_3_MANIFEST_PATH)

    assert manifest.provider == "silero-vad"
    assert manifest.artifacts[0].revision == "63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01"
    assert manifest.artifacts[0].sha256 == (
        "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
    )
