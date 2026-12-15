import asyncio
import time
from collections.abc import AsyncIterator
from pathlib import Path
from threading import Event
from uuid import UUID

import numpy as np
import numpy.typing as npt
import pytest

from voicepatch.adapters.tts import KOKORO_82M_V1_MANIFEST_PATH, KokoroTTSProvider
from voicepatch.artifacts import load_artifact_manifest
from voicepatch.contracts import (
    AudioFormat,
    ConnectionId,
    ContentFormat,
    ConversationId,
    GenerationId,
    SegmentId,
    SessionContext,
    SessionId,
    SpeechSegment,
    TTSRequest,
    TurnId,
)

type FloatArray = npt.NDArray[np.float32]


class _GeneratedAudio:
    def __init__(self, samples: FloatArray) -> None:
        self.samples = samples
        self.sample_rate = 24_000


class _FakeModel:
    sample_rate = 24_000
    num_speakers = 2

    def __init__(
        self,
        samples: FloatArray,
        *,
        failure: BaseException | None = None,
    ) -> None:
        self._samples = samples
        self._failure = failure
        self.requests: list[tuple[str, int, float]] = []

    def generate(
        self,
        text: str,
        sid: int = 0,
        speed: float = 1.0,
        callback: object = None,
    ) -> _GeneratedAudio:
        self.requests.append((text, sid, speed))
        if callable(callback):
            callback(self._samples, 1.0)
        if self._failure is not None:
            raise self._failure
        return _GeneratedAudio(self._samples)


class _BlockingModel(_FakeModel):
    def __init__(self) -> None:
        super().__init__(np.ones(960, dtype=np.float32))
        self.started = Event()
        self.release = Event()
        self.done = Event()

    def generate(
        self,
        text: str,
        sid: int = 0,
        speed: float = 1.0,
        callback: object = None,
    ) -> _GeneratedAudio:
        self.requests.append((text, sid, speed))
        self.started.set()
        if not self.release.wait(timeout=1):
            raise TimeoutError("test synthesis was not released")
        if callable(callback):
            callback(self._samples, 1.0)
        self.done.set()
        return _GeneratedAudio(self._samples)


def _context() -> SessionContext:
    identifier = UUID(int=1)
    return SessionContext(
        session_id=SessionId(identifier),
        conversation_id=ConversationId(identifier),
        connection_id=ConnectionId(identifier),
    )


def _request(*, voice_id: str | None = "voice-b") -> TTSRequest:
    return TTSRequest(
        generation_id=GenerationId(UUID(int=2)),
        turn_id=TurnId(UUID(int=3)),
        segment=SpeechSegment(
            segment_id=SegmentId(UUID(int=4)),
            index=0,
            content="Hello from the speech gateway.",
            format=ContentFormat.PLAIN_TEXT,
            language="en",
            voice_id=voice_id,
        ),
        output_format=AudioFormat(sample_rate_hz=24_000),
    )


def _provider(model: _FakeModel) -> KokoroTTSProvider:
    provider = KokoroTTSProvider(
        model_path=Path("model.onnx"),
        voices_path=Path("voices.bin"),
        voice_map_path=Path("voices.txt"),
        tokens_path=Path("tokens.txt"),
        lexicon_path=Path("lexicon.txt"),
        default_voice_id="voice-a",
    )
    provider._load_and_warm = lambda: (model, {"voice-a": 0, "voice-b": 1})  # type: ignore[method-assign]
    return provider


@pytest.mark.asyncio
async def test_kokoro_generation_emits_bounded_pcm_frames_with_selected_voice() -> None:
    model = _FakeModel(np.linspace(-1.0, 1.0, 1_000, dtype=np.float32))
    provider = _provider(model)
    await provider.start()
    session = await provider.open_session(_context())
    generation = await session.start_generation(_request())

    frames = [frame async for frame in generation.audio()]

    assert [frame.sample_count for frame in frames] == [480, 480, 40]
    assert [frame.sequence for frame in frames] == [0, 1, 2]
    assert [frame.timestamp_ns for frame in frames] == [0, 20_000_000, 40_000_000]
    assert all(frame.sample_rate_hz == 24_000 for frame in frames)
    assert model.requests == [("Hello from the speech gateway.", 1, 1.0)]
    assert provider.ready
    assert provider.capabilities["tts.streaming"] == "sentence_callback"
    await generation.aclose()
    await session.aclose()


@pytest.mark.asyncio
async def test_kokoro_cancellation_returns_immediately_and_drops_late_audio() -> None:
    model = _BlockingModel()
    provider = _provider(model)
    await provider.start()
    session = await provider.open_session(_context())
    generation = await session.start_generation(_request())

    audio = asyncio.create_task(_collect(generation.audio()))
    assert await asyncio.to_thread(model.started.wait, 1)
    started_ns = time.perf_counter_ns()
    await generation.cancel()
    cancellation_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
    frames = await audio
    model.release.set()
    assert await asyncio.to_thread(model.done.wait, 1)

    assert cancellation_ms < 150
    assert frames == []
    await generation.aclose()
    await session.aclose()


@pytest.mark.asyncio
async def test_kokoro_does_not_retry_after_emitting_audio() -> None:
    model = _FakeModel(
        np.ones(480, dtype=np.float32),
        failure=RuntimeError("synthesis failed"),
    )
    provider = _provider(model)
    await provider.start()
    session = await provider.open_session(_context())
    generation = await session.start_generation(_request())
    iterator = generation.audio()

    frame = await anext(iterator)
    with pytest.raises(RuntimeError, match="synthesis failed"):
        await anext(iterator)

    assert frame.sample_count == 480
    assert len(model.requests) == 1
    await generation.aclose()
    await session.aclose()


@pytest.mark.asyncio
async def test_kokoro_rejects_unsupported_request_and_unknown_voice() -> None:
    provider = _provider(_FakeModel(np.ones(480, dtype=np.float32)))
    await provider.start()
    session = await provider.open_session(_context())
    unsupported = _request()
    unsupported = TTSRequest(
        unsupported.generation_id,
        unsupported.turn_id,
        unsupported.segment,
        AudioFormat(sample_rate_hz=16_000),
    )

    with pytest.raises(ValueError, match="requires 24000 Hz"):
        await session.start_generation(unsupported)
    with pytest.raises(ValueError, match="unknown Kokoro voice"):
        await session.start_generation(_request(voice_id="missing"))


def test_kokoro_manifest_pins_gpl_free_artifacts() -> None:
    manifest = load_artifact_manifest(KOKORO_82M_V1_MANIFEST_PATH)

    assert manifest.provider == "sherpa-kokoro-82m-v1.0"
    assert {artifact.revision for artifact in manifest.artifacts} == {
        "4715915bc1a4af683ceb826a2d365d59ec666d13"
    }
    assert {
        license.spdx_expression for artifact in manifest.artifacts for license in artifact.licenses
    } == {"Apache-2.0"}


async def _collect(audio: AsyncIterator[object]) -> list[object]:
    return [frame async for frame in audio]
