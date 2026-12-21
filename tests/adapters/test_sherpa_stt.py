import asyncio
from collections import deque
from pathlib import Path
from threading import Event
from uuid import UUID

import numpy as np
import pytest

from voicepatch.adapters.stt import SherpaSTTProvider
from voicepatch.adapters.stt.sherpa import (
    SHERPA_STREAMING_ZIPFORMER_EN_MANIFEST_PATH,
    _BoundedInference,
)
from voicepatch.artifacts import load_artifact_manifest
from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    ConnectionId,
    ConversationId,
    SampleFormat,
    SessionContext,
    SessionId,
    TranscriptKind,
)


class _FakeStream:
    def __init__(self) -> None:
        self.result = ""
        self.finished = False
        self.ready = False

    def accept_waveform(
        self, sample_rate: int, samples: np.ndarray[tuple[int], np.dtype[np.float32]]
    ) -> None:
        self.ready = True

    def input_finished(self) -> None:
        self.finished = True
        self.ready = True


class _FakeRecognizer:
    def __init__(self, results: tuple[str, ...]) -> None:
        self._results = deque(results)
        self.streams: list[_FakeStream] = []

    def create_stream(self) -> _FakeStream:
        stream = _FakeStream()
        self.streams.append(stream)
        return stream

    def is_ready(self, stream: _FakeStream) -> bool:
        return stream.ready and bool(self._results)

    def decode_stream(self, stream: _FakeStream) -> None:
        stream.result = self._results.popleft()
        stream.ready = False

    def get_result(self, stream: _FakeStream) -> str:
        return stream.result


class _BlockingRecognizer(_FakeRecognizer):
    def __init__(self) -> None:
        super().__init__(("late", "fresh", "fresh final"))
        self.started = Event()
        self.release = Event()
        self._blocked = False

    def decode_stream(self, stream: _FakeStream) -> None:
        if not self._blocked:
            self._blocked = True
            self.started.set()
            if not self.release.wait(timeout=1):
                raise TimeoutError("test recognition was not released")
        super().decode_stream(stream)


def _context() -> SessionContext:
    identifier = UUID(int=1)
    return SessionContext(
        session_id=SessionId(identifier),
        conversation_id=ConversationId(identifier),
        connection_id=ConnectionId(identifier),
    )


def _frame(sequence: int, *, discontinuity: bool = False) -> AudioFrame:
    return AudioFrame(
        data=np.zeros(320, dtype="<i2").tobytes(),
        sample_rate_hz=16_000,
        channels=1,
        sample_format=SampleFormat.PCM_S16LE,
        timestamp_ns=sequence * 20_000_000,
        sequence=sequence,
        discontinuity=discontinuity,
    )


@pytest.mark.asyncio
async def test_sherpa_session_emits_monotonic_partials_and_final_across_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recognizer = _FakeRecognizer(("hello", "hello", "new epoch", "new epoch final"))
    provider = SherpaSTTProvider(
        encoder_path=Path("encoder.onnx"),
        decoder_path=Path("decoder.onnx"),
        joiner_path=Path("joiner.onnx"),
        tokens_path=Path("tokens.txt"),
    )
    monkeypatch.setattr(provider, "_load_recognizer", lambda: recognizer)
    await provider.start()
    session = await provider.open_session(
        _context(), AudioFormat(sample_rate_hz=16_000), language="en"
    )

    await session.write(_frame(0))
    await session.write(_frame(1))
    await session.write(_frame(2, discontinuity=True))
    await session.finish_input()
    events = [event async for event in session.events()]

    assert [event.text for event in events] == ["hello", "new epoch", "new epoch final"]
    assert [event.kind for event in events] == [
        TranscriptKind.PARTIAL,
        TranscriptKind.PARTIAL,
        TranscriptKind.FINAL,
    ]
    assert [event.revision for event in events] == [0, 1, 2]
    assert [event.timestamp_ns for event in events] == [20_000_000, 60_000_000, 60_000_000]
    assert len(recognizer.streams) == 2
    assert recognizer.streams[-1].finished
    assert provider.ready
    assert provider.capabilities["stt.streaming"] is True


@pytest.mark.asyncio
async def test_sherpa_session_starts_fresh_decoder_for_new_recognition_epoch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recognizer = _FakeRecognizer(("three plus four", "seven minus three", "seven minus three"))
    provider = SherpaSTTProvider(
        encoder_path=Path("encoder.onnx"),
        decoder_path=Path("decoder.onnx"),
        joiner_path=Path("joiner.onnx"),
        tokens_path=Path("tokens.txt"),
    )
    monkeypatch.setattr(provider, "_load_recognizer", lambda: recognizer)
    await provider.start()
    session = await provider.open_session(
        _context(), AudioFormat(sample_rate_hz=16_000), language="en"
    )

    await session.write(_frame(0))
    await session.start_recognition_epoch()
    await session.write(_frame(1))
    await session.finish_input()
    events = [event async for event in session.events()]

    assert [event.text for event in events] == [
        "three plus four",
        "seven minus three",
        "seven minus three",
    ]
    assert [event.kind for event in events] == [
        TranscriptKind.PARTIAL,
        TranscriptKind.PARTIAL,
        TranscriptKind.FINAL,
    ]
    assert len(recognizer.streams) == 2


@pytest.mark.asyncio
async def test_sherpa_provider_requires_start_and_supported_language() -> None:
    provider = SherpaSTTProvider(
        encoder_path=Path("encoder.onnx"),
        decoder_path=Path("decoder.onnx"),
        joiner_path=Path("joiner.onnx"),
        tokens_path=Path("tokens.txt"),
    )

    with pytest.raises(RuntimeError, match="must be started"):
        await provider.open_session(_context(), AudioFormat(sample_rate_hz=16_000))
    with pytest.raises(ValueError, match="only 16000 Hz"):
        await provider.open_session(_context(), AudioFormat(sample_rate_hz=8_000))
    with pytest.raises(ValueError, match="only English"):
        await provider.open_session(_context(), AudioFormat(sample_rate_hz=16_000), language="fr")


@pytest.mark.asyncio
async def test_sherpa_session_close_terminates_event_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recognizer = _FakeRecognizer(())
    provider = SherpaSTTProvider(
        encoder_path=Path("encoder.onnx"),
        decoder_path=Path("decoder.onnx"),
        joiner_path=Path("joiner.onnx"),
        tokens_path=Path("tokens.txt"),
        event_queue_capacity=1,
    )
    monkeypatch.setattr(provider, "_load_recognizer", lambda: recognizer)
    await provider.start()
    session = await provider.open_session(_context(), AudioFormat(sample_rate_hz=16_000))

    await session.aclose()
    await session.aclose()
    events = [event async for event in session.events()]

    assert events == []
    with pytest.raises(RuntimeError, match="closed"):
        await session.write(_frame(0))
    with pytest.raises(RuntimeError, match="only be consumed once"):
        session.events()


@pytest.mark.asyncio
async def test_bounded_inference_finishes_cancelled_work_before_reusing_capacity() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    inference = _BoundedInference(1)

    def blocking() -> None:
        started_loop.call_soon_threadsafe(started.set)
        asyncio.run_coroutine_threadsafe(release.wait(), started_loop).result(timeout=1)

    started_loop = asyncio.get_running_loop()
    first = asyncio.create_task(inference.run(blocking))
    await started.wait()
    first.cancel()
    second_started = False

    async def second() -> None:
        nonlocal second_started
        await inference.run(lambda: None)
        second_started = True

    second_task = asyncio.create_task(second())
    await asyncio.sleep(0)
    assert not second_started
    with pytest.raises(asyncio.CancelledError):
        await first

    release.set()
    await second_task

    assert second_started


@pytest.mark.asyncio
async def test_cancelled_recognition_restarts_stream_without_emitting_late_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recognizer = _BlockingRecognizer()
    provider = SherpaSTTProvider(
        encoder_path=Path("encoder.onnx"),
        decoder_path=Path("decoder.onnx"),
        joiner_path=Path("joiner.onnx"),
        tokens_path=Path("tokens.txt"),
    )
    monkeypatch.setattr(provider, "_load_recognizer", lambda: recognizer)
    await provider.start()
    session = await provider.open_session(_context(), AudioFormat(sample_rate_hz=16_000))
    first = asyncio.create_task(session.write(_frame(0)))
    assert await asyncio.to_thread(recognizer.started.wait, 1)

    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    recognizer.release.set()
    await session.write(_frame(1))
    await session.finish_input()
    events = [event async for event in session.events()]

    assert [event.text for event in events] == ["fresh", "fresh final"]
    assert len(recognizer.streams) == 2


def test_sherpa_manifest_pins_the_reviewed_streaming_model() -> None:
    manifest = load_artifact_manifest(SHERPA_STREAMING_ZIPFORMER_EN_MANIFEST_PATH)

    assert manifest.provider == "sherpa-onnx-streaming-zipformer-en"
    assert {artifact.revision for artifact in manifest.artifacts} == {
        "672fbf1b30579d6585301139bb363f42a0ad4a24"
    }
    assert {artifact.artifact_id for artifact in manifest.artifacts} == {
        "encoder",
        "decoder",
        "joiner",
        "tokens",
    }
