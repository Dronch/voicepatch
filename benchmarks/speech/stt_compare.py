from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib
import json
import os
import re
import tempfile
import time
import wave
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt

from benchmarks.speech import BenchmarkMode, run_benchmark
from voicepatch.adapters.stt import SHERPA_STREAMING_ZIPFORMER_EN_MANIFEST_PATH
from voicepatch.artifacts import ArtifactStore, ResolvedArtifact, load_artifact_manifest

SAMPLE_RATE_HZ = 16_000
MANIFEST_DIRECTORY = Path(__file__).with_name("manifests")
MANIFESTS = {
    "sherpa": SHERPA_STREAMING_ZIPFORMER_EN_MANIFEST_PATH,
    "whisper-tiny": MANIFEST_DIRECTORY / "faster-whisper-tiny.en.json",
    "whisper-small": MANIFEST_DIRECTORY / "faster-whisper-small.en.json",
}
type FloatArray = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class RecognitionSample:
    transcript: str
    first_partial_media_ms: float | None
    first_partial_compute_ms: float | None
    endpoint_finalization_ms: float
    word_error_rate: float | None


class RecognitionEngine(Protocol):
    package_names: tuple[str, ...]

    def recognize(self, samples: FloatArray, reference: str | None) -> RecognitionSample: ...


class _SherpaStream(Protocol):
    def accept_waveform(self, sample_rate: int, samples: FloatArray) -> None: ...

    def input_finished(self) -> None: ...


class _SherpaRecognizer(Protocol):
    def create_stream(self) -> _SherpaStream: ...

    def is_ready(self, stream: _SherpaStream) -> bool: ...

    def decode_stream(self, stream: _SherpaStream) -> None: ...

    def get_result(self, stream: _SherpaStream) -> str: ...


class _SherpaRecognizerFactory(Protocol):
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
    ) -> _SherpaRecognizer: ...


class _WhisperSegment(Protocol):
    text: str


class _WhisperModel(Protocol):
    def transcribe(
        self,
        audio: FloatArray,
        *,
        language: str,
        beam_size: int,
        best_of: int,
        vad_filter: bool,
        condition_on_previous_text: bool,
    ) -> tuple[Iterable[_WhisperSegment], object]: ...


class _WhisperModelFactory(Protocol):
    def __call__(
        self,
        model_size_or_path: str,
        *,
        device: str,
        compute_type: str,
        cpu_threads: int,
        num_workers: int,
    ) -> _WhisperModel: ...


class SherpaEngine:
    package_names: tuple[str, ...] = ("numpy", "sherpa-onnx", "voicepatch")

    def __init__(self, artifacts: tuple[ResolvedArtifact, ...], thread_count: int) -> None:
        paths = {artifact.descriptor.artifact_id: artifact.path for artifact in artifacts}
        recognizer_factory = cast(
            _SherpaRecognizerFactory,
            importlib.import_module("sherpa_onnx").OnlineRecognizer,
        )
        self._recognizer = recognizer_factory.from_transducer(
            tokens=str(paths["tokens"]),
            encoder=str(paths["encoder"]),
            decoder=str(paths["decoder"]),
            joiner=str(paths["joiner"]),
            num_threads=thread_count,
            sample_rate=SAMPLE_RATE_HZ,
            feature_dim=80,
            decoding_method="greedy_search",
            provider="cpu",
        )

    def recognize(self, samples: FloatArray, reference: str | None) -> RecognitionSample:
        stream = self._recognizer.create_stream()
        started_ns = time.perf_counter_ns()
        first_partial_media_ms: float | None = None
        first_partial_compute_ms: float | None = None
        chunk_sample_count = 320
        for offset in range(0, len(samples), chunk_sample_count):
            chunk = samples[offset : offset + chunk_sample_count]
            stream.accept_waveform(SAMPLE_RATE_HZ, chunk)
            while self._recognizer.is_ready(stream):
                self._recognizer.decode_stream(stream)
            if first_partial_media_ms is None and self._recognizer.get_result(stream).strip():
                first_partial_media_ms = (offset + len(chunk)) * 1_000 / SAMPLE_RATE_HZ
                first_partial_compute_ms = (time.perf_counter_ns() - started_ns) / 1_000_000

        endpoint_ns = time.perf_counter_ns()
        stream.input_finished()
        while self._recognizer.is_ready(stream):
            self._recognizer.decode_stream(stream)
        transcript = self._recognizer.get_result(stream).strip()
        return RecognitionSample(
            transcript=transcript,
            first_partial_media_ms=first_partial_media_ms,
            first_partial_compute_ms=first_partial_compute_ms,
            endpoint_finalization_ms=(time.perf_counter_ns() - endpoint_ns) / 1_000_000,
            word_error_rate=_word_error_rate(reference, transcript),
        )


class FasterWhisperEngine:
    package_names: tuple[str, ...] = (
        "ctranslate2",
        "faster-whisper",
        "numpy",
        "voicepatch",
    )

    def __init__(
        self,
        artifacts: tuple[ResolvedArtifact, ...],
        cache_directory: Path,
        thread_count: int,
    ) -> None:
        cache_directory.mkdir(parents=True, exist_ok=True)
        self._temporary_directory = tempfile.TemporaryDirectory(
            prefix="voicepatch-whisper-",
            dir=cache_directory,
        )
        model_directory = Path(self._temporary_directory.name)
        for artifact in artifacts:
            destination = model_directory / artifact.descriptor.filename
            try:
                os.link(artifact.path, destination)
            except OSError:
                destination.symlink_to(artifact.path)
        model_factory = cast(
            _WhisperModelFactory,
            importlib.import_module("faster_whisper").WhisperModel,
        )
        self._model = model_factory(
            str(model_directory),
            device="cpu",
            compute_type="int8",
            cpu_threads=thread_count,
            num_workers=1,
        )

    def recognize(self, samples: FloatArray, reference: str | None) -> RecognitionSample:
        endpoint_ns = time.perf_counter_ns()
        segments, _ = self._model.transcribe(
            samples,
            language="en",
            beam_size=1,
            best_of=1,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        transcript = " ".join(segment.text.strip() for segment in segments).strip()
        return RecognitionSample(
            transcript=transcript,
            first_partial_media_ms=None,
            first_partial_compute_ms=None,
            endpoint_finalization_ms=(time.perf_counter_ns() - endpoint_ns) / 1_000_000,
            word_error_rate=_word_error_rate(reference, transcript),
        )


async def _run(
    candidate: str,
    cache_directory: Path,
    audio_path: Path,
    reference: str | None,
    iterations: int,
    thread_count: int,
) -> dict[str, object]:
    samples = _read_wave(audio_path)
    manifest_path = MANIFESTS[candidate]
    manifest = load_artifact_manifest(manifest_path)
    artifacts = ArtifactStore(cache_directory).require(manifest)
    initialized_ns = time.perf_counter_ns()
    if candidate == "sherpa":
        engine: RecognitionEngine = await asyncio.to_thread(
            _create_sherpa_engine, artifacts, thread_count
        )
    else:
        engine = await asyncio.to_thread(
            _create_faster_whisper_engine,
            artifacts,
            cache_directory,
            thread_count,
        )
    initialization_ms = (time.perf_counter_ns() - initialized_ns) / 1_000_000
    recognition_samples: list[RecognitionSample] = []

    async def recognize() -> None:
        recognition_samples.append(await asyncio.to_thread(engine.recognize, samples, reference))

    report = await run_benchmark(
        f"stt-{candidate}",
        recognize,
        mode=BenchmarkMode.WARM,
        iterations=iterations,
        warmup_iterations=1,
        media_duration_seconds=len(samples) / SAMPLE_RATE_HZ,
        artifact_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        package_names=engine.package_names,
        thread_count=thread_count,
    )
    measured = recognition_samples[-iterations:]
    return {
        "candidate": candidate,
        "semantics": "native-streaming" if candidate == "sherpa" else "offline-baseline",
        "initialization_ms": initialization_ms,
        "audio_duration_ms": len(samples) * 1_000 / SAMPLE_RATE_HZ,
        "recognition_samples": [asdict(sample) for sample in measured],
        "benchmark": json.loads(report.to_json()),
    }


def _create_sherpa_engine(
    artifacts: tuple[ResolvedArtifact, ...], thread_count: int
) -> RecognitionEngine:
    return SherpaEngine(artifacts, thread_count)


def _create_faster_whisper_engine(
    artifacts: tuple[ResolvedArtifact, ...],
    cache_directory: Path,
    thread_count: int,
) -> RecognitionEngine:
    return FasterWhisperEngine(artifacts, cache_directory, thread_count)


def _read_wave(path: Path) -> FloatArray:
    with wave.open(str(path), "rb") as audio:
        if (
            audio.getframerate() != SAMPLE_RATE_HZ
            or audio.getnchannels() != 1
            or audio.getsampwidth() != 2
            or audio.getcomptype() != "NONE"
        ):
            raise ValueError("input must be uncompressed 16 kHz mono PCM S16LE WAVE")
        data = audio.readframes(audio.getnframes())
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32_768.0


def _word_error_rate(reference: str | None, transcript: str) -> float | None:
    if reference is None:
        return None
    expected = _words(reference)
    actual = _words(transcript)
    if not expected:
        raise ValueError("reference must contain at least one word")
    previous = list(range(len(actual) + 1))
    for expected_word in expected:
        current = [previous[0] + 1]
        for index, actual_word in enumerate(actual, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[index] + 1,
                    previous[index - 1] + (expected_word != actual_word),
                )
            )
        previous = current
    return previous[-1] / len(expected)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.casefold())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", choices=tuple(MANIFESTS), required=True)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--reference")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    arguments = parser.parse_args()
    if arguments.iterations <= 0:
        parser.error("--iterations must be positive")
    if arguments.threads <= 0:
        parser.error("--threads must be positive")
    result = asyncio.run(
        _run(
            arguments.candidate,
            arguments.cache_dir,
            arguments.audio,
            arguments.reference,
            arguments.iterations,
            arguments.threads,
        )
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
