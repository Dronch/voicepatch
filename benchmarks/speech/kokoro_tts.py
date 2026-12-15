from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from uuid import UUID

from benchmarks.speech import BenchmarkMode, run_benchmark
from voicepatch.adapters.tts import KOKORO_82M_V1_MANIFEST_PATH, KokoroTTSProvider
from voicepatch.artifacts import ArtifactStore, ResolvedArtifact, load_artifact_manifest
from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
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
from voicepatch.ports import TTSSession

SAMPLE_RATE_HZ = 24_000
TEXT = "Hello from the speech gateway."


@dataclass(frozen=True, slots=True)
class SynthesisResult:
    first_audio_ms: float
    generation_ms: float
    audio_duration_ms: float
    real_time_factor: float
    frame_count: int
    max_frame_sample_count: int
    max_unpaced_frame_gap_ms: float
    sequence_stable: bool
    timestamps_stable: bool


@dataclass(frozen=True, slots=True)
class CancellationResult:
    cancellation_ms: float
    emitted_frame_count: int


@dataclass(frozen=True, slots=True)
class PacingResult:
    frame_count: int
    max_frame_gap_ms: float


async def _run(cache_directory: Path, iterations: int) -> dict[str, object]:
    manifest = load_artifact_manifest(KOKORO_82M_V1_MANIFEST_PATH)
    artifacts = ArtifactStore(cache_directory).require(manifest)
    paths = _paths_by_id(artifacts)
    provider = KokoroTTSProvider(
        model_path=paths["model"],
        voices_path=paths["voices"],
        voice_map_path=paths["voice-map"],
        tokens_path=paths["tokens"],
        lexicon_path=paths["lexicon"],
    )
    startup_started_ns = time.perf_counter_ns()
    await provider.start()
    startup_ms = (time.perf_counter_ns() - startup_started_ns) / 1_000_000
    session = await provider.open_session(_context())
    syntheses: list[SynthesisResult] = []

    async def synthesize() -> None:
        syntheses.append(await _synthesize(session, len(syntheses)))

    try:
        benchmark = await run_benchmark(
            "sherpa-kokoro-82m-v1.0",
            synthesize,
            mode=BenchmarkMode.WARM,
            iterations=iterations,
            artifact_manifest_sha256=hashlib.sha256(
                KOKORO_82M_V1_MANIFEST_PATH.read_bytes()
            ).hexdigest(),
            package_names=("numpy", "sherpa-onnx", "voicepatch"),
            thread_count=4,
        )
        pacing = await _measure_pacing(session, iterations)
        cancellation = await _measure_cancellation(session, iterations + 1)
    finally:
        await session.aclose()

    first_audio_p95_ms = _p95([result.first_audio_ms for result in syntheses])
    rtf_p95 = _p95([result.real_time_factor for result in syntheses])
    gates = {
        "first_audio_under_500_ms": first_audio_p95_ms < 500,
        "warm_rtf_under_0_5": rtf_p95 < 0.5,
        "paced_frame_gap_under_40_ms": pacing.max_frame_gap_ms < 40,
        "cancellation_under_150_ms": cancellation.cancellation_ms < 150,
        "no_audio_after_cancellation": cancellation.emitted_frame_count == 0,
        "bounded_stable_frames": all(
            result.max_frame_sample_count <= 480
            and result.sequence_stable
            and result.timestamps_stable
            for result in syntheses
        ),
    }
    return {
        "startup_ms": startup_ms,
        "benchmark": json.loads(benchmark.to_json()),
        "text": TEXT,
        "syntheses": [asdict(result) for result in syntheses],
        "summary": {
            "first_audio_median_ms": statistics.median(
                result.first_audio_ms for result in syntheses
            ),
            "first_audio_p95_ms": first_audio_p95_ms,
            "rtf_median": statistics.median(result.real_time_factor for result in syntheses),
            "rtf_p95": rtf_p95,
            "max_unpaced_frame_gap_ms": max(
                result.max_unpaced_frame_gap_ms for result in syntheses
            ),
        },
        "pacing": asdict(pacing),
        "cancellation": asdict(cancellation),
        "gates": gates,
        "accepted": all(gates.values()),
    }


async def _synthesize(session: TTSSession, iteration: int) -> SynthesisResult:
    generation = await session.start_generation(_request(iteration))
    started_ns = time.perf_counter_ns()
    arrivals_ns: list[int] = []
    frames: list[AudioFrame] = []
    try:
        async for frame in generation.audio():
            arrivals_ns.append(time.perf_counter_ns())
            frames.append(frame)
    finally:
        await generation.aclose()
    completed_ns = time.perf_counter_ns()
    if not frames:
        raise RuntimeError("Kokoro produced no audio")
    audio_sample_count = sum(frame.sample_count for frame in frames)
    audio_duration_ms = audio_sample_count * 1_000 / SAMPLE_RATE_HZ
    generation_ms = (completed_ns - started_ns) / 1_000_000
    expected_timestamps = []
    sample_count = 0
    for frame in frames:
        expected_timestamps.append(sample_count * 1_000_000_000 // SAMPLE_RATE_HZ)
        sample_count += frame.sample_count
    return SynthesisResult(
        first_audio_ms=(arrivals_ns[0] - started_ns) / 1_000_000,
        generation_ms=generation_ms,
        audio_duration_ms=audio_duration_ms,
        real_time_factor=generation_ms / audio_duration_ms,
        frame_count=len(frames),
        max_frame_sample_count=max(frame.sample_count for frame in frames),
        max_unpaced_frame_gap_ms=max(
            ((current - previous) / 1_000_000 for previous, current in pairwise(arrivals_ns)),
            default=0.0,
        ),
        sequence_stable=[frame.sequence for frame in frames] == list(range(len(frames))),
        timestamps_stable=[frame.timestamp_ns for frame in frames] == expected_timestamps,
    )


async def _measure_pacing(session: TTSSession, iteration: int) -> PacingResult:
    generation = await session.start_generation(_request(iteration))
    arrivals_ns: list[int] = []
    try:
        async for _frame in generation.audio():
            arrivals_ns.append(time.perf_counter_ns())
            target_ns = arrivals_ns[0] + len(arrivals_ns) * 20_000_000
            delay_seconds = (target_ns - time.perf_counter_ns()) / 1_000_000_000
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)
    finally:
        await generation.aclose()
    return PacingResult(
        frame_count=len(arrivals_ns),
        max_frame_gap_ms=max(
            ((current - previous) / 1_000_000 for previous, current in pairwise(arrivals_ns)),
            default=0.0,
        ),
    )


async def _measure_cancellation(session: TTSSession, iteration: int) -> CancellationResult:
    generation = await session.start_generation(_request(iteration))
    frames: list[AudioFrame] = []

    async def consume() -> None:
        async for frame in generation.audio():
            frames.append(frame)

    consumer = asyncio.create_task(consume())
    await asyncio.sleep(0.01)
    started_ns = time.perf_counter_ns()
    await generation.cancel()
    cancellation_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
    await consumer
    await generation.aclose()
    return CancellationResult(
        cancellation_ms=cancellation_ms,
        emitted_frame_count=len(frames),
    )


def _request(value: int) -> TTSRequest:
    return TTSRequest(
        generation_id=GenerationId(UUID(int=100 + value)),
        turn_id=TurnId(UUID(int=200 + value)),
        segment=SpeechSegment(
            segment_id=SegmentId(UUID(int=300 + value)),
            index=value,
            content=TEXT,
            format=ContentFormat.PLAIN_TEXT,
            language="en",
            voice_id="af_heart",
        ),
        output_format=AudioFormat(sample_rate_hz=SAMPLE_RATE_HZ),
    )


def _context() -> SessionContext:
    identifier = UUID(int=1)
    return SessionContext(
        session_id=SessionId(identifier),
        conversation_id=ConversationId(identifier),
        connection_id=ConnectionId(identifier),
    )


def _paths_by_id(artifacts: tuple[ResolvedArtifact, ...]) -> dict[str, Path]:
    return {artifact.descriptor.artifact_id: artifact.path for artifact in artifacts}


def _p95(values: list[float]) -> float:
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--enforce-gates", action="store_true")
    arguments = parser.parse_args()
    if arguments.iterations <= 0:
        parser.error("--iterations must be positive")
    result = asyncio.run(_run(arguments.cache_dir, arguments.iterations))
    print(json.dumps(result, indent=2))
    if arguments.enforce_gates and not result["accepted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
