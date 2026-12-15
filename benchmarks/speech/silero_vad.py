import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from uuid import UUID

import numpy as np

from benchmarks.speech import BenchmarkMode, run_benchmark
from voicepatch.adapters.vad import SILERO_VAD_V6_3_MANIFEST_PATH, SileroVADProvider
from voicepatch.artifacts import ArtifactStore, load_artifact_manifest
from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    ConnectionId,
    ConversationId,
    SampleFormat,
    SessionContext,
    SessionId,
)


async def _run(cache_directory: Path, iterations: int) -> dict[str, object]:
    manifest = load_artifact_manifest(SILERO_VAD_V6_3_MANIFEST_PATH)
    resolved = ArtifactStore(cache_directory).require(manifest)
    provider = SileroVADProvider(resolved[0].path)
    await provider.start()
    identifier = UUID(int=1)
    session = await provider.open_session(
        SessionContext(
            session_id=SessionId(identifier),
            conversation_id=ConversationId(identifier),
            connection_id=ConnectionId(identifier),
        ),
        AudioFormat(sample_rate_hz=16_000),
    )
    silence = np.zeros(320, dtype="<i2").tobytes()
    probabilities: list[float] = []
    sequence = 0

    async def observe_silence() -> None:
        nonlocal sequence
        observation = await session.observe(
            AudioFrame(
                data=silence,
                sample_rate_hz=16_000,
                channels=1,
                sample_format=SampleFormat.PCM_S16LE,
                timestamp_ns=sequence * 20_000_000,
                sequence=sequence,
            )
        )
        sequence += 1
        probabilities.append(observation.speech_probability)

    try:
        report = await run_benchmark(
            "silero-vad-v6.3-silence-20ms",
            observe_silence,
            mode=BenchmarkMode.WARM,
            iterations=iterations,
            warmup_iterations=16,
            media_duration_seconds=0.02,
            artifact_manifest_sha256=hashlib.sha256(
                SILERO_VAD_V6_3_MANIFEST_PATH.read_bytes()
            ).hexdigest(),
            package_names=("numpy", "onnxruntime", "voicepatch"),
            thread_count=1,
        )
    finally:
        await session.aclose()
    return {
        "report": json.loads(report.to_json()),
        "silence_max_probability": max(probabilities),
        "silence_false_start_at_0_5": any(value >= 0.5 for value in probabilities),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--iterations", type=int, default=200)
    arguments = parser.parse_args()
    if arguments.iterations <= 0:
        parser.error("--iterations must be positive")
    print(json.dumps(asyncio.run(_run(arguments.cache_dir, arguments.iterations)), indent=2))


if __name__ == "__main__":
    main()
