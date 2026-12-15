from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
import wave
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import UUID

from voicepatch.adapters.stt import (
    SHERPA_STREAMING_ZIPFORMER_EN_MANIFEST_PATH,
    SherpaSTTProvider,
)
from voicepatch.artifacts import ArtifactStore, ResolvedArtifact, load_artifact_manifest
from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    ConnectionId,
    ConversationId,
    SampleFormat,
    SessionContext,
    SessionId,
    TranscriptEvent,
    TranscriptKind,
)

SAMPLE_RATE_HZ = 16_000
FRAME_SAMPLE_COUNT = 320
NANOSECONDS_PER_SECOND = 1_000_000_000
SPEECH_ONSET_MS = 401.813
SHORT_SAMPLE_COUNT = 22_400
FIXTURE_MANIFEST_PATH = Path(__file__).with_name("manifests") / "librispeech-1089-134686-0001.json"


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    name: str
    audio_duration_ms: float
    transcript: str
    event_count: int
    final_count: int
    revisions_monotonic: bool
    first_partial_after_speech_onset_ms: float | None
    max_frame_processing_ms: float
    endpoint_finalization_ms: float


@dataclass(frozen=True, slots=True)
class CancellationResult:
    cancellation_ms: float
    task_cancelled: bool


async def _run(cache_directory: Path) -> dict[str, object]:
    model_manifest = load_artifact_manifest(SHERPA_STREAMING_ZIPFORMER_EN_MANIFEST_PATH)
    model_artifacts = ArtifactStore(cache_directory).require(model_manifest)
    fixture_manifest = load_artifact_manifest(FIXTURE_MANIFEST_PATH)
    fixture = ArtifactStore(cache_directory).require(fixture_manifest)[0]
    audio = _read_wave(fixture.path)
    paths = _paths_by_id(model_artifacts)
    provider = SherpaSTTProvider(
        encoder_path=paths["encoder"],
        decoder_path=paths["decoder"],
        joiner_path=paths["joiner"],
        tokens_path=paths["tokens"],
    )
    startup_started_ns = time.perf_counter_ns()
    await provider.start()
    startup_ms = (time.perf_counter_ns() - startup_started_ns) / 1_000_000
    short = await _recognize(provider, audio[: SHORT_SAMPLE_COUNT * 2], "short", 1)
    normal = await _recognize(provider, audio, "normal", 2)
    epoch = await _recognize(provider, audio, "epoch-restart", 3, repeat_with_restart=True)
    cancellation = await _measure_cancellation(provider, audio, 4)
    gates = {
        "first_partial_under_1000_ms": all(
            result.first_partial_after_speech_onset_ms is not None
            and result.first_partial_after_speech_onset_ms < 1_000
            for result in (short, normal)
        ),
        "processing_lag_under_100_ms": all(
            result.max_frame_processing_ms < 100 for result in (short, normal, epoch)
        ),
        "final_under_800_ms": all(
            result.endpoint_finalization_ms < 800 for result in (short, normal, epoch)
        ),
        "cancellation_under_150_ms": (
            cancellation.task_cancelled and cancellation.cancellation_ms < 150
        ),
        "stable_finals": all(
            result.final_count == 1 and result.revisions_monotonic
            for result in (short, normal, epoch)
        ),
    }
    return {
        "startup_ms": startup_ms,
        "model_manifest_sha256": hashlib.sha256(
            SHERPA_STREAMING_ZIPFORMER_EN_MANIFEST_PATH.read_bytes()
        ).hexdigest(),
        "fixture_manifest_sha256": hashlib.sha256(FIXTURE_MANIFEST_PATH.read_bytes()).hexdigest(),
        "scenarios": [asdict(short), asdict(normal), asdict(epoch)],
        "cancellation": asdict(cancellation),
        "gates": gates,
        "accepted": all(gates.values()),
    }


async def _recognize(
    provider: SherpaSTTProvider,
    audio: bytes,
    name: str,
    identifier: int,
    *,
    repeat_with_restart: bool = False,
) -> ScenarioResult:
    session = await provider.open_session(_context(identifier), AudioFormat(SAMPLE_RATE_HZ), "en")
    events_task = asyncio.create_task(_collect_events(session.events()))
    processing_ms: list[float] = []
    sequence = 0
    timestamp_samples = 0
    repeats = 2 if repeat_with_restart else 1
    for repeat in range(repeats):
        if repeat:
            timestamp_samples += SAMPLE_RATE_HZ // 2
        for offset in range(0, len(audio), FRAME_SAMPLE_COUNT * 2):
            frame_data = audio[offset : offset + FRAME_SAMPLE_COUNT * 2]
            started_ns = time.perf_counter_ns()
            await session.write(
                AudioFrame(
                    data=frame_data,
                    sample_rate_hz=SAMPLE_RATE_HZ,
                    channels=1,
                    sample_format=SampleFormat.PCM_S16LE,
                    timestamp_ns=timestamp_samples * NANOSECONDS_PER_SECOND // SAMPLE_RATE_HZ,
                    sequence=sequence,
                    discontinuity=repeat == 1 and offset == 0,
                )
            )
            processing_ms.append((time.perf_counter_ns() - started_ns) / 1_000_000)
            sequence += 1
            timestamp_samples += len(frame_data) // 2
    endpoint_started_ns = time.perf_counter_ns()
    await session.finish_input()
    endpoint_finalization_ms = (time.perf_counter_ns() - endpoint_started_ns) / 1_000_000
    events = await events_task
    await session.aclose()
    first_partial = next(
        (event for event in events if event.kind is TranscriptKind.PARTIAL),
        None,
    )
    first_partial_after_speech_onset_ms = (
        first_partial.timestamp_ns / 1_000_000 - SPEECH_ONSET_MS
        if first_partial is not None
        else None
    )
    return ScenarioResult(
        name=name,
        audio_duration_ms=timestamp_samples * 1_000 / SAMPLE_RATE_HZ,
        transcript=events[-1].text if events else "",
        event_count=len(events),
        final_count=sum(event.kind is TranscriptKind.FINAL for event in events),
        revisions_monotonic=[event.revision for event in events] == list(range(len(events))),
        first_partial_after_speech_onset_ms=first_partial_after_speech_onset_ms,
        max_frame_processing_ms=max(processing_ms),
        endpoint_finalization_ms=endpoint_finalization_ms,
    )


async def _measure_cancellation(
    provider: SherpaSTTProvider,
    audio: bytes,
    identifier: int,
) -> CancellationResult:
    session = await provider.open_session(_context(identifier), AudioFormat(SAMPLE_RATE_HZ), "en")
    operation = asyncio.create_task(
        session.write(
            AudioFrame(
                data=audio,
                sample_rate_hz=SAMPLE_RATE_HZ,
                channels=1,
                sample_format=SampleFormat.PCM_S16LE,
                timestamp_ns=0,
                sequence=0,
            )
        )
    )
    await asyncio.sleep(0)
    started_ns = time.perf_counter_ns()
    requested = operation.cancel()
    try:
        await operation
    except asyncio.CancelledError:
        task_cancelled = True
    else:
        task_cancelled = False
    cancellation_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
    await session.aclose()
    drain = await provider.open_session(_context(identifier + 1), AudioFormat(SAMPLE_RATE_HZ), "en")
    await drain.finish_input()
    await drain.aclose()
    return CancellationResult(
        cancellation_ms=cancellation_ms,
        task_cancelled=requested and task_cancelled,
    )


async def _collect_events(events: AsyncIterator[TranscriptEvent]) -> list[TranscriptEvent]:
    collected: list[TranscriptEvent] = []
    async for event in events:
        collected.append(event)
    return collected


def _context(value: int) -> SessionContext:
    identifier = UUID(int=value)
    return SessionContext(
        session_id=SessionId(identifier),
        conversation_id=ConversationId(identifier),
        connection_id=ConnectionId(identifier),
    )


def _paths_by_id(artifacts: tuple[ResolvedArtifact, ...]) -> dict[str, Path]:
    return {artifact.descriptor.artifact_id: artifact.path for artifact in artifacts}


def _read_wave(path: Path) -> bytes:
    with wave.open(str(path), "rb") as audio:
        if (
            audio.getframerate() != SAMPLE_RATE_HZ
            or audio.getnchannels() != 1
            or audio.getsampwidth() != 2
            or audio.getcomptype() != "NONE"
        ):
            raise ValueError("fixture must be uncompressed 16 kHz mono PCM S16LE WAVE")
        return audio.readframes(audio.getnframes())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--enforce-gates", action="store_true")
    arguments = parser.parse_args()
    result = asyncio.run(_run(arguments.cache_dir))
    print(json.dumps(result, indent=2))
    if arguments.enforce_gates and not result["accepted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
