from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import statistics
import time
import wave
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from examples.backends.embedded.embedded_echo import EchoBackendProvider

from benchmarks.speech import BenchmarkMode, run_benchmark
from voicepatch import (
    PARTIAL_TRANSCRIPT_CAPABILITY,
    SessionRuntime,
    SessionRuntimeConfig,
    SessionRuntimeDependencies,
    STTInputMode,
)
from voicepatch.adapters.media import FileMediaTiming, FileMediaTransport
from voicepatch.adapters.stt import (
    SHERPA_STREAMING_ZIPFORMER_EN_MANIFEST_PATH,
    SherpaSTTProvider,
)
from voicepatch.adapters.tts import KOKORO_82M_V1_MANIFEST_PATH, KokoroTTSProvider
from voicepatch.adapters.vad import SILERO_VAD_V6_3_MANIFEST_PATH, SileroVADProvider
from voicepatch.artifacts import ArtifactStore, ResolvedArtifact, load_artifact_manifest
from voicepatch.contracts import (
    AudioFormat,
    BackendSubscription,
    ConnectionId,
    ConversationId,
    GenerationOutcomeEvent,
    JournalRecord,
    NegotiatedCapabilities,
    PlaybackOutcomeEvent,
    SessionContext,
    SessionId,
    UserSpeechStartedEvent,
    UserTranscriptPartialEvent,
    UserUtteranceCommittedEvent,
)
from voicepatch.testing import InMemoryLedgerStore, RecordingEventJournal

OUTPUT_SAMPLE_RATE_HZ = 24_000
NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class FileEvalSample:
    input_path: str
    output_audio_path: str
    events_path: str
    iteration: int
    transcript: str
    word_error_rate: float | None
    input_duration_ms: float
    first_partial_ms: float | None
    finalization_ms: float | None
    tts_first_audio_ms: float
    response_ms: float | None
    output_duration_ms: float
    generation_outcome: str
    playback_outcome: str | None


class _Clock:
    def monotonic_ns(self) -> int:
        return time.monotonic_ns()

    async def sleep_until_ns(self, deadline_ns: int) -> None:
        remaining_ns = deadline_ns - self.monotonic_ns()
        if remaining_ns > 0:
            await asyncio.sleep(remaining_ns / NANOSECONDS_PER_SECOND)


class _Identifiers:
    def next_uuid(self) -> UUID:
        return uuid4()


async def _run(
    cache_directory: Path,
    input_paths: tuple[Path, ...],
    output_directory: Path,
    timing: FileMediaTiming,
    iterations: int,
    warmup_iterations: int,
    trailing_silence_ms: int,
    input_speed: float,
    references: dict[str, str],
) -> dict[str, object]:
    store = ArtifactStore(cache_directory)
    vad_paths = _paths_by_id(store, SILERO_VAD_V6_3_MANIFEST_PATH)
    stt_paths = _paths_by_id(store, SHERPA_STREAMING_ZIPFORMER_EN_MANIFEST_PATH)
    tts_paths = _paths_by_id(store, KOKORO_82M_V1_MANIFEST_PATH)
    vad = SileroVADProvider(vad_paths["silero-vad-v6.3-onnx"])
    stt = SherpaSTTProvider(
        encoder_path=stt_paths["encoder"],
        decoder_path=stt_paths["decoder"],
        joiner_path=stt_paths["joiner"],
        tokens_path=stt_paths["tokens"],
    )
    tts = KokoroTTSProvider(
        model_path=tts_paths["model"],
        voices_path=tts_paths["voices"],
        voice_map_path=tts_paths["voice-map"],
        tokens_path=tts_paths["tokens"],
        lexicon_path=tts_paths["lexicon"],
    )
    startup_started_ns = time.perf_counter_ns()
    await asyncio.gather(vad.start(), stt.start(), tts.start())
    startup_ms = (time.perf_counter_ns() - startup_started_ns) / 1_000_000
    await asyncio.to_thread(output_directory.mkdir, parents=True, exist_ok=True)
    captured: list[FileEvalSample] = []
    operation_index = 0

    async def evaluate_corpus() -> None:
        nonlocal operation_index
        for input_path in input_paths:
            captured.append(
                await _evaluate_file(
                    input_path,
                    output_directory,
                    operation_index,
                    timing,
                    trailing_silence_ms,
                    input_speed,
                    references.get(input_path.name),
                    vad,
                    stt,
                    tts,
                )
            )
        operation_index += 1

    total_media_duration_seconds = sum(
        _wave_duration_seconds(path) + trailing_silence_ms / 1_000 for path in input_paths
    )
    report = await run_benchmark(
        "file-backed-speech-eval",
        evaluate_corpus,
        mode=BenchmarkMode.WARM,
        iterations=iterations,
        warmup_iterations=warmup_iterations,
        media_duration_seconds=total_media_duration_seconds,
        artifact_manifest_sha256=_manifest_set_digest(
            SILERO_VAD_V6_3_MANIFEST_PATH,
            SHERPA_STREAMING_ZIPFORMER_EN_MANIFEST_PATH,
            KOKORO_82M_V1_MANIFEST_PATH,
        ),
        package_names=("numpy", "onnxruntime", "sherpa-onnx", "voicepatch"),
        thread_count=1,
    )
    measured_count = iterations * len(input_paths)
    measured = captured[-measured_count:]
    return {
        "timing": timing.value,
        "startup_ms": startup_ms,
        "trailing_silence_ms": trailing_silence_ms,
        "input_speed": 1.0 if timing is FileMediaTiming.REALTIME else input_speed,
        "artifact_manifests": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                SILERO_VAD_V6_3_MANIFEST_PATH,
                SHERPA_STREAMING_ZIPFORMER_EN_MANIFEST_PATH,
                KOKORO_82M_V1_MANIFEST_PATH,
            )
        },
        "samples": [asdict(sample) for sample in measured],
        "eval_summary": _summarize_samples(measured),
        "benchmark": json.loads(report.to_json()),
    }


async def _evaluate_file(
    input_path: Path,
    output_directory: Path,
    iteration: int,
    timing: FileMediaTiming,
    trailing_silence_ms: int,
    input_speed: float,
    reference: str | None,
    vad: SileroVADProvider,
    stt: SherpaSTTProvider,
    tts: KokoroTTSProvider,
) -> FileEvalSample:
    artifact_name = f"{input_path.stem}.run-{iteration:03d}"
    output_path = output_directory / f"{artifact_name}.response.wav"
    events_path = output_directory / f"{artifact_name}.events.json"
    clock = _Clock()
    transport = FileMediaTransport(
        input_path,
        output_path,
        timing=timing,
        trailing_silence_ms=trailing_silence_ms,
        input_speed=input_speed if timing is FileMediaTiming.ACCELERATED else None,
        clock=clock,
    )
    journal = RecordingEventJournal()
    context = _context()
    runtime = SessionRuntime(
        context,
        NegotiatedCapabilities(effective={PARTIAL_TRANSCRIPT_CAPABILITY: True}),
        _config(transport.input_format),
        SessionRuntimeDependencies(
            transport=transport,
            backend_provider=EchoBackendProvider(),
            vad_provider=vad,
            stt_provider=stt,
            tts_provider=tts,
            ledger_store=InMemoryLedgerStore(),
            event_journal=journal,
            clock=clock,
            identifiers=_Identifiers(),
        ),
        subscriptions=(
            BackendSubscription.USER_SPEECH_STARTED,
            BackendSubscription.USER_TRANSCRIPT_PARTIAL,
        ),
    )
    running = asyncio.create_task(runtime.run())
    await runtime.wait_started()
    await _wait_until(
        lambda: any(isinstance(record, GenerationOutcomeEvent) for record in journal.records)
    )
    await runtime.request_shutdown()
    await running
    await asyncio.to_thread(_write_events, events_path, journal.records)
    return _sample(
        input_path,
        output_path,
        events_path,
        iteration,
        reference,
        timing,
        transport,
        journal.records,
    )


def _sample(
    input_path: Path,
    output_path: Path,
    events_path: Path,
    iteration: int,
    reference: str | None,
    timing: FileMediaTiming,
    transport: FileMediaTransport,
    records: Sequence[JournalRecord],
) -> FileEvalSample:
    committed = _first(records, UserUtteranceCommittedEvent)
    generation = _first(records, GenerationOutcomeEvent)
    playback = _optional_first(records, PlaybackOutcomeEvent)
    speech_started = _optional_first(records, UserSpeechStartedEvent)
    partial = _optional_first(records, UserTranscriptPartialEvent)
    if transport.first_output_at_ns is None or transport.output_format is None:
        raise RuntimeError("file eval produced no output audio")
    first_partial_ms = None
    finalization_ms = None
    response_ms = None
    if timing is FileMediaTiming.REALTIME and speech_started is not None and partial is not None:
        first_partial_ms = (partial.occurred_at_ns - speech_started.occurred_at_ns) / 1_000_000
    if timing is FileMediaTiming.REALTIME:
        if transport.input_started_at_ns is None:
            raise RuntimeError("realtime eval has no input start timestamp")
        speech_ended_at_ns = transport.input_started_at_ns + committed.speech_ended_at_ns
        finalization_ms = (committed.occurred_at_ns - speech_ended_at_ns) / 1_000_000
        response_ms = (transport.first_output_at_ns - speech_ended_at_ns) / 1_000_000
    return FileEvalSample(
        input_path=str(input_path),
        output_audio_path=str(output_path),
        events_path=str(events_path),
        iteration=iteration,
        transcript=committed.text,
        word_error_rate=_word_error_rate(reference, committed.text),
        input_duration_ms=_wave_duration_seconds(input_path) * 1_000,
        first_partial_ms=first_partial_ms,
        finalization_ms=finalization_ms,
        tts_first_audio_ms=(transport.first_output_at_ns - committed.occurred_at_ns) / 1_000_000,
        response_ms=response_ms,
        output_duration_ms=(
            transport.output_sample_count * 1_000 / transport.output_format.sample_rate_hz
        ),
        generation_outcome=generation.outcome.value,
        playback_outcome=playback.outcome.value if playback is not None else None,
    )


def _config(input_format: AudioFormat) -> SessionRuntimeConfig:
    return SessionRuntimeConfig(
        input_audio_format=input_format,
        output_audio_format=AudioFormat(sample_rate_hz=OUTPUT_SAMPLE_RATE_HZ),
        stt_input_mode=STTInputMode.CONTINUOUS,
        vad_start_threshold=0.7,
        vad_end_threshold=0.3,
        speech_start_confirmation_ms=60,
        pause_notification_ms=250,
        utterance_endpoint_ms=500,
        pre_roll_ms=100,
        control_queue_capacity=64,
        command_result_cache_capacity=64,
        transcript_buffer_capacity_chars=4_096,
        inbound_audio_queue_capacity_ms=10_000,
        outbound_audio_queue_capacity_ms=400,
        max_consecutive_audio_overflows=3,
        operation_timeout_ms=30_000,
        shutdown_timeout_ms=3_000,
    )


def _context() -> SessionContext:
    return SessionContext(
        session_id=SessionId(uuid4()),
        conversation_id=ConversationId(uuid4()),
        connection_id=ConnectionId(uuid4()),
    )


def _paths_by_id(store: ArtifactStore, manifest_path: Path) -> dict[str, Path]:
    artifacts: tuple[ResolvedArtifact, ...] = store.require(load_artifact_manifest(manifest_path))
    return {artifact.descriptor.artifact_id: artifact.path for artifact in artifacts}


def _resolve_inputs(paths: Sequence[Path]) -> tuple[Path, ...]:
    resolved: list[Path] = []
    for path in paths:
        if path.is_dir():
            resolved.extend(sorted(path.glob("*.wav")))
        elif path.suffix.lower() == ".wav" and path.is_file():
            resolved.append(path)
        else:
            raise ValueError(f"input is not a WAVE file or directory: {path}")
    unique = tuple(dict.fromkeys(path.resolve() for path in resolved))
    if not unique:
        raise ValueError("no WAVE inputs found")
    return unique


def _load_references(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    data: Any = json.loads(path.read_text())
    if not isinstance(data, dict) or not all(
        isinstance(name, str) and isinstance(text, str) and text.strip()
        for name, text in data.items()
    ):
        raise ValueError("reference manifest must map WAVE filenames to transcripts")
    return dict(data)


def _wave_duration_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as reader:
        return reader.getnframes() / reader.getframerate()


def _manifest_set_digest(*paths: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _write_events(path: Path, records: Sequence[JournalRecord]) -> None:
    path.write_text(
        json.dumps(
            [record.model_dump(mode="json") for record in records],
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def _summarize_samples(samples: Sequence[FileEvalSample]) -> dict[str, object]:
    return {
        "word_error_rate": _metric_summary([sample.word_error_rate for sample in samples]),
        "first_partial_ms": _metric_summary([sample.first_partial_ms for sample in samples]),
        "finalization_ms": _metric_summary([sample.finalization_ms for sample in samples]),
        "tts_first_audio_ms": _metric_summary([sample.tts_first_audio_ms for sample in samples]),
        "response_ms": _metric_summary([sample.response_ms for sample in samples]),
    }


def _metric_summary(values: Sequence[float | None]) -> dict[str, float] | None:
    measured = sorted(value for value in values if value is not None)
    if not measured:
        return None
    p95_index = max(0, (95 * len(measured) + 99) // 100 - 1)
    return {
        "median": float(statistics.median(measured)),
        "p95": measured[p95_index],
    }


def _first[RecordT: JournalRecord](
    records: Sequence[JournalRecord],
    record_type: type[RecordT],
) -> RecordT:
    record = _optional_first(records, record_type)
    if record is None:
        raise RuntimeError(f"missing {record_type.__name__} in eval journal")
    return record


def _optional_first[RecordT: JournalRecord](
    records: Sequence[JournalRecord],
    record_type: type[RecordT],
) -> RecordT | None:
    return next((record for record in records if isinstance(record, record_type)), None)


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
    return re.findall(r"[A-Z0-9']+", text.upper())


async def _wait_until(predicate: Callable[[], bool]) -> None:
    async with asyncio.timeout(60):
        while not predicate():  # noqa: ASYNC110
            await asyncio.sleep(0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--input", required=True, action="append", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--timing",
        choices=tuple(FileMediaTiming),
        default=FileMediaTiming.ACCELERATED,
        type=FileMediaTiming,
    )
    parser.add_argument("--iterations", default=5, type=int)
    parser.add_argument("--warmup-iterations", default=1, type=int)
    parser.add_argument("--trailing-silence-ms", default=800, type=int)
    parser.add_argument("--input-speed", default=4.0, type=float)
    parser.add_argument("--reference-manifest", type=Path)
    arguments = parser.parse_args()
    if arguments.iterations <= 0:
        parser.error("--iterations must be positive")
    if arguments.warmup_iterations < 0:
        parser.error("--warmup-iterations must be non-negative")
    if arguments.trailing_silence_ms < 0:
        parser.error("--trailing-silence-ms must be non-negative")
    if arguments.input_speed <= 0:
        parser.error("--input-speed must be positive")
    try:
        inputs = _resolve_inputs(arguments.input)
        references = _load_references(arguments.reference_manifest)
    except ValueError as error:
        parser.error(str(error))
    result = asyncio.run(
        _run(
            arguments.cache_dir,
            inputs,
            arguments.output_dir,
            arguments.timing,
            arguments.iterations,
            arguments.warmup_iterations,
            arguments.trailing_silence_ms,
            arguments.input_speed,
            references,
        )
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
