from __future__ import annotations

import argparse
import asyncio
import json
import time
import wave
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import UUID, uuid4

from voicepatch import (
    SessionRuntime,
    SessionRuntimeConfig,
    SessionRuntimeDependencies,
    STTInputMode,
)
from voicepatch.adapters.stt import (
    SHERPA_STREAMING_ZIPFORMER_EN_MANIFEST_PATH,
    SherpaSTTProvider,
)
from voicepatch.adapters.tts import KOKORO_82M_V1_MANIFEST_PATH, KokoroTTSProvider
from voicepatch.adapters.vad import SILERO_VAD_V6_3_MANIFEST_PATH, SileroVADProvider
from voicepatch.artifacts import ArtifactStore, ResolvedArtifact, load_artifact_manifest
from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    CapabilityMap,
    ConnectionId,
    ContentFormat,
    ConversationId,
    GenerationFinishCommand,
    GenerationId,
    GenerationOutcome,
    GenerationOutcomeEvent,
    GenerationSegmentCommand,
    GenerationStartCommand,
    MessageId,
    NegotiatedCapabilities,
    PlaybackOutcome,
    PlaybackOutcomeEvent,
    SampleFormat,
    SegmentId,
    SessionContext,
    SessionId,
    SpeechSegment,
    TurnId,
    UserUtteranceCommittedEvent,
)
from voicepatch.testing import (
    AsyncGate,
    AsyncOperationScenario,
    AsyncStreamScenario,
    FakeBackendProvider,
    InMemoryLedgerStore,
    NoOpEventJournal,
    TelemetryRecorder,
)

SAMPLE_RATE_HZ = 16_000
OUTPUT_SAMPLE_RATE_HZ = 24_000
FRAME_SAMPLE_COUNT = 320
NANOSECONDS_PER_SECOND = 1_000_000_000
FIXTURE_MANIFEST_PATH = Path(__file__).with_name("manifests") / "librispeech-1089-134686-0001.json"


@dataclass(frozen=True, slots=True)
class NormalFlowResult:
    transcript: str
    commit_to_first_audio_ms: float
    sent_frame_count: int
    generation_outcome: str


@dataclass(frozen=True, slots=True)
class BargeInResult:
    confirmed_speech_to_playback_stop_ms: float
    sent_frame_count: int
    playback_break_count: int
    playback_outcome: str
    generation_outcome: str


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


class _PacedMediaTransport:
    def __init__(
        self,
        input_frames: tuple[AudioFrame, ...],
        *,
        wait_for_first_output: bool = False,
    ) -> None:
        self._input_frames = input_frames
        self._wait_for_first_output = wait_for_first_output
        self._first_output = asyncio.Event()
        self._playback_broken = asyncio.Event()
        self._closed = False
        self.sent_audio: list[AudioFrame] = []
        self.first_output_at_ns: int | None = None
        self.break_count = 0

    @property
    def capabilities(self) -> CapabilityMap:
        return {}

    def incoming_audio(self) -> AsyncIterator[AudioFrame]:
        return self._incoming_audio()

    async def send_audio(self, frame: AudioFrame) -> None:
        if self._closed:
            raise RuntimeError("media transport is closed")
        now_ns = time.perf_counter_ns()
        if self.first_output_at_ns is None:
            self.first_output_at_ns = now_ns
            self._first_output.set()
        else:
            target_ns = self.first_output_at_ns + len(self.sent_audio) * 20_000_000
            delay_seconds = (target_ns - now_ns) / NANOSECONDS_PER_SECOND
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)
        self.sent_audio.append(frame)

    async def break_playback(self) -> None:
        self.break_count += 1
        self._playback_broken.set()

    async def aclose(self) -> None:
        self._closed = True

    async def wait_for_first_output(self) -> None:
        await self._first_output.wait()

    async def wait_for_playback_break(self) -> None:
        await self._playback_broken.wait()

    async def _incoming_audio(self) -> AsyncIterator[AudioFrame]:
        if self._wait_for_first_output:
            await self._first_output.wait()
        for frame in self._input_frames:
            if self._closed:
                return
            yield frame


async def _run(cache_directory: Path) -> dict[str, object]:
    store = ArtifactStore(cache_directory)
    vad_paths = _paths_by_id(store, SILERO_VAD_V6_3_MANIFEST_PATH)
    stt_paths = _paths_by_id(store, SHERPA_STREAMING_ZIPFORMER_EN_MANIFEST_PATH)
    tts_paths = _paths_by_id(store, KOKORO_82M_V1_MANIFEST_PATH)
    fixture = store.require(load_artifact_manifest(FIXTURE_MANIFEST_PATH))[0]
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
    fixture_pcm = _read_wave(fixture.path)
    normal = await _normal_flow(vad, stt, tts, fixture_pcm)
    barge_in = await _barge_in(vad, stt, tts, fixture_pcm)
    gates = {
        "normal_first_audio_under_1500_ms": normal.commit_to_first_audio_ms < 1_500,
        "playback_stop_under_150_ms": barge_in.confirmed_speech_to_playback_stop_ms < 150,
        "normal_generation_completed": normal.generation_outcome
        == GenerationOutcome.COMPLETED.value,
        "barge_in_interrupted_playback": barge_in.playback_outcome
        == PlaybackOutcome.INTERRUPTED.value,
        "barge_in_cancelled_generation": barge_in.generation_outcome
        == GenerationOutcome.CANCELLED.value,
    }
    return {
        "startup_ms": startup_ms,
        "normal": asdict(normal),
        "barge_in": asdict(barge_in),
        "gates": gates,
        "accepted": all(gates.values()),
    }


async def _normal_flow(
    vad: SileroVADProvider,
    stt: SherpaSTTProvider,
    tts: KokoroTTSProvider,
    fixture_pcm: bytes,
) -> NormalFlowResult:
    context = _context()
    command_gate = AsyncGate()
    backend = FakeBackendProvider(
        AsyncStreamScenario(
            _commands(context),
            start=AsyncOperationScenario(gate=command_gate),
        )
    )
    transport = _PacedMediaTransport(_frames(fixture_pcm, trailing_silence_ms=800))
    runtime = _runtime(context, transport, backend, vad, stt, tts, TelemetryRecorder())
    running = asyncio.create_task(runtime.run())
    await runtime.wait_started()
    await _wait_until(
        lambda: (
            bool(backend.sessions)
            and any(
                isinstance(event, UserUtteranceCommittedEvent)
                for event in backend.sessions[0].sent_events
            )
        )
    )
    committed = next(
        event
        for event in backend.sessions[0].sent_events
        if isinstance(event, UserUtteranceCommittedEvent)
    )
    committed_at_ns = time.perf_counter_ns()
    command_gate.release()
    await transport.wait_for_first_output()
    await _wait_until(
        lambda: any(
            isinstance(event, GenerationOutcomeEvent) for event in backend.sessions[0].sent_events
        )
    )
    outcome = next(
        event
        for event in backend.sessions[0].sent_events
        if isinstance(event, GenerationOutcomeEvent)
    )
    await runtime.request_shutdown()
    await running
    if transport.first_output_at_ns is None:
        raise RuntimeError("normal flow produced no audio")
    return NormalFlowResult(
        transcript=committed.text,
        commit_to_first_audio_ms=(transport.first_output_at_ns - committed_at_ns) / 1_000_000,
        sent_frame_count=len(transport.sent_audio),
        generation_outcome=outcome.outcome.value,
    )


async def _barge_in(
    vad: SileroVADProvider,
    stt: SherpaSTTProvider,
    tts: KokoroTTSProvider,
    fixture_pcm: bytes,
) -> BargeInResult:
    context = _context()
    backend = FakeBackendProvider(AsyncStreamScenario(_commands(context)))
    speech = fixture_pcm[8_000 * 2 : 24_000 * 2]
    transport = _PacedMediaTransport(
        _frames(speech, trailing_silence_ms=800),
        wait_for_first_output=True,
    )
    telemetry = TelemetryRecorder()
    runtime = _runtime(context, transport, backend, vad, stt, tts, telemetry)
    running = asyncio.create_task(runtime.run())
    await runtime.wait_started()
    await transport.wait_for_playback_break()
    await _wait_until(
        lambda: any(
            isinstance(event, GenerationOutcomeEvent) for event in backend.sessions[0].sent_events
        )
    )
    playback = next(
        event
        for event in backend.sessions[0].sent_events
        if isinstance(event, PlaybackOutcomeEvent)
    )
    generation = next(
        event
        for event in backend.sessions[0].sent_events
        if isinstance(event, GenerationOutcomeEvent)
    )
    await runtime.request_shutdown()
    await running
    stop_ms = next(
        float(metric.value)
        for metric in telemetry.metrics
        if metric.name == "voicepatch_barge_in_stop_ms"
    )
    return BargeInResult(
        confirmed_speech_to_playback_stop_ms=stop_ms,
        sent_frame_count=len(transport.sent_audio),
        playback_break_count=transport.break_count,
        playback_outcome=playback.outcome.value,
        generation_outcome=generation.outcome.value,
    )


def _runtime(
    context: SessionContext,
    transport: _PacedMediaTransport,
    backend: FakeBackendProvider,
    vad: SileroVADProvider,
    stt: SherpaSTTProvider,
    tts: KokoroTTSProvider,
    telemetry: TelemetryRecorder,
) -> SessionRuntime:
    return SessionRuntime(
        context,
        NegotiatedCapabilities(),
        _config(),
        SessionRuntimeDependencies(
            transport=transport,
            backend_provider=backend,
            vad_provider=vad,
            stt_provider=stt,
            tts_provider=tts,
            ledger_store=InMemoryLedgerStore(),
            event_journal=NoOpEventJournal(),
            clock=_Clock(),
            identifiers=_Identifiers(),
            telemetry=telemetry,
        ),
    )


def _config() -> SessionRuntimeConfig:
    return SessionRuntimeConfig(
        input_audio_format=AudioFormat(sample_rate_hz=SAMPLE_RATE_HZ),
        output_audio_format=AudioFormat(sample_rate_hz=OUTPUT_SAMPLE_RATE_HZ),
        stt_input_mode=STTInputMode.CONTINUOUS,
        vad_start_threshold=0.7,
        vad_end_threshold=0.3,
        speech_start_confirmation_ms=60,
        pause_notification_ms=250,
        utterance_endpoint_ms=600,
        pre_roll_ms=100,
        control_queue_capacity=64,
        command_result_cache_capacity=64,
        transcript_buffer_capacity_chars=4_096,
        inbound_audio_queue_capacity_ms=10_000,
        outbound_audio_queue_capacity_ms=400,
        max_consecutive_audio_overflows=3,
        operation_timeout_ms=5_000,
        shutdown_timeout_ms=3_000,
    )


def _commands(
    context: SessionContext,
) -> tuple[GenerationStartCommand, GenerationSegmentCommand, GenerationFinishCommand]:
    generation_id = GenerationId(uuid4())
    turn_id = TurnId(uuid4())
    return (
        GenerationStartCommand(
            message_id=MessageId(uuid4()),
            session_id=context.session_id,
            turn_id=turn_id,
            generation_id=generation_id,
        ),
        GenerationSegmentCommand(
            message_id=MessageId(uuid4()),
            session_id=context.session_id,
            turn_id=turn_id,
            generation_id=generation_id,
            segment=SpeechSegment(
                segment_id=SegmentId(uuid4()),
                index=0,
                content="Hello from the speech gateway.",
                format=ContentFormat.PLAIN_TEXT,
                language="en",
                voice_id="af_heart",
            ),
        ),
        GenerationFinishCommand(
            message_id=MessageId(uuid4()),
            session_id=context.session_id,
            turn_id=turn_id,
            generation_id=generation_id,
        ),
    )


def _frames(pcm: bytes, *, trailing_silence_ms: int) -> tuple[AudioFrame, ...]:
    data = pcm + b"\x00\x00" * (SAMPLE_RATE_HZ * trailing_silence_ms // 1_000)
    frame_bytes = FRAME_SAMPLE_COUNT * 2
    frames = []
    for sequence, offset in enumerate(range(0, len(data), frame_bytes)):
        frame_data = data[offset : offset + frame_bytes]
        if len(frame_data) < frame_bytes:
            frame_data += bytes(frame_bytes - len(frame_data))
        frames.append(
            AudioFrame(
                data=frame_data,
                sample_rate_hz=SAMPLE_RATE_HZ,
                channels=1,
                sample_format=SampleFormat.PCM_S16LE,
                timestamp_ns=sequence * 20_000_000,
                sequence=sequence,
            )
        )
    return tuple(frames)


def _context() -> SessionContext:
    return SessionContext(
        session_id=SessionId(uuid4()),
        conversation_id=ConversationId(uuid4()),
        connection_id=ConnectionId(uuid4()),
    )


def _paths_by_id(store: ArtifactStore, manifest_path: Path) -> dict[str, Path]:
    artifacts: tuple[ResolvedArtifact, ...] = store.require(load_artifact_manifest(manifest_path))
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


async def _wait_until(predicate: Callable[[], bool]) -> None:
    async with asyncio.timeout(30):
        while not predicate():  # noqa: ASYNC110
            await asyncio.sleep(0)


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
