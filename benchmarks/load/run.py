import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import socket
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path

from examples.backends.external.external_echo import EchoBackendClient
from examples.backends.external.llm.backend import LocalLLMBackendClient
from examples.backends.external.llm.inference import LlamaServerInference
from examples.local.server import (
    ComposeBackendAuthenticator,
    ComposeSessionAuthenticator,
    LocalClock,
    LocalIdentifiers,
)
from examples.local.speech import create_speech_providers
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import WebSocketException

from benchmarks.llm.media_smoke import _connect, _synthetic_utterance, _wave_utterance
from benchmarks.load.measurements import (
    AUDIO_DROPS,
    BARGE_IN,
    DRAIN,
    EVENT_LOOP,
    FIRST_AUDIO,
    LoadTelemetry,
    command_output,
    cpu_model,
    sample_process,
)
from voicepatch import STTInputMode
from voicepatch.adapters.auth import RoutingScopeAuthorizer
from voicepatch.artifacts import ArtifactStore, load_artifact_manifest
from voicepatch.contracts import RoutingScopeId
from voicepatch.observability import NoOpTelemetry
from voicepatch.ports import MetricRecord
from voicepatch.server import (
    ProcessPhase,
    StandaloneConfig,
    StandaloneDependencies,
    create_standalone_process,
)
from voicepatch.testing import InMemoryLedgerStore, NoOpEventJournal

FRAME_SECONDS = 0.02
SILENCE = bytes(640)
FIXTURE_MANIFEST_PATH = (
    Path(__file__).parent.parent / "speech" / "manifests" / "librispeech-1089-134686-0001.json"
)
ECHO_RESPONSE = "This is a fixed response for the voice session load benchmark. You may interrupt the response while it is playing."


@dataclass(frozen=True, slots=True)
class Workload:
    profile: str
    levels: tuple[int, ...]
    hold_seconds: float
    ramp_seconds: float
    ready_timeout_seconds: float
    capacity: int
    first_audio_budget_ms: float
    barge_in_budget_ms: float
    event_loop_budget_ms: float
    max_drop_ratio: float
    inference_endpoint: str | None
    inference_container: str | None
    artifact_cache: Path | None


@dataclass(slots=True)
class ClientResult:
    sent_frames: int = 0
    received_frames: int = 0
    breaks: int = 0
    error: str | None = None


class Phases(NoOpTelemetry):
    def __init__(self) -> None:
        self.ramp = LoadTelemetry()
        self.hold = LoadTelemetry()
        self.drain = LoadTelemetry()
        self.current = self.ramp

    def record_metric(self, record: MetricRecord) -> None:
        self.current.record_metric(record)


def _runtime_config(workload: Workload, port: int) -> StandaloneConfig:
    return StandaloneConfig(
        listener_host="127.0.0.1",
        listener_port=port,
        process_shutdown_timeout_ms=10_000,
        routing_scope=RoutingScopeId("load-benchmark"),
        pending_media_capacity=workload.capacity,
        pending_backend_capacity=workload.capacity,
        active_session_capacity=workload.capacity,
        admission_timeout_ms=5_000,
        input_sample_rate_hz=16_000,
        output_sample_rate_hz=24_000,
        stt_input_mode=STTInputMode.CONTINUOUS,
        vad_start_threshold=0.7,
        vad_end_threshold=0.3,
        speech_start_confirmation_ms=60,
        pause_notification_ms=250,
        utterance_endpoint_ms=500 if workload.profile == "fake" else 650,
        pre_roll_ms=100,
        control_queue_capacity=64,
        command_result_cache_capacity=64,
        transcript_buffer_capacity_chars=4096,
        inbound_audio_queue_capacity_ms=1000,
        outbound_audio_queue_capacity_ms=400,
        max_consecutive_audio_overflows=3,
        operation_timeout_ms=5000,
        session_shutdown_timeout_ms=3000,
        backend_max_text_message_bytes=65536,
        backend_inbound_message_capacity=64,
        backend_authentication_timeout_ms=5000,
        backend_handshake_timeout_ms=5000,
        backend_inbound_sequence_capacity=128,
        backend_gateway_replay_capacity=128,
        backend_disconnect_grace_ms=10_000,
        media_max_text_message_bytes=65536,
        media_max_binary_frame_bytes=65536,
        media_inbound_audio_capacity=32,
        media_outbound_audio_capacity=32,
        media_authentication_timeout_ms=5000,
        media_handshake_timeout_ms=5000,
    )


async def _receiver(
    websocket: ClientConnection, result: ClientResult, first_audio: asyncio.Event
) -> None:
    async for message in websocket:
        if isinstance(message, bytes):
            result.received_frames += 1
            first_audio.set()
        elif json.loads(message).get("type") == "playback.break":
            result.breaks += 1


async def _stream(
    websocket: ClientConnection,
    frames: tuple[bytes, ...],
    first_audio: asyncio.Event,
    result: ClientResult,
) -> None:
    first_turn = True
    while True:
        for frame in frames:
            await websocket.send(frame)
            result.sent_frames += 1
            await asyncio.sleep(FRAME_SECONDS)
            if first_turn and first_audio.is_set():
                break
        if first_turn:
            first_turn = False
            await first_audio.wait()
        else:
            await asyncio.sleep(0.25)


async def _session(
    endpoint: str,
    frames: tuple[bytes, ...],
    inference: LlamaServerInference | None,
    ready: asyncio.Event,
    stop: asyncio.Event,
    result: ClientResult,
) -> None:
    backend = (
        LocalLLMBackendClient(endpoint + "/v1/sessions", inference)
        if inference is not None
        else EchoBackendClient(endpoint + "/v1/sessions", ECHO_RESPONSE)
    )
    try:
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(backend.run())
            async with connect(endpoint + "/v1/media", proxy=None, close_timeout=2) as websocket:
                await _connect(websocket)
                await websocket.send('{"protocol_version":1,"type":"media.start"}')
                first_audio = asyncio.Event()
                ready.set()
                async with asyncio.TaskGroup() as media_tasks:
                    media_tasks.create_task(_receiver(websocket, result, first_audio))
                    sender = media_tasks.create_task(
                        _stream(websocket, frames, first_audio, result)
                    )
                    await stop.wait()
                    sender.cancel()
                    await asyncio.gather(sender, return_exceptions=True)
                    if websocket.close_code is None:
                        await websocket.send('{"protocol_version":1,"type":"media.stop"}')
    except* (OSError, RuntimeError, WebSocketException) as errors:
        error: BaseException = errors
        while isinstance(error, BaseExceptionGroup):
            error = error.exceptions[0]
        result.error = type(error).__name__
    finally:
        ready.set()


async def _sample_container(container: str | None) -> object:
    if container is None:
        return None
    payload = await command_output(
        "docker", "stats", "--no-stream", "--format", "{{json .}}", container
    )
    if not payload:
        return None
    stats = json.loads(payload)
    return {key: stats[key] for key in ("CPUPerc", "MemUsage", "MemPerc", "PIDs")}


async def _level(
    workload: Workload,
    target: int,
    frames: tuple[bytes, ...],
    provider_environment: Mapping[str, str],
    inference: LlamaServerInference | None,
) -> dict[str, object]:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    config = _runtime_config(workload, port)
    phases = Phases()
    providers = create_speech_providers(provider_environment)
    process = create_standalone_process(
        config,
        StandaloneDependencies(
            vad_provider=providers.vad,
            stt_provider=providers.stt,
            tts_provider=providers.tts,
            ledger_store=InMemoryLedgerStore(),
            event_journal=NoOpEventJournal(),
            clock=LocalClock(),
            identifiers=LocalIdentifiers(),
            attachment_authorizer=RoutingScopeAuthorizer(),
            media_authenticator=ComposeSessionAuthenticator(config.routing_scope),
            backend_authenticator=ComposeBackendAuthenticator(config.routing_scope),
            backend_capabilities={"output.content.plain_text": True},
            telemetry=phases,
        ),
        operational_http=True,
    )
    stop = asyncio.Event()
    running = asyncio.create_task(process.supervisor.run())
    results = [ClientResult() for _ in range(target)]
    clients_ready = [asyncio.Event() for _ in results]
    started = time.monotonic()
    try:
        async with asyncio.timeout(workload.ready_timeout_seconds):
            while not process.lifecycle.is_ready:
                finished, _ = await asyncio.wait((running,), timeout=FRAME_SECONDS)
                if finished:
                    await running
                    raise RuntimeError("standalone process stopped during startup")
        warmup_seconds = time.monotonic() - started
        idle = await sample_process()
        async with asyncio.timeout(target * workload.ramp_seconds + workload.hold_seconds + 30):
            async with asyncio.TaskGroup() as clients:
                for index, (result, attached) in enumerate(
                    zip(results, clients_ready, strict=True)
                ):
                    if index:
                        await asyncio.sleep(workload.ramp_seconds)
                    clients.create_task(
                        _session(
                            f"ws://127.0.0.1:{port}", frames, inference, attached, stop, result
                        )
                    )
                async with asyncio.timeout(10):
                    await asyncio.gather(*(attached.wait() for attached in clients_ready))
                active_at_hold = process.registry.active_session_count
                initial_input_frames = sum(result.sent_frames for result in results)
                phases.current = phases.hold
                hold_start = await sample_process()
                await asyncio.sleep(workload.hold_seconds)
                container_before_drain = await _sample_container(workload.inference_container)
                hold_end = await sample_process()
                held_input_frames = (
                    sum(result.sent_frames for result in results) - initial_input_frames
                )
                active_before_drain = process.registry.active_session_count
                phases.current = phases.drain
                drain_started = time.monotonic()
                stop.set()
                process.supervisor.request_shutdown()
            await running
            drain_wall_ms = (time.monotonic() - drain_started) * 1000
    finally:
        stop.set()
        if not running.done():
            process.supervisor.request_shutdown()
            await asyncio.wait_for(running, 12)

    after = await sample_process()
    container_after_drain = await _sample_container(workload.inference_container)
    distributions = phases.hold.distributions()
    drain_distributions = phases.drain.distributions()
    dropped = sum(
        value for name, value in phases.hold.counters.items() if name.startswith(AUDIO_DROPS)
    )
    ratio = dropped / held_input_frames if held_input_frames else None
    active_after = process.registry.active_session_count
    errors = [result.error for result in results if result.error is not None]
    failed_sessions = sum(
        phase.counters["voicepatch_sessions_total{outcome=failed}"]
        for phase in (phases.ramp, phases.hold, phases.drain)
    )
    violations = []
    if active_at_hold != target or active_before_drain != target or errors or failed_sessions:
        violations.append("session_availability")
    if any(result.received_frames == 0 for result in results):
        violations.append("missing_client_audio")
    for metric, budget in (
        (FIRST_AUDIO, workload.first_audio_budget_ms),
        (BARGE_IN, workload.barge_in_budget_ms),
        (EVENT_LOOP, workload.event_loop_budget_ms),
    ):
        if metric not in distributions:
            violations.append(f"missing:{metric}")
        elif distributions[metric].p95 > budget:
            violations.append(metric)
    if ratio is None or ratio > workload.max_drop_ratio:
        violations.append("audio_drop_ratio")
    if (
        active_after
        or process.lifecycle.phase is not ProcessPhase.STOPPED
        or DRAIN not in drain_distributions
        or phases.drain.counters["voicepatch_process_forced_shutdowns_total"]
    ):
        violations.append("drain")
    hold_duration = hold_end.wall_seconds - hold_start.wall_seconds
    return {
        "target_sessions": target,
        "warmup_seconds": warmup_seconds,
        "active_at_hold": active_at_hold,
        "active_before_drain": active_before_drain,
        "active_after_drain": active_after,
        "client_errors": errors,
        "failed_sessions": failed_sessions,
        "received_frames": sum(result.received_frames for result in results),
        "received_breaks": sum(result.breaks for result in results),
        "hold_seconds_measured": hold_duration,
        "hold_input_frames": held_input_frames,
        "hold_audio_drop_events": dropped,
        "hold_drop_events_per_input_frame": ratio,
        "rss_idle_bytes": idle.rss_bytes,
        "rss_before_drain_bytes": hold_end.rss_bytes,
        "rss_after_drain_bytes": after.rss_bytes,
        "rss_delta_per_active_session_bytes": (
            (hold_end.rss_bytes - idle.rss_bytes) / active_before_drain
            if active_before_drain
            else None
        ),
        "hold_mean_cpu_percent_of_one_core": (hold_end.cpu_seconds - hold_start.cpu_seconds)
        / hold_duration
        * 100,
        "container_before_drain": container_before_drain,
        "container_after_drain": container_after_drain,
        "drain_wall_ms": drain_wall_ms,
        "drain_cpu_seconds": after.cpu_seconds - hold_end.cpu_seconds,
        "ramp_counters": dict(phases.ramp.counters),
        "hold_counters": dict(phases.hold.counters),
        "drain_counters": dict(phases.drain.counters),
        "hold_distributions": {name: asdict(value) for name, value in distributions.items()},
        "drain_distribution": {
            name: asdict(value) for name, value in drain_distributions.items() if name == DRAIN
        },
        "violations": violations,
    }


def _arguments(argv: Sequence[str] | None = None) -> tuple[Workload, bool]:
    parser = argparse.ArgumentParser(
        description="Measure standalone voice session capacity over loopback"
    )
    parser.add_argument("--profile", choices=("fake", "real", "llm"), default="fake")
    parser.add_argument("--levels", type=int, nargs="+")
    parser.add_argument("--capacity", type=int, default=64)
    parser.add_argument("--hold-seconds", type=float)
    parser.add_argument("--ramp-seconds", type=float, default=0.1)
    parser.add_argument("--ready-timeout-seconds", type=float, default=30)
    parser.add_argument("--first-audio-budget-ms", type=float)
    parser.add_argument("--barge-in-budget-ms", type=float, default=50)
    parser.add_argument("--event-loop-budget-ms", type=float, default=30)
    parser.add_argument("--max-drop-ratio", type=float, default=0)
    parser.add_argument("--artifact-cache", type=Path)
    parser.add_argument("--inference-endpoint")
    parser.add_argument("--inference-container")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke and args.profile != "fake":
        parser.error("--smoke uses the fake profile")
    if args.profile != "fake" and args.artifact_cache is None:
        parser.error("--artifact-cache is required for real and llm profiles")
    if args.profile == "llm" and args.inference_endpoint is None:
        parser.error("--inference-endpoint is required for the llm profile")
    if args.profile != "llm" and (args.inference_endpoint or args.inference_container):
        parser.error("inference options require the llm profile")
    levels = tuple(
        args.levels
        or ((2,) if args.smoke else (1, 4, 8, 16, 32) if args.profile == "fake" else (1, 2))
    )
    if any(level <= 0 for level in levels) or tuple(sorted(set(levels))) != levels:
        parser.error("--levels must be strictly increasing positive integers")
    if args.capacity <= 0 or not math.isfinite(args.max_drop_ratio) or args.max_drop_ratio < 0:
        parser.error("capacity must be positive and the drop ratio nonnegative")
    hold = (
        args.hold_seconds
        if args.hold_seconds is not None
        else (4 if args.profile == "fake" else 22)
    )
    first_audio = args.first_audio_budget_ms
    if first_audio is None:
        first_audio = {"fake": 100, "real": 1800, "llm": 2500}[args.profile]
    timings = (
        hold,
        args.ramp_seconds,
        args.ready_timeout_seconds,
        first_audio,
        args.barge_in_budget_ms,
        args.event_loop_budget_ms,
    )
    if any(not math.isfinite(value) or value <= 0 for value in timings):
        parser.error("timings and latency budgets must be positive")
    return Workload(
        args.profile,
        levels,
        hold,
        args.ramp_seconds,
        args.ready_timeout_seconds,
        args.capacity,
        first_audio,
        args.barge_in_budget_ms,
        args.event_loop_budget_ms,
        args.max_drop_ratio,
        args.inference_endpoint,
        args.inference_container,
        args.artifact_cache,
    ), bool(args.smoke)


def _environment(workload: Workload) -> dict[str, str]:
    threads = {
        "VOICEPATCH_REAL_VAD_THREADS": "1",
        "VOICEPATCH_REAL_STT_THREADS": "1",
        "VOICEPATCH_REAL_TTS_THREADS": "4",
    }
    environment = {name: os.getenv(name, default) for name, default in threads.items()}
    environment["VOICEPATCH_SPEECH_PROFILE"] = "fake" if workload.profile == "fake" else "real"
    if workload.artifact_cache is not None:
        environment["VOICEPATCH_ARTIFACT_CACHE"] = str(workload.artifact_cache)
    return environment


def _frames(workload: Workload) -> tuple[tuple[bytes, ...], str | None]:
    if workload.artifact_cache is None or workload.profile == "fake":
        return _synthetic_utterance(), None
    (fixture,) = ArtifactStore(workload.artifact_cache).require(
        load_artifact_manifest(FIXTURE_MANIFEST_PATH)
    )
    return _wave_utterance(fixture.path) + (SILENCE,) * 20, fixture.descriptor.sha256


def _package_versions() -> dict[str, str]:
    packages = {}
    for package in ("voicepatch", "uvicorn", "websockets", "onnxruntime", "sherpa-onnx"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return packages


def _speech_manifest_hashes() -> dict[str, str]:
    manifest_patterns = (
        "vad/silero-vad-v6.3.json",
        "stt/sherpa-streaming-zipformer-en-2023-06-26-int8.json",
        "tts/kokoro-82m-v1.0.json",
    )
    adapters = Path(__file__).resolve().parents[2] / "src" / "voicepatch" / "adapters"
    return {
        name: hashlib.sha256((adapters / name).read_bytes()).hexdigest()
        for name in manifest_patterns
    }


async def _inference_container_metadata(container: str | None) -> dict[str, object] | None:
    if container is None:
        return None
    raw_image, raw_arguments = await asyncio.gather(
        command_output("docker", "inspect", "--format", "{{.Config.Image}}", container),
        command_output("docker", "inspect", "--format", "{{json .Args}}", container),
    )
    arguments = json.loads(raw_arguments) if raw_arguments else []
    settings = {
        option: arguments[index + 1]
        for index, option in enumerate(arguments[:-1])
        if option in {"--threads", "--parallel", "--ctx-size", "--n-gpu-layers"}
    }
    return {"image": raw_image or None, "settings": settings}


async def _run(workload: Workload) -> dict[str, object]:
    frames, fixture_sha256 = await asyncio.to_thread(_frames, workload)
    environment = _environment(workload)
    manifests = (
        await asyncio.to_thread(_speech_manifest_hashes) if workload.profile != "fake" else {}
    )
    inference_container = await _inference_container_metadata(workload.inference_container)
    inference = (
        LlamaServerInference(
            workload.inference_endpoint, max_tokens=64, temperature=0, timeout_seconds=15
        )
        if workload.inference_endpoint is not None
        else None
    )
    try:
        results = [
            await _level(workload, target, frames, environment, inference)
            for target in workload.levels
        ]
    finally:
        if inference is not None:
            await inference.aclose()
    return {
        "workload": {
            "profile": workload.profile,
            "levels": workload.levels,
            "ramp_seconds_per_session": workload.ramp_seconds,
            "target_hold_seconds": workload.hold_seconds,
            "frame_duration_ms": FRAME_SECONDS * 1000,
            "utterance_frames": len(frames),
            "repeat_pause_seconds": 0.25,
            "fixture_sha256": fixture_sha256,
            "first_audio_p95_budget_ms": workload.first_audio_budget_ms,
            "barge_in_p95_budget_ms": workload.barge_in_budget_ms,
            "event_loop_lag_p95_budget_ms": workload.event_loop_budget_ms,
            "max_drop_events_per_input_frame": workload.max_drop_ratio,
            "voicepatch_config": _runtime_config(workload, 1).model_dump(exclude={"listener_port"}),
        },
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "logical_cpus": os.cpu_count(),
            "cpu_model": await cpu_model(),
            "python": platform.python_version(),
            "packages": _package_versions(),
            "git_revision": await command_output("git", "rev-parse", "HEAD"),
            "git_worktree_dirty": bool(await command_output("git", "status", "--porcelain")),
            "provider_threads": {
                name: int(value) for name, value in environment.items() if name.endswith("_THREADS")
            }
            if workload.profile != "fake"
            else {},
            "speech_manifest_sha256": manifests,
            "inference_container": inference_container,
            "inference_max_tokens": 64 if inference is not None else None,
            "inference_temperature": 0 if inference is not None else None,
            "process_scope": "standalone gateway, WebSocket clients, and backend protocol handlers in one process",
        },
        "levels": results,
        "first_budget_breach_sessions": next(
            (result["target_sessions"] for result in results if result["violations"]), None
        ),
    }


def _assert_smoke(report: dict[str, object]) -> None:
    levels = report["levels"]
    assert isinstance(levels, list)
    for result in levels:
        required_metrics = {FIRST_AUDIO, BARGE_IN}
        if (
            result["active_before_drain"] != result["target_sessions"]
            or result["active_after_drain"] != 0
            or result["client_errors"]
            or result["failed_sessions"]
            or result["received_breaks"] == 0
            or not required_metrics <= result["hold_distributions"].keys()
            or "missing_client_audio" in result["violations"]
            or "drain" in result["violations"]
        ):
            raise RuntimeError(
                "model-free load smoke did not complete audio, interruption, and drain"
            )


def main(argv: Sequence[str] | None = None) -> None:
    workload, smoke = _arguments(argv)
    with redirect_stdout(sys.stderr):
        report = asyncio.run(_run(workload))
    print(json.dumps(report, indent=2, sort_keys=True))
    if smoke:
        _assert_smoke(report)


if __name__ == "__main__":
    main()
