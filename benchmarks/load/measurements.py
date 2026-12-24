import asyncio
import contextlib
import math
import os
import platform
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass

from voicepatch.observability import NoOpTelemetry
from voicepatch.ports import MetricKind, MetricRecord

FIRST_AUDIO = "voicepatch_commit_to_first_audio_ms"
BARGE_IN = "voicepatch_barge_in_stop_ms"
EVENT_LOOP = "voicepatch_event_loop_lag_ms"
AUDIO_DROPS = "voicepatch_audio_frames_dropped_total"
DRAIN = "voicepatch_process_drain_ms"
HISTOGRAMS = {
    FIRST_AUDIO,
    BARGE_IN,
    EVENT_LOOP,
    DRAIN,
    "voicepatch_tts_first_audio_ms",
    "voicepatch_audio_queue_depth_samples",
    "voicepatch_queue_depth_items",
    "voicepatch_queue_latency_ms",
    "voicepatch_media_websocket_queue_depth",
    "voicepatch_media_pacing_lag_ms",
}
COUNTERS = {
    AUDIO_DROPS,
    "voicepatch_admission_rejections_total",
    "voicepatch_queue_overflows_total",
    "voicepatch_sessions_total",
    "voicepatch_generation_outcomes_total",
    "voicepatch_playback_samples_total",
    "voicepatch_process_forced_shutdowns_total",
}
SAMPLES_PER_METRIC = 4096


@dataclass(frozen=True, slots=True)
class Distribution:
    count: int
    retained: int
    p50: float
    p95: float
    p99: float
    maximum: float


def _summarize(values: deque[float], count: int, maximum: float) -> Distribution:
    ordered = sorted(values)
    p50, p95, p99 = (
        ordered[math.ceil(len(ordered) * percentile / 100) - 1] for percentile in (50, 95, 99)
    )
    return Distribution(count, len(ordered), p50, p95, p99, maximum)


class LoadTelemetry(NoOpTelemetry):
    def __init__(self) -> None:
        self.counters: Counter[str] = Counter()
        self._samples: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=SAMPLES_PER_METRIC)
        )
        self._counts: Counter[str] = Counter()
        self._maxima: dict[str, float] = {}

    def record_metric(self, record: MetricRecord) -> None:
        if record.name not in HISTOGRAMS and record.name not in COUNTERS:
            return
        labels = ",".join(f"{key}={value}" for key, value in record.attributes)
        series = f"{record.name}{{{labels}}}" if labels else record.name
        if record.kind is MetricKind.HISTOGRAM:
            value = float(record.value)
            self._counts[series] += 1
            self._samples[series].append(value)
            self._maxima[series] = max(value, self._maxima.get(series, value))
        else:
            self.counters[series] += int(record.value)

    def distributions(self) -> dict[str, Distribution]:
        return {
            series: _summarize(values, self._counts[series], self._maxima[series])
            for series, values in sorted(self._samples.items())
        }


@dataclass(frozen=True, slots=True)
class ProcessSample:
    wall_seconds: float
    cpu_seconds: float
    rss_bytes: int


async def command_output(*command: str) -> str:
    try:
        process = await asyncio.create_subprocess_exec(
            *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
        )
    except FileNotFoundError:
        return ""
    try:
        async with asyncio.timeout(8):
            output, _ = await process.communicate()
    finally:
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
    return output.decode().strip() if process.returncode == 0 else ""


async def sample_process() -> ProcessSample:
    rss_kib = await command_output("ps", "-o", "rss=", "-p", str(os.getpid()))
    if not rss_kib:
        raise RuntimeError("could not measure process RSS with ps")
    return ProcessSample(time.monotonic(), time.process_time(), int(rss_kib) * 1024)


async def cpu_model() -> str:
    if platform.system() == "Darwin":
        return (
            await command_output("sysctl", "-n", "machdep.cpu.brand_string") or platform.machine()
        )
    if platform.system() == "Linux":
        description = await command_output("lscpu")
        for line in description.splitlines():
            if line.startswith("Model name:"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()
