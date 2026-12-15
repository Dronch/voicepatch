import importlib.metadata
import json
import os
import platform
import re
import resource
import statistics
import sys
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import asdict, dataclass
from enum import StrEnum


class BenchmarkMode(StrEnum):
    COLD = "cold"
    WARM = "warm"


@dataclass(frozen=True, slots=True)
class BenchmarkEnvironment:
    platform: str
    machine: str
    processor: str
    cpu_count: int | None
    gpu: str | None
    python: str
    packages: dict[str, str]
    thread_count: int


@dataclass(frozen=True, slots=True)
class BenchmarkSample:
    wall_time_ns: int
    cpu_time_ns: int
    real_time_factor: float | None


@dataclass(frozen=True, slots=True)
class BenchmarkSummary:
    median_wall_time_ns: int
    p95_wall_time_ns: int
    median_cpu_time_ns: int
    p95_cpu_time_ns: int
    median_real_time_factor: float | None
    p95_real_time_factor: float | None


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    name: str
    mode: BenchmarkMode
    environment: BenchmarkEnvironment
    artifact_manifest_sha256: str | None
    samples: tuple[BenchmarkSample, ...]
    summary: BenchmarkSummary
    peak_rss_bytes: int

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)


async def run_benchmark(
    name: str,
    operation: Callable[[], Awaitable[None]],
    *,
    mode: BenchmarkMode,
    iterations: int,
    warmup_iterations: int = 0,
    media_duration_seconds: float | None = None,
    artifact_manifest_sha256: str | None = None,
    package_names: Iterable[str] = (),
    thread_count: int = 1,
    gpu: str | None = None,
) -> BenchmarkReport:
    if not name:
        raise ValueError("name must not be empty")
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    if warmup_iterations < 0:
        raise ValueError("warmup_iterations must be non-negative")
    if media_duration_seconds is not None and media_duration_seconds <= 0:
        raise ValueError("media_duration_seconds must be positive")
    if thread_count <= 0:
        raise ValueError("thread_count must be positive")
    if (
        artifact_manifest_sha256 is not None
        and re.fullmatch(r"[0-9a-f]{64}", artifact_manifest_sha256) is None
    ):
        raise ValueError("artifact_manifest_sha256 must be a lowercase SHA-256 digest")

    for _ in range(warmup_iterations):
        await operation()

    samples: list[BenchmarkSample] = []
    for _ in range(iterations):
        wall_started_ns = time.perf_counter_ns()
        cpu_started_ns = time.process_time_ns()
        await operation()
        cpu_time_ns = time.process_time_ns() - cpu_started_ns
        wall_time_ns = time.perf_counter_ns() - wall_started_ns
        samples.append(
            BenchmarkSample(
                wall_time_ns=wall_time_ns,
                cpu_time_ns=cpu_time_ns,
                real_time_factor=(
                    wall_time_ns / (media_duration_seconds * 1_000_000_000)
                    if media_duration_seconds is not None
                    else None
                ),
            )
        )

    return BenchmarkReport(
        name=name,
        mode=mode,
        environment=_environment(package_names, thread_count, gpu),
        artifact_manifest_sha256=artifact_manifest_sha256,
        samples=tuple(samples),
        summary=_summarize(samples),
        peak_rss_bytes=_peak_rss_bytes(),
    )


def _environment(
    package_names: Iterable[str],
    thread_count: int,
    gpu: str | None,
) -> BenchmarkEnvironment:
    packages: dict[str, str] = {}
    for package_name in sorted(set(package_names)):
        try:
            packages[package_name] = importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError:
            packages[package_name] = "not-installed"
    return BenchmarkEnvironment(
        platform=platform.platform(),
        machine=platform.machine(),
        processor=platform.processor(),
        cpu_count=os.cpu_count(),
        gpu=gpu,
        python=sys.version,
        packages=packages,
        thread_count=thread_count,
    )


def _summarize(samples: list[BenchmarkSample]) -> BenchmarkSummary:
    wall_times = [sample.wall_time_ns for sample in samples]
    cpu_times = [sample.cpu_time_ns for sample in samples]
    real_time_factors = [
        sample.real_time_factor for sample in samples if sample.real_time_factor is not None
    ]
    return BenchmarkSummary(
        median_wall_time_ns=int(statistics.median(wall_times)),
        p95_wall_time_ns=int(_percentile_95(wall_times)),
        median_cpu_time_ns=int(statistics.median(cpu_times)),
        p95_cpu_time_ns=int(_percentile_95(cpu_times)),
        median_real_time_factor=(
            statistics.median(real_time_factors) if real_time_factors else None
        ),
        p95_real_time_factor=(
            float(_percentile_95(real_time_factors)) if real_time_factors else None
        ),
    )


def _percentile_95(values: list[int] | list[float]) -> int | float:
    ordered = sorted(values)
    index = max(0, (95 * len(ordered) + 99) // 100 - 1)
    return ordered[index]


def _peak_rss_bytes() -> int:
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return _normalize_peak_rss(peak_rss, platform.system())


def _normalize_peak_rss(peak_rss: int, system: str) -> int:
    return peak_rss if system == "Darwin" else peak_rss * 1_024


__all__ = ("BenchmarkMode", "BenchmarkReport", "run_benchmark")
