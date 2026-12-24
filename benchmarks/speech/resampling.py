import argparse
import asyncio
import ctypes
import hashlib
import importlib.metadata
import json
import math
import platform
import time
import wave
from ctypes.util import find_library
from pathlib import Path

import numpy as np

from benchmarks.load.measurements import cpu_model
from voicepatch.adapters.resampling import LibsamplerateResamplerFactory, SwresampleResamplerFactory
from voicepatch.contracts import AudioFormat, AudioFrame, SampleFormat
from voicepatch.ports import AudioResamplerFactory

FRAME_SECONDS = 0.02
INPUT_RATE = 48_000
OUTPUT_RATE = 16_000


def _frames(pcm: bytes, rate: int) -> tuple[AudioFrame, ...]:
    chunk_width = rate // 50 * 2
    return tuple(
        AudioFrame(
            pcm[offset : offset + chunk_width],
            rate,
            1,
            SampleFormat.PCM_S16LE,
            offset // 2 * 1_000_000_000 // rate,
            offset // chunk_width,
        )
        for offset in range(0, len(pcm), chunk_width)
    )


def _resample(
    factory: AudioResamplerFactory, pcm: bytes, input_rate: int, output_rate: int
) -> bytes:
    stream = factory.create(AudioFormat(input_rate), AudioFormat(output_rate))
    frames = [result.data for frame in _frames(pcm, input_rate) for result in stream.process(frame)]
    frames.extend(result.data for result in stream.flush())
    return b"".join(frames)


def _tone(rate: int, frequency: int) -> np.ndarray:
    return np.rint(12_000 * np.sin(2 * np.pi * frequency * np.arange(rate) / rate)).astype("<i2")


def _snr_db(reference: np.ndarray, actual: np.ndarray) -> float | None:
    error = reference - actual
    power = float(np.mean(error**2))
    return float(10 * np.log10(np.mean(reference**2) / power)) if power else None


def _tone_gain_db(factory: AudioResamplerFactory, frequency: int) -> float | None:
    converted = _resample(factory, _tone(INPUT_RATE, frequency).tobytes(), INPUT_RATE, OUTPUT_RATE)
    interior = np.frombuffer(converted, dtype="<i2")[800:-800].astype(np.float64)
    power = float(np.mean(interior**2))
    return float(10 * np.log10(power / (12_000**2 / 2))) if power else None


def _quality(factory: AudioResamplerFactory, speech: bytes) -> dict[str, float | None]:
    converted = _resample(factory, _tone(INPUT_RATE, 3000).tobytes(), INPUT_RATE, OUTPUT_RATE)
    output = np.frombuffer(converted, dtype="<i2")[800:-800].astype(np.float64)
    reference = _tone(OUTPUT_RATE, 3000)[800:-800].astype(np.float64)
    speech_24k = _resample(factory, speech, OUTPUT_RATE, 24_000)
    roundtrip = np.frombuffer(
        _resample(factory, speech_24k, 24_000, OUTPUT_RATE), dtype="<i2"
    ).astype(np.float64)
    original = np.frombuffer(speech, dtype="<i2")[: len(roundtrip)].astype(np.float64)
    return {
        "passband_3khz_snr_db": _snr_db(reference, output),
        "gain_7_3khz_db": _tone_gain_db(factory, 7300),
        "gain_8_3khz_db": _tone_gain_db(factory, 8300),
        "gain_10khz_db": _tone_gain_db(factory, 10000),
        "speech_roundtrip_snr_db": _snr_db(original[800:-800], roundtrip[800:-800]),
    }


def _percentiles(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    return {f"p{rank}": ordered[math.ceil(rank * len(ordered) / 100) - 1] for rank in (50, 95, 99)}


async def _sample_event_loop(samples: list[float]) -> None:
    loop = asyncio.get_running_loop()
    interval = 0.001
    while True:
        deadline = loop.time() + interval
        await asyncio.sleep(interval)
        samples.append(max(0, loop.time() - deadline) * 1000)


async def _load(factory: AudioResamplerFactory, sessions: int, cycles: int) -> dict[str, object]:
    pcm = _tone(INPUT_RATE, 440).tobytes()
    fixture = _frames(pcm * math.ceil((cycles + 1) / 50), INPUT_RATE)
    streams = [
        factory.create(AudioFormat(INPUT_RATE), AudioFormat(OUTPUT_RATE)) for _ in range(sessions)
    ]
    for stream in streams:
        stream.process(fixture[0])

    frame_times_ms: list[float] = []
    event_loop_lag_ms: list[float] = []
    loop = asyncio.get_running_loop()
    started = loop.time()
    cpu_ns = 0
    probe = asyncio.create_task(_sample_event_loop(event_loop_lag_ms))
    try:
        for cycle in range(1, cycles + 1):
            deadline = started + cycle * FRAME_SECONDS
            await asyncio.sleep(max(0, deadline - loop.time()))
            cpu_started = time.process_time_ns()
            for stream in streams:
                before = time.perf_counter_ns()
                stream.process(fixture[cycle])
                frame_times_ms.append((time.perf_counter_ns() - before) / 1_000_000)
            cpu_ns += time.process_time_ns() - cpu_started
    finally:
        probe.cancel()
        await asyncio.gather(probe, return_exceptions=True)

    for stream in streams:
        stream.flush()
    return {
        "frames": sessions * cycles,
        "process_frame_wall_ms": _percentiles(frame_times_ms),
        "event_loop_lag_ms": _percentiles(event_loop_lag_ms),
        "conversion_cpu_ms": cpu_ns / 1_000_000,
        "mean_cpu_percent_of_one_core": cpu_ns / ((loop.time() - started) * 1_000_000_000) * 100,
    }


def _read_speech(path: Path) -> bytes:
    with wave.open(str(path), "rb") as audio:
        if (
            audio.getframerate(),
            audio.getnchannels(),
            audio.getsampwidth(),
            audio.getcomptype(),
        ) != (
            OUTPUT_RATE,
            1,
            2,
            "NONE",
        ):
            raise ValueError("the speech fixture must be mono 16 kHz PCM S16LE")
        pcm = audio.readframes(audio.getnframes())
        if len(pcm) <= 3200:
            raise ValueError("the speech fixture must be longer than 100 ms")
        return pcm


def _native_version(path: Path | None) -> dict[str, str]:
    name = str(path) if path is not None else find_library("swresample")
    if name is None:
        raise RuntimeError("libswresample was not found; supply --library")
    library = ctypes.CDLL(name)
    library.swresample_version.argtypes = []
    library.swresample_version.restype = ctypes.c_uint
    library.swresample_license.argtypes = []
    library.swresample_license.restype = ctypes.c_char_p
    version = library.swresample_version()
    return {
        "libswresample": f"{version >> 16}.{(version >> 8) & 0xFF}.{version & 0xFF}",
        "installed_build_license": library.swresample_license().decode(),
    }


async def _run(
    library: Path | None, speech: bytes, sessions: int, cycles: int, reverse_order: bool
) -> dict[str, object]:
    results = {}
    adapters: dict[str, AudioResamplerFactory] = {
        "libsamplerate": LibsamplerateResamplerFactory(),
        "libswresample": SwresampleResamplerFactory(library),
    }
    order = tuple(reversed(adapters) if reverse_order else adapters)
    for name in order:
        factory = adapters[name]
        results[name] = {
            "quality": _quality(factory, speech),
            "load": await _load(factory, sessions, cycles),
        }

    return {
        "environment": {
            "platform": platform.platform(),
            "cpu": await cpu_model(),
            "python": platform.python_version(),
            "samplerate_binding": importlib.metadata.version("samplerate"),
            **_native_version(library),
        },
        "workload": {
            "sessions": sessions,
            "cycles": cycles,
            "frame_ms": FRAME_SECONDS * 1000,
            "input_rate_hz": INPUT_RATE,
            "output_rate_hz": OUTPUT_RATE,
            "speech_pcm_sha256": hashlib.sha256(speech).hexdigest(),
            "adapter_order": order,
        },
        "adapters": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare stateful mono PCM resamplers")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--speech-wav", type=Path, required=True)
    parser.add_argument("--sessions", type=int, default=32)
    parser.add_argument("--cycles", type=int, default=250)
    parser.add_argument("--reverse-order", action="store_true")
    args = parser.parse_args()
    if args.sessions <= 0 or args.cycles <= 0:
        parser.error("--sessions and --cycles must be positive")
    speech = _read_speech(args.speech_wav)
    print(
        json.dumps(
            asyncio.run(_run(args.library, speech, args.sessions, args.cycles, args.reverse_order)),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
