import argparse
import asyncio
import json
import time
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from websockets.asyncio.client import ClientConnection, connect

INPUT_SAMPLE_RATE_HZ = 16_000
OUTPUT_SAMPLE_RATE_HZ = 24_000
FRAME_DURATION_MS = 20
SAMPLES_PER_FRAME = INPUT_SAMPLE_RATE_HZ * FRAME_DURATION_MS // 1_000


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exercise local LLM through the media socket")
    parser.add_argument("--endpoint", default="ws://127.0.0.1:8080/v1/media")
    parser.add_argument("--timeout-seconds", type=float, default=15.0)
    parser.add_argument("--input-wav", type=Path)
    return parser.parse_args(argv)


async def _receive_json(websocket: ClientConnection) -> dict[str, Any]:
    message = await websocket.recv()
    if not isinstance(message, str):
        raise RuntimeError("expected a media control message")
    value: object = json.loads(message)
    if not isinstance(value, dict):
        raise RuntimeError("media control message must be an object")
    return cast(dict[str, Any], value)


async def _connect(websocket: ClientConnection) -> str:
    await websocket.send(
        json.dumps(
            {
                "protocol_version": 1,
                "type": "media.connect",
                "input_audio_format": {
                    "sample_rate_hz": INPUT_SAMPLE_RATE_HZ,
                    "channels": 1,
                    "sample_format": "pcm_s16le",
                },
                "output_audio_format": {
                    "sample_rate_hz": OUTPUT_SAMPLE_RATE_HZ,
                    "channels": 1,
                    "sample_format": "pcm_s16le",
                },
                "capabilities": {
                    "required": {"media.playback.break": True},
                    "preferred": {},
                },
                "transport_metadata": {"client": "llm-media-smoke"},
            }
        )
    )
    while True:
        message = await _receive_json(websocket)
        if message.get("type") == "connection.rejected":
            raise RuntimeError(str(message.get("error")))
        if message.get("type") == "media.accepted":
            return str(message["session_id"])


def _synthetic_utterance() -> tuple[bytes, ...]:
    speech = (1_000).to_bytes(2, "little", signed=True) * SAMPLES_PER_FRAME
    silence = bytes(SAMPLES_PER_FRAME * 2)
    return (speech,) * 5 + (silence,) * 30


def _wave_utterance(path: Path) -> tuple[bytes, ...]:
    with wave.open(str(path), "rb") as audio:
        if (
            audio.getframerate() != INPUT_SAMPLE_RATE_HZ
            or audio.getnchannels() != 1
            or audio.getsampwidth() != 2
            or audio.getcomptype() != "NONE"
        ):
            raise ValueError("input WAV must be mono 16 kHz PCM s16le")
        pcm = audio.readframes(audio.getnframes())
    frame_bytes = SAMPLES_PER_FRAME * 2
    frames = tuple(pcm[offset : offset + frame_bytes] for offset in range(0, len(pcm), frame_bytes))
    if frames and len(frames[-1]) != frame_bytes:
        frames = (*frames[:-1], frames[-1].ljust(frame_bytes, b"\x00"))
    silence = bytes(frame_bytes)
    return (*frames, *((silence,) * 30))


async def _send_utterance(websocket: ClientConnection, frames: Sequence[bytes]) -> None:
    for frame in frames:
        await websocket.send(frame)
        await asyncio.sleep(FRAME_DURATION_MS / 1_000)


async def _wait_for_audio(websocket: ClientConnection) -> int:
    while True:
        message = await websocket.recv()
        if isinstance(message, bytes):
            return len(message)


async def _wait_for_break(websocket: ClientConnection) -> tuple[int, int]:
    audio_frames = 0
    while True:
        message = await websocket.recv()
        if isinstance(message, bytes):
            audio_frames += 1
            continue
        value: object = json.loads(message)
        if isinstance(value, dict) and value.get("type") == "playback.break":
            return audio_frames, int(value["sequence"])


async def _drain_audio(websocket: ClientConnection, duration_seconds: float) -> int:
    deadline = asyncio.get_running_loop().time() + duration_seconds
    audio_frames = 0
    while remaining := deadline - asyncio.get_running_loop().time():
        if remaining <= 0:
            break
        try:
            message = await asyncio.wait_for(websocket.recv(), timeout=remaining)
        except TimeoutError:
            break
        if isinstance(message, bytes):
            audio_frames += 1
    return audio_frames


async def _run(arguments: argparse.Namespace) -> None:
    if arguments.timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    utterance = (
        _wave_utterance(arguments.input_wav)
        if arguments.input_wav is not None
        else _synthetic_utterance()
    )
    started_ns = time.monotonic_ns()
    async with connect(arguments.endpoint) as websocket:
        session_id = await asyncio.wait_for(
            _connect(websocket),
            timeout=arguments.timeout_seconds,
        )
        await websocket.send(json.dumps({"protocol_version": 1, "type": "media.start"}))
        await _send_utterance(websocket, utterance)
        first_audio_bytes = await asyncio.wait_for(
            _wait_for_audio(websocket),
            timeout=arguments.timeout_seconds,
        )
        break_waiter = asyncio.create_task(_wait_for_break(websocket))
        await _send_utterance(websocket, utterance)
        interrupted_audio_frames, break_sequence = await asyncio.wait_for(
            break_waiter,
            timeout=arguments.timeout_seconds,
        )
        second_audio_bytes = await asyncio.wait_for(
            _wait_for_audio(websocket),
            timeout=arguments.timeout_seconds,
        )
        second_audio_frames = 1 + await _drain_audio(websocket, 0.5)
        await websocket.send(json.dumps({"protocol_version": 1, "type": "media.stop"}))
    print(
        json.dumps(
            {
                "session_id": session_id,
                "duration_ms": (time.monotonic_ns() - started_ns) / 1_000_000,
                "first_audio_bytes": first_audio_bytes,
                "second_audio_bytes": second_audio_bytes,
                "second_audio_frames": second_audio_frames,
                "interrupted_audio_frames": interrupted_audio_frames,
                "playback_break_sequence": break_sequence,
            },
            indent=2,
            sort_keys=True,
        )
    )


def main(argv: Sequence[str] | None = None) -> None:
    asyncio.run(_run(_arguments(argv)))


if __name__ == "__main__":
    main()
