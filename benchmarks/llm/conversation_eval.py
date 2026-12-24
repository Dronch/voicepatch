import argparse
import asyncio
import hashlib
import json
import random
import re
import subprocess
import wave
from collections import deque
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from struct import iter_unpack, pack

import httpx
from examples.backends.external.llm.backend import INTERRUPTION_NOTICE, LocalLLMBackendClient
from examples.backends.external.llm.inference import (
    ChatMessage,
    ConversationHistory,
    InferenceClient,
    LlamaServerInference,
)
from examples.backends.external.wire import JsonObject, decode_message
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from benchmarks.llm.media_smoke import (
    FRAME_DURATION_MS,
    OUTPUT_SAMPLE_RATE_HZ,
    SAMPLES_PER_FRAME,
    _connect,
    _wave_utterance,
)

PHRASES = {
    "addition": "What is three plus four?",
    "subtraction": "What is three minus four?",
    "story": "Tell me a story about a dog.",
    "interrupt": "Stop. What is seven minus two?",
}
LONG_REPLY = (
    "One morning, a little dog went out to find his favorite ball. "
    "He looked under the table and walked down the street to the park. "
    "He saw a bird in a tree and waited until it flew away. "
    "Then he found the ball beside a bench and took it home."
)
INPUT_BYTES = SAMPLES_PER_FRAME * 2
OUTPUT_BYTES = OUTPUT_SAMPLE_RATE_HZ * FRAME_DURATION_MS // 1_000 * 2
TICK_SECONDS = FRAME_DURATION_MS / 1_000
CASES = ("clean", "silence", "noise", "echo", "interrupt")


class ScriptedInference:
    def __init__(self) -> None:
        self._responses = iter((LONG_REPLY, "The answer is five."))
        self.request_count = 0

    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        self.request_count += 1
        yield next(self._responses, "I heard another request.")

    async def aclose(self) -> None:
        pass


def _fixtures(directory: Path, voice: str) -> dict[str, Path]:
    directory.mkdir()
    paths = {}
    for name, phrase in PHRASES.items():
        path = directory / f"{name}.wav"
        subprocess.run(
            ["say", "-v", voice, "-r", "165", "--data-format=LEI16@16000", "-o", str(path), phrase],
            check=True,
            timeout=30,
        )
        paths[name] = path
    return paths


class MediaProbe:
    def __init__(self, path: Path, background: str, now: Callable[[], int]) -> None:
        self._path = path
        self._background = background
        self._now = now
        self._random = random.Random(42)
        self._echo_delay = deque([bytes(INPUT_BYTES)] * 5, maxlen=5)
        self._buffer = bytearray()
        self._buffering = True
        self._speech: deque[bytes] = deque()
        self.events: list[JsonObject] = []
        self.played_samples = 0
        self.highest_buffer_samples = 0
        self.discarded_samples = 0
        self.underruns = 0
        self.breaks = 0
        self.stop_requested = asyncio.Event()
        self.first_audio_ms: int | None = None
        self.last_frame_ms: int | None = None
        self.first_audio_played = asyncio.Event()

    def speak(self, path: Path) -> int:
        frames = _wave_utterance(path)
        self._speech.extend(frames)
        at_ms = self._now()
        self.events.append({"type": "fixture.started", "at_ms": at_ms, "fixture": path.stem})
        return at_ms

    async def receive(self, websocket: ClientConnection) -> None:
        async for message in websocket:
            at_ms = self._now()
            if isinstance(message, bytes):
                last = self.last_frame_ms
                self.last_frame_ms = at_ms
                if last is None or at_ms - last >= 100:
                    self.events.append(
                        {
                            "type": "audio.arrived",
                            "at_ms": at_ms,
                            "gap_ms": at_ms - last if last is not None else None,
                            "previous_frame_ms": last,
                        }
                    )
                if self.first_audio_ms is None:
                    self.first_audio_ms = at_ms
                self._buffer.extend(message)
                self.highest_buffer_samples = max(
                    self.highest_buffer_samples, len(self._buffer) // 2
                )
                continue
            event = decode_message(message)
            if event.get("type") == "playback.break":
                discarded = len(self._buffer) // 2
                self.events.append(
                    {
                        **event,
                        "at_ms": at_ms,
                        "played_samples": self.played_samples,
                        "discarded_samples": discarded,
                    }
                )
                self.breaks += 1
                self.discarded_samples += discarded
                self._buffer.clear()
                self._buffering = True
                if self._background == "echo":
                    self._background = "silence"

    def _render(self) -> bytes:
        if self._buffering:
            tail_ready = (
                bool(self._buffer)
                and self.last_frame_ms is not None
                and self._now() - self.last_frame_ms >= 120
            )
            if len(self._buffer) < OUTPUT_BYTES * 4 and not tail_ready:
                return bytes(OUTPUT_BYTES)
        self._buffering = False
        rendered = bytes(self._buffer[:OUTPUT_BYTES])
        del self._buffer[:OUTPUT_BYTES]
        self.played_samples += len(rendered) // 2
        if rendered:
            self.first_audio_played.set()
        if len(rendered) < OUTPUT_BYTES:
            self._buffering = True
            self.underruns += 1
            self.events.append({"type": "playback.underrun", "at_ms": self._now()})
        return rendered.ljust(OUTPUT_BYTES, b"\x00")

    def _input(self, rendered: bytes) -> bytes:
        if self._background == "echo":
            samples = [sample for (sample,) in iter_unpack("<h", rendered)]
            delayed = self._echo_delay.popleft()
            self._echo_delay.append(
                pack(
                    f"<{SAMPLES_PER_FRAME}h",
                    *(samples[i * 3 // 2] // 4 for i in range(SAMPLES_PER_FRAME)),
                )
            )
        elif self._background == "noise":
            delayed = pack(
                f"<{SAMPLES_PER_FRAME}h",
                *(self._random.randint(-180, 180) for _ in range(SAMPLES_PER_FRAME)),
            )
        else:
            delayed = bytes(INPUT_BYTES)
        return self._speech.popleft() if self._speech else delayed

    async def stream(self, websocket: ClientConnection) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time()
        tick = 0
        with wave.open(str(self._path), "wb") as audio:
            audio.setparams((1, 2, OUTPUT_SAMPLE_RATE_HZ, 0, "NONE", "not compressed"))
            while not self.stop_requested.is_set():
                rendered = self._render()
                audio.writeframesraw(rendered)
                await websocket.send(self._input(rendered))
                if tick % 10 == 0:
                    await self.progress(websocket)
                tick += 1
                deadline += TICK_SECONDS
                await asyncio.sleep(max(0, deadline - loop.time()))
        await websocket.send(json.dumps({"protocol_version": 1, "type": "media.stop"}))

    async def progress(self, websocket: ClientConnection) -> None:
        await websocket.send(
            json.dumps(
                {
                    "protocol_version": 1,
                    "type": "playback.progress",
                    "played_sample_count": self.played_samples,
                    "buffered_sample_count": len(self._buffer) // 2,
                    "underrun_count": self.underruns,
                }
            )
        )

    def drained(self, quiet_ms: int) -> bool:
        return (
            self.last_frame_ms is not None
            and self._now() - self.last_frame_ms >= quiet_ms
            and not self._buffer
        )


async def _until(predicate: Callable[[], bool], description: str) -> None:
    try:
        async with asyncio.timeout(30):
            while not predicate():  # noqa: ASYNC110
                await asyncio.sleep(0.02)
    except TimeoutError as error:
        raise TimeoutError(description) from error


def _matches(expected: str, actual: str) -> bool:
    return re.findall(r"[a-z0-9]+", expected.lower()) == re.findall(r"[a-z0-9]+", actual.lower())


def _answer_matches(answer: str, expected: str) -> bool:
    value = re.split(r"\b(?:equals?|is equal to|is|=)\b|=", answer.strip(), flags=re.IGNORECASE)[-1]
    normalized = value.strip().rstrip(".!").strip().lower()
    return (
        normalized
        in {"seven": ("seven", "7"), "minus one": ("minus one", "negative one", "-1")}[expected]
    )


def _playout_stalls(timeline: Sequence[JsonObject]) -> list[JsonObject]:
    latest_underrun = latest_boundary = -1
    stalls = []
    for event in timeline:
        at_ms = int(event["at_ms"])
        match event["type"]:
            case "fixture.started" | "playback.break" | "generation.outcome":
                latest_boundary = at_ms
            case "playback.underrun":
                latest_underrun = at_ms
            case "audio.arrived" if event["previous_frame_ms"] is not None:
                if (
                    latest_underrun > latest_boundary
                    and latest_underrun >= event["previous_frame_ms"]
                ):
                    stalls.append(
                        {
                            "underrun_at_ms": latest_underrun,
                            "resumed_at_ms": at_ms,
                            "frame_gap_ms": event["gap_ms"],
                        }
                    )
    return stalls


async def _text_control(endpoint: str) -> JsonObject:
    inference = LlamaServerInference(endpoint, temperature=0)
    history = ConversationHistory(max_turns=8, max_characters=8_000, max_user_characters=2_000)
    answers = []
    try:
        async with asyncio.timeout(30):
            for key, reference in (("addition", "seven"), ("subtraction", "minus one")):
                prompt = PHRASES[key]
                answer = "".join(
                    [piece async for piece in inference.stream(history.messages_for(prompt))]
                )
                answers.append(
                    {
                        "prompt": prompt,
                        "answer": answer,
                        "correct": _answer_matches(answer, reference),
                    }
                )
                if answer.strip():
                    history.commit(prompt, answer)
    except (TimeoutError, OSError, ValueError, httpx.HTTPError) as error:
        return {"answers": answers, "error": str(error) or type(error).__name__, "passed": False}
    finally:
        await inference.aclose()
    return {"answers": answers, "passed": all(answer["correct"] for answer in answers)}


async def _case(
    name: str, args: argparse.Namespace, fixtures: dict[str, Path], directory: Path
) -> JsonObject:
    loop = asyncio.get_running_loop()
    started = loop.time()

    def now() -> int:
        return round((loop.time() - started) * 1_000)

    backend_events: list[JsonObject] = []
    dialogue: list[JsonObject] = []
    probe = MediaProbe(directory / f"{name}.wav", name, now)
    inference: InferenceClient = (
        LlamaServerInference(args.inference_endpoint, temperature=0)
        if name == "clean"
        else ScriptedInference()
    )
    backend = LocalLLMBackendClient(
        args.backend_endpoint,
        inference,
        on_event=lambda event: backend_events.append({**event, "at_ms": now()}),
        conversation=lambda role, content: dialogue.append(
            {"role": role, "text": content, "at_ms": now()}
        ),
        reconnect_attempts=0,
    )
    expected = ["addition", "subtraction"] if name == "clean" else ["story"]
    if name == "interrupt":
        expected.append("interrupt")
    session_id = None
    errors = []
    interrupt_at_ms = None
    first_reply_end_samples = None

    def outcomes() -> list[JsonObject]:
        return [event for event in backend_events if event["type"] == "generation.outcome"]

    try:
        async with asyncio.timeout(75), connect(args.media_endpoint) as websocket:
            backend_task = asyncio.create_task(backend.run())
            tasks = [backend_task]
            try:
                session_id = await asyncio.wait_for(_connect(websocket), 8)
                await websocket.send(json.dumps({"protocol_version": 1, "type": "media.start"}))
                tasks.extend(
                    (
                        asyncio.create_task(probe.receive(websocket)),
                        asyncio.create_task(probe.stream(websocket)),
                    )
                )
                probe.speak(fixtures[expected[0]])
                if name == "interrupt":
                    await _until(
                        probe.first_audio_played.is_set, "initial response did not reach playout"
                    )
                    await asyncio.sleep(0.25)
                    interrupt_at_ms = probe.speak(fixtures["interrupt"])
                elif name == "clean":
                    await _until(
                        lambda: bool(outcomes()) and probe.drained(500),
                        "first response did not drain",
                    )
                    first_reply_end_samples = probe.played_samples
                    probe.speak(fixtures["subtraction"])
                await _until(
                    lambda: len(outcomes()) >= len(expected) and probe.drained(900),
                    "response did not finish and drain",
                )
            finally:
                probe.stop_requested.set()
                if len(tasks) == 3:
                    await asyncio.wait(tasks, timeout=4)
                for task in tasks:
                    if not task.done():
                        task.cancel()
                for result in await asyncio.gather(*tasks, return_exceptions=True):
                    if isinstance(result, BaseException) and not isinstance(
                        result, (asyncio.CancelledError, ConnectionClosed)
                    ):
                        errors.append(str(result))
    except (TimeoutError, OSError, ConnectionClosed) as error:
        errors.append(str(error) or type(error).__name__)
    finally:
        await inference.aclose()

    transcripts = [str(line["text"]) for line in dialogue if line["role"] == "user"]
    answers = [str(line["text"]) for line in dialogue if line["role"] == "assistant"]
    speech_starts = [event for event in backend_events if event["type"] == "user.speech.started"]
    commits = [
        event["at_ms"] for event in backend_events if event["type"] == "user.utterance.committed"
    ]
    playback = [event for event in backend_events if event["type"] == "playback.outcome"]
    breaks = [event for event in probe.events if event["type"] == "playback.break"]
    timeline = sorted([*backend_events, *probe.events], key=lambda event: event["at_ms"])
    stalls = _playout_stalls(timeline)
    fixture_starts = [
        event["at_ms"] for event in probe.events if event["type"] == "fixture.started"
    ]
    fixture_to_commit_ms = (
        [commit - start for start, commit in zip(fixture_starts, commits, strict=True)]
        if len(fixture_starts) == len(commits)
        else None
    )
    expected_break = next(
        (
            event
            for event in breaks
            if interrupt_at_ms is not None and 0 <= event["at_ms"] - interrupt_at_ms <= 1_000
        ),
        None,
    )
    checks = {
        "exact_transcripts": len(transcripts) == len(expected)
        and all(
            _matches(PHRASES[key], text) for key, text in zip(expected, transcripts, strict=True)
        ),
        "no_extra_speech_start": len(speech_starts) == len(expected),
        "audio_played": probe.played_samples > 0,
        "no_mid_reply_stalls": not stalls,
        "break_count": probe.breaks == (1 if name == "interrupt" else 0),
        "generation_outcomes": [event["outcome"] for event in outcomes()]
        == (["cancelled", "completed"] if name == "interrupt" else ["completed"] * len(expected)),
    }
    if name == "interrupt":
        (interruption,) = playback if len(playback) == 1 else ({},)
        checks["backend_interruption_position"] = bool(
            interruption.get("outcome") == "interrupted"
            and interruption.get("played_segment_id")
            and interruption.get("played_sample_count", 0) > 0
            and interruption.get("accuracy") != "unknown"
            and outcomes()
            and interruption["generation_id"] == outcomes()[0]["generation_id"]
            and backend_events.index(interruption) < backend_events.index(outcomes()[0])
        )
        checks["break_after_injected_speech"] = len(breaks) == 1 and expected_break is not None
        checks["audio_recovered_after_break"] = bool(
            breaks and probe.played_samples > breaks[0]["played_samples"]
        )
        checks["continuation_without_inference"] = (
            isinstance(inference, ScriptedInference)
            and inference.request_count == 1
            and len(answers) == 2
            and answers[1].startswith(INTERRUPTION_NOTICE)
            and answers[1].endswith("Then he found the ball beside a bench and took it home.")
        )
    if name == "clean":
        checks["audio_played_for_both_turns"] = (
            first_reply_end_samples is not None
            and 0 < first_reply_end_samples < probe.played_samples
        )
        checks["correct_llm_answers"] = len(answers) == 2 and all(
            _answer_matches(answer, result)
            for answer, result in zip(answers, ("seven", "minus one"), strict=True)
        )
    return {
        "case": name,
        "session_id": session_id,
        "checks": checks,
        "errors": errors,
        "dialogue": dialogue,
        "recognition": {
            "expected_utterances": expected,
            "recognized_utterances": len(transcripts),
            "fixture_to_commit_ms": fixture_to_commit_ms,
        },
        "interruptions": {
            "unexpected_break_count": len(breaks) - int(expected_break is not None),
            "expected_break_detected": expected_break is not None if name == "interrupt" else None,
        },
        "timeline": timeline,
        "playback_outcomes": playback,
        "underruns": probe.underruns,
        "mid_reply_stalls": stalls,
        "played_samples": probe.played_samples,
        "peak_buffer_samples": probe.highest_buffer_samples,
        "discarded_samples": probe.discarded_samples,
    }


async def _run(args: argparse.Namespace) -> int:
    args.output_dir.mkdir(parents=True, exist_ok=False)
    paths = (
        {key: args.fixtures_dir / f"{key}.wav" for key in PHRASES}
        if args.fixtures_dir
        else _fixtures(args.output_dir / "fixtures", args.voice)
    )
    for path in paths.values():
        _wave_utterance(path)
    cases: list[JsonObject] = []
    report: JsonObject = {
        "voice": args.voice if not args.fixtures_dir else None,
        "fixtures": {
            key: {"text": PHRASES[key], "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for key, path in paths.items()
        },
        "cases": cases,
    }
    selected = args.case or CASES
    gateway_log_since = datetime.now(UTC).isoformat()
    for name in selected:
        case = await _case(name, args, paths, args.output_dir)
        cases.append(case)
        (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps({key: case[key] for key in ("case", "session_id", "checks", "errors")}),
            flush=True,
        )
    if "clean" in selected:
        report["llm_text_control"] = await _text_control(args.inference_endpoint)
        (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.gateway_container:
        report["tts_log_check"] = await asyncio.to_thread(
            _check_tts_log, args.gateway_container, gateway_log_since
        )
        (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return int(
        any(case["errors"] or not all(case["checks"].values()) for case in cases)
        or ("llm_text_control" in report and not report["llm_text_control"]["passed"])
        or ("tts_log_check" in report and not report["tts_log_check"]["passed"])
    )


def _check_tts_log(container: str, since: str) -> JsonObject:
    try:
        logs = subprocess.run(
            ["docker", "logs", "--since", since, container],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return {"error": str(error), "passed": False}
    skipped = re.findall(r"^.*OOV word skipped: (.*)$", logs.stdout, re.MULTILINE)
    return {"skipped_tokens": skipped, "passed": not skipped}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the real local speech stack without a microphone"
    )
    parser.add_argument("--media-endpoint", default="ws://127.0.0.1:18080/v1/media")
    parser.add_argument("--backend-endpoint", default="ws://127.0.0.1:18080/v1/sessions")
    parser.add_argument("--inference-endpoint", default="http://127.0.0.1:8081/v1/chat/completions")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--voice", default="Samantha")
    parser.add_argument("--fixtures-dir", type=Path)
    parser.add_argument(
        "--gateway-container", help="Dedicated Docker gateway for the TTS log check"
    )
    parser.add_argument("--case", action="append", choices=CASES)
    raise SystemExit(asyncio.run(_run(parser.parse_args())))


if __name__ == "__main__":
    main()
