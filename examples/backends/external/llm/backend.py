import argparse
import asyncio
import contextlib
import json
import os
import time
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal
from uuid import uuid4

import httpx
from examples.backends.external.llm.inference import (
    ConversationHistory,
    InferenceClient,
    LlamaServerInference,
    SpeechTextSegmenter,
)
from examples.backends.external.wire import (
    BackendProtocolError,
    BackendWireState,
    JsonObject,
    decode_message,
    string_value,
)
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

CommandSender = Callable[[JsonObject, JsonObject], Awaitable[None]]
MetricsSink = Callable[["GenerationMetrics"], None]
ConversationSink = Callable[[str, str], None]
EventSink = Callable[[JsonObject], None]
INTERRUPTION_NOTICE = "Please don't interrupt me."


@dataclass(frozen=True, slots=True)
class LLMBackendConfig:
    history_turns: int = 8
    history_characters: int = 8_000
    user_characters: int = 2_000
    output_characters: int = 2_000
    min_segment_characters: int = 16
    max_segment_characters: int = 160
    processed_event_capacity: int = 128

    def __post_init__(self) -> None:
        positive_values = (
            self.history_turns,
            self.history_characters,
            self.user_characters,
            self.output_characters,
            self.min_segment_characters,
            self.max_segment_characters,
            self.processed_event_capacity,
        )
        if any(value <= 0 for value in positive_values):
            raise ValueError("LLM backend bounds must be positive")
        if self.user_characters >= self.history_characters:
            raise ValueError("user character limit must be smaller than history limit")
        if self.min_segment_characters > self.max_segment_characters:
            raise ValueError("minimum segment size cannot exceed maximum segment size")
        if self.max_segment_characters > self.output_characters:
            raise ValueError("maximum segment size cannot exceed output limit")


@dataclass(frozen=True, slots=True)
class GenerationMetrics:
    outcome: str
    error_type: str | None
    duration_ms: float
    first_segment_ms: float | None
    segment_count: int
    output_characters: int
    source: Literal["llm", "interruption"]


@dataclass(slots=True)
class _Reply:
    generation_id: str
    segments: list[tuple[str, str]] = field(default_factory=list)

    def continuation(self, playback: JsonObject) -> tuple[str, ...]:
        for index, (segment_id, text) in enumerate(self.segments):
            if segment_id != playback.get("played_segment_id"):
                continue
            played_content = playback.get("played_content")
            suffix = text
            if isinstance(played_content, str) and text.startswith(played_content):
                suffix = text[len(played_content) :].lstrip()
            remaining = tuple(segment for _, segment in self.segments[index + 1 :])
            return (suffix, *remaining) if suffix and text != INTERRUPTION_NOTICE else remaining
        return ()


class LLMSessionController:
    def __init__(
        self,
        inference: InferenceClient,
        sender: CommandSender,
        *,
        config: LLMBackendConfig = LLMBackendConfig(),
        metrics: MetricsSink | None = None,
        conversation: ConversationSink | None = None,
    ) -> None:
        self._inference = inference
        self._sender = sender
        self._config = config
        self._metrics = metrics or (lambda _: None)
        self._conversation = conversation or (lambda _role, _text: None)
        self._history = ConversationHistory(
            max_turns=config.history_turns,
            max_characters=config.history_characters,
            max_user_characters=config.user_characters,
        )
        self._processed_event_ids: deque[str] = deque()
        self._processed_event_set: set[str] = set()
        self._active_generation: asyncio.Task[None] | None = None
        self._reply: _Reply | None = None
        self._speaking_utterance: object = None
        self._speech_paused = False
        self._interrupted_reply: tuple[object, tuple[str, ...]] | None = None
        self._interruption_answered = False
        self.finished = False

    @property
    def history(self) -> ConversationHistory:
        return self._history

    async def handle_event(self, envelope: JsonObject, payload: JsonObject) -> None:
        event_type = string_value(payload.get("type"), "event type")
        if event_type == "user.speech.started":
            self._speaking_utterance = payload.get("utterance_id")
            self._speech_paused = False
            self._interrupted_reply = None
            self._interruption_answered = False
            await self.cancel_generation()
            return
        if event_type in ("user.speech.paused", "user.speech.resumed"):
            if payload.get("utterance_id") == self._speaking_utterance:
                self._speech_paused = event_type == "user.speech.paused"
                if self._speech_paused:
                    self._continue_interrupted_reply(envelope)
            return
        if event_type == "playback.outcome" and payload.get("outcome") == "interrupted":
            reply = self._reply
            if reply is not None and reply.generation_id == payload.get("generation_id"):
                self._interrupted_reply = (self._speaking_utterance, reply.continuation(payload))
                self._reply = None
                if self._speech_paused:
                    self._continue_interrupted_reply(envelope)
            return
        if event_type == "user.utterance.committed":
            event_id = string_value(payload.get("event_id"), "event ID")
            if event_id in self._processed_event_set:
                return
            self._remember_event(event_id)
            text = string_value(payload.get("text"), "committed utterance text")
            language = payload.get("language")
            if language is not None and not isinstance(language, str):
                raise BackendProtocolError("utterance language must be a string or null")
            self._conversation("user", text)
            interrupted = self._interrupted_reply
            if interrupted is not None and interrupted[0] == payload.get("utterance_id"):
                self._continue_interrupted_reply(envelope)
                self._interrupted_reply = None
                return
            self._interrupted_reply = None
            self._speaking_utterance = None
            self._speech_paused = False
            await self.cancel_generation()
            self._active_generation = asyncio.create_task(
                self._generate(envelope, text, language, fixed_segments=None)
            )
            return
        if event_type == "session.closed":
            self.finished = True
            await self.cancel_generation()

    def _continue_interrupted_reply(self, cause: JsonObject) -> None:
        interrupted = self._interrupted_reply
        if interrupted is None or self._interruption_answered:
            return
        self._interruption_answered = True
        self._active_generation = asyncio.create_task(
            self._generate(cause, "", "en", fixed_segments=(INTERRUPTION_NOTICE, *interrupted[1]))
        )

    async def cancel_generation(self) -> None:
        task = self._active_generation
        if task is None or task.done():
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def wait_idle(self) -> None:
        task = self._active_generation
        if task is not None:
            await asyncio.shield(task)

    async def aclose(self) -> None:
        await self.cancel_generation()

    async def _generate(
        self,
        cause: JsonObject,
        user_text: str,
        language: str | None,
        *,
        fixed_segments: tuple[str, ...] | None,
    ) -> None:
        started_ns = time.monotonic_ns()
        first_segment_ns: int | None = None
        turn_id = str(uuid4())
        generation_id = str(uuid4())
        reply = _Reply(generation_id)
        self._reply = reply
        generation_started = False
        outcome = "failed"
        error_type: str | None = None
        try:
            await self._sender(
                {
                    "schema_version": 1,
                    "type": "generation.start",
                    "turn_id": turn_id,
                    "generation_id": generation_id,
                    "replaces_generation_id": None,
                },
                cause,
            )
            generation_started = True
            async with contextlib.aclosing(
                self._response_segments(user_text, fixed_segments)
            ) as segments:
                async for segment in segments:
                    if first_segment_ns is None:
                        first_segment_ns = time.monotonic_ns()
                    segment_id = str(uuid4())
                    index = len(reply.segments)
                    reply.segments.append((segment_id, segment))
                    await self._send_segment(
                        cause,
                        turn_id,
                        generation_id,
                        segment_id,
                        index,
                        segment,
                        language,
                    )
            if not reply.segments:
                outcome = "empty"
                await self._cancel_command(cause, turn_id, generation_id)
                return
            await self._sender(
                {
                    "schema_version": 1,
                    "type": "generation.finish",
                    "turn_id": turn_id,
                    "generation_id": generation_id,
                },
                cause,
            )
            assistant_text = " ".join(segment for _, segment in reply.segments)
            if fixed_segments is None:
                self._history.commit(user_text, assistant_text)
            self._conversation("assistant", assistant_text)
            outcome = "completed"
        except asyncio.CancelledError:
            outcome = "cancelled"
            if generation_started:
                with contextlib.suppress(ConnectionClosed, ConnectionError, OSError):
                    await self._cancel_command(cause, turn_id, generation_id)
            raise
        except (httpx.HTTPError, ValueError, BackendProtocolError, OSError) as error:
            error_type = type(error).__name__
            if generation_started:
                with contextlib.suppress(ConnectionClosed, ConnectionError, OSError):
                    await self._cancel_command(cause, turn_id, generation_id)
        finally:
            finished_ns = time.monotonic_ns()
            self._metrics(
                GenerationMetrics(
                    outcome=outcome,
                    error_type=error_type,
                    duration_ms=(finished_ns - started_ns) / 1_000_000,
                    first_segment_ms=(
                        None
                        if first_segment_ns is None
                        else (first_segment_ns - started_ns) / 1_000_000
                    ),
                    segment_count=len(reply.segments),
                    output_characters=sum(len(text) for _, text in reply.segments),
                    source="llm" if fixed_segments is None else "interruption",
                )
            )
            if self._active_generation is asyncio.current_task():
                self._active_generation = None

    async def _response_segments(
        self, user_text: str, fixed_segments: tuple[str, ...] | None
    ) -> AsyncGenerator[str, None]:
        if fixed_segments is not None:
            for segment in fixed_segments:
                yield segment
            return
        segmenter = SpeechTextSegmenter(
            min_segment_characters=self._config.min_segment_characters,
            max_segment_characters=self._config.max_segment_characters,
            max_output_characters=self._config.output_characters,
        )
        messages = self._history.messages_for(user_text)
        deltas = self._inference.stream(messages)
        try:
            async for delta in deltas:
                for segment in segmenter.push(delta):
                    yield segment
                if segmenter.output_limit_reached:
                    break
        finally:
            if isinstance(deltas, AsyncGenerator):
                await deltas.aclose()
        for segment in segmenter.flush():
            yield segment

    async def _send_segment(
        self,
        cause: JsonObject,
        turn_id: str,
        generation_id: str,
        segment_id: str,
        index: int,
        content: str,
        language: str | None,
    ) -> None:
        await self._sender(
            {
                "schema_version": 1,
                "type": "generation.segment",
                "turn_id": turn_id,
                "generation_id": generation_id,
                "segment": {
                    "segment_id": segment_id,
                    "index": index,
                    "content": content,
                    "format": "plain_text",
                    "purpose": "response",
                    "language": language,
                    "voice_id": None,
                    "interruptible": True,
                },
            },
            cause,
        )

    async def _cancel_command(
        self,
        cause: JsonObject,
        turn_id: str,
        generation_id: str,
    ) -> None:
        await self._sender(
            {
                "schema_version": 1,
                "type": "generation.cancel",
                "turn_id": turn_id,
                "generation_id": generation_id,
            },
            cause,
        )

    def _remember_event(self, event_id: str) -> None:
        self._processed_event_ids.append(event_id)
        self._processed_event_set.add(event_id)
        if len(self._processed_event_ids) > self._config.processed_event_capacity:
            expired = self._processed_event_ids.popleft()
            self._processed_event_set.remove(expired)


class LocalLLMBackendClient:
    def __init__(
        self,
        endpoint: str,
        inference: InferenceClient,
        *,
        headers: Mapping[str, str] | None = None,
        config: LLMBackendConfig = LLMBackendConfig(),
        conversation: ConversationSink | None = None,
        on_event: EventSink | None = None,
        reconnect_attempts: int = 3,
        reconnect_delay_seconds: float = 0.1,
    ) -> None:
        if not endpoint.strip():
            raise ValueError("endpoint cannot be blank")
        if reconnect_attempts < 0:
            raise ValueError("reconnect_attempts cannot be negative")
        if reconnect_delay_seconds < 0:
            raise ValueError("reconnect_delay_seconds cannot be negative")
        self._endpoint = endpoint
        self._headers = dict(headers or {})
        self._reconnect_attempts = reconnect_attempts
        self._reconnect_delay_seconds = reconnect_delay_seconds
        self._wire = BackendWireState(
            ("user.speech.started", "user.speech.paused", "user.speech.resumed")
        )
        self._on_event = on_event
        self._websocket: ClientConnection | None = None
        self._send_lock = asyncio.Lock()
        self._session = LLMSessionController(
            inference,
            self._send_command,
            config=config,
            metrics=_write_metrics,
            conversation=conversation,
        )

    async def run(self) -> None:
        reconnects = 0
        try:
            while True:
                try:
                    async with connect(
                        self._endpoint,
                        additional_headers=self._headers or None,
                    ) as websocket:
                        self._websocket = websocket
                        await self._run_connection(websocket)
                except (ConnectionClosed, OSError):
                    if self._wire.session_id is None or reconnects >= self._reconnect_attempts:
                        raise
                finally:
                    self._websocket = None
                if self._session.finished:
                    return
                if self._wire.session_id is None or reconnects >= self._reconnect_attempts:
                    raise BackendProtocolError("backend connection ended before session completion")
                reconnects += 1
                await asyncio.sleep(self._reconnect_delay_seconds)
        finally:
            await self._session.aclose()

    async def _run_connection(self, websocket: ClientConnection) -> None:
        await websocket.send(json.dumps(self._wire.handshake_request()))
        async for raw_message in websocket:
            message = decode_message(raw_message)
            if "protocol_version" in message:
                self._wire.accept_handshake(message)
                continue
            async with self._send_lock:
                accepted = self._wire.accept_envelope(message)
                await websocket.send(json.dumps(accepted.acknowledgement))
            if message.get("kind") == "event":
                if self._on_event is not None:
                    self._on_event(accepted.payload)
                await self._session.handle_event(accepted.envelope, accepted.payload)
                if self._session.finished:
                    return

    async def _send_command(self, payload: JsonObject, cause: JsonObject) -> None:
        websocket = self._websocket
        if websocket is None:
            raise ConnectionError("backend websocket is disconnected")
        async with self._send_lock:
            command = self._wire.command(payload, cause)
            await websocket.send(json.dumps(command))


def _write_metrics(metrics: GenerationMetrics) -> None:
    print(json.dumps({"event": "llm.generation", **asdict(metrics)}, sort_keys=True), flush=True)


def _write_conversation(role: str, text: str) -> None:
    print(
        json.dumps(
            {"event": "llm.conversation", "role": role, "text": text},
            ensure_ascii=False,
            sort_keys=True,
        ),
        flush=True,
    )


def _environment_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the VoicePatch local LLM backend")
    parser.add_argument("endpoint", help="Backend WebSocket endpoint")
    parser.add_argument(
        "--inference-endpoint",
        default=os.environ.get(
            "VOICEPATCH_LLM_ENDPOINT",
            "http://127.0.0.1:8081/v1/chat/completions",
        ),
    )
    parser.add_argument(
        "--forever",
        action="store_true",
        help="Wait for another session after the current session closes",
    )
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--timeout-seconds", type=float, default=30.0)
    parser.add_argument("--history-turns", type=int, default=8)
    parser.add_argument("--history-characters", type=int, default=8_000)
    parser.add_argument("--user-characters", type=int, default=2_000)
    parser.add_argument("--output-characters", type=int, default=2_000)
    return parser.parse_args(argv)


async def _run_clients(arguments: argparse.Namespace) -> None:
    if arguments.max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if not 0.0 <= arguments.temperature <= 2.0:
        raise ValueError("temperature must be between zero and two")
    if arguments.timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    config = LLMBackendConfig(
        history_turns=arguments.history_turns,
        history_characters=arguments.history_characters,
        user_characters=arguments.user_characters,
        output_characters=arguments.output_characters,
    )
    inference = LlamaServerInference(
        arguments.inference_endpoint,
        max_tokens=arguments.max_tokens,
        temperature=arguments.temperature,
        timeout_seconds=arguments.timeout_seconds,
    )
    authorization = os.environ.get("VOICEPATCH_BACKEND_AUTHORIZATION")
    headers = {"authorization": authorization} if authorization else None
    conversation = (
        _write_conversation if _environment_flag("VOICEPATCH_LLM_LOG_CONVERSATION", True) else None
    )
    try:
        while True:
            try:
                await LocalLLMBackendClient(
                    arguments.endpoint,
                    inference,
                    headers=headers,
                    config=config,
                    conversation=conversation,
                ).run()
            except (ConnectionClosed, OSError):
                if not arguments.forever:
                    raise
                await asyncio.sleep(0.5)
            if not arguments.forever:
                return
    finally:
        await inference.aclose()


def main(argv: Sequence[str] | None = None) -> None:
    asyncio.run(_run_clients(_arguments(argv)))


if __name__ == "__main__":
    main()
