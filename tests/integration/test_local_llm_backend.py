import asyncio
from collections import deque
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import pytest
from examples.backends.external.llm.backend import LLMBackendConfig, LLMSessionController
from examples.backends.external.llm.inference import ChatMessage
from examples.backends.external.wire import JsonObject

from voicepatch.artifacts import load_artifact_manifest


class _FakeInference:
    def __init__(self, responses: Sequence[Sequence[str]]) -> None:
        self._responses = deque(responses)
        self.requests: list[tuple[ChatMessage, ...]] = []

    def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        self.requests.append(tuple(messages))
        response = self._responses.popleft()

        async def generate() -> AsyncIterator[str]:
            for delta in response:
                yield delta

        return generate()

    async def aclose(self) -> None:
        pass


class _BlockingInference:
    def __init__(self) -> None:
        self.cancelled = asyncio.Event()

    def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        async def generate() -> AsyncIterator[str]:
            try:
                yield "The response has started."
                await asyncio.Future[None]()
            finally:
                self.cancelled.set()

        return generate()

    async def aclose(self) -> None:
        pass


def _event(event_id: str, event_type: str, **values: object) -> tuple[JsonObject, JsonObject]:
    payload: JsonObject = {
        "schema_version": 1,
        "event_id": event_id,
        "type": event_type,
        **values,
    }
    envelope: JsonObject = {
        "id": f"envelope-{event_id}",
        "payload": payload,
    }
    return envelope, payload


@pytest.mark.asyncio
async def test_llm_controller_keeps_bounded_context_across_turns() -> None:
    inference = _FakeInference(
        (
            ("Lisbon is the capital of Portugal.",),
            ("Its population is about half a million.",),
        )
    )
    commands: list[JsonObject] = []
    conversation: list[tuple[str, str]] = []

    async def send(payload: JsonObject, cause: JsonObject) -> None:
        commands.append(payload)

    controller = LLMSessionController(
        inference,
        send,
        conversation=lambda role, text: conversation.append((role, text)),
        config=LLMBackendConfig(
            history_turns=1,
            history_characters=1_000,
            user_characters=200,
            output_characters=200,
            min_segment_characters=8,
            max_segment_characters=100,
        ),
    )
    first = _event("event-1", "user.utterance.committed", text="What is Lisbon?", language="en")
    second = _event(
        "event-2",
        "user.utterance.committed",
        text="How many people live there?",
        language="en",
    )

    await controller.handle_event(*first)
    await controller.wait_idle()
    await controller.handle_event(*second)
    await controller.wait_idle()

    assert controller.history.turn_count == 1
    assert conversation == [
        ("user", "What is Lisbon?"),
        ("assistant", "Lisbon is the capital of Portugal."),
        ("user", "How many people live there?"),
        ("assistant", "Its population is about half a million."),
    ]
    assert [message.content for message in inference.requests[1][1:]] == [
        "What is Lisbon?",
        "Lisbon is the capital of Portugal.",
        "How many people live there?",
    ]
    assert [command["type"] for command in commands] == [
        "generation.start",
        "generation.segment",
        "generation.finish",
        "generation.start",
        "generation.segment",
        "generation.finish",
    ]


@pytest.mark.asyncio
async def test_llm_controller_cancels_generation_on_barge_in() -> None:
    inference = _BlockingInference()
    commands: list[JsonObject] = []
    conversation: list[tuple[str, str]] = []
    segment_started = asyncio.Event()

    async def send(payload: JsonObject, cause: JsonObject) -> None:
        commands.append(payload)
        if payload["type"] == "generation.segment":
            segment_started.set()

    controller = LLMSessionController(
        inference,
        send,
        conversation=lambda role, text: conversation.append((role, text)),
        config=LLMBackendConfig(
            history_characters=1_000,
            user_characters=200,
            output_characters=200,
            min_segment_characters=8,
            max_segment_characters=100,
        ),
    )
    committed = _event("event-1", "user.utterance.committed", text="Start", language="en")
    barge_in = _event("event-2", "user.speech.started")

    await controller.handle_event(*committed)
    await segment_started.wait()
    await controller.handle_event(*barge_in)

    assert inference.cancelled.is_set()
    assert [command["type"] for command in commands] == [
        "generation.start",
        "generation.segment",
        "generation.cancel",
    ]
    assert controller.history.turn_count == 0
    assert conversation == [("user", "Start")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("played_content", "remaining", "pause_before_outcome"),
    [
        (None, ["The second sentence.", "The final sentence."], False),
        ("The second sentence.", ["The final sentence."], True),
    ],
)
async def test_llm_controller_continues_interrupted_reply_without_inference(
    played_content: str | None, remaining: list[str], pause_before_outcome: bool
) -> None:
    inference = _FakeInference((("The first sentence. The second sentence. The final sentence.",),))
    commands: list[JsonObject] = []

    async def send(payload: JsonObject, cause: JsonObject) -> None:
        commands.append(payload)

    controller = LLMSessionController(inference, send)
    await controller.handle_event(
        *_event("first", "user.utterance.committed", text="Tell me a story", language="en")
    )
    await controller.wait_idle()
    initial_commands = len(commands)
    segment = commands[2]["segment"]
    started = _event("start", "user.speech.started", utterance_id="barge-in")
    paused = _event("pause", "user.speech.paused", utterance_id="barge-in")
    interrupted = _event(
        "interrupted",
        "playback.outcome",
        outcome="interrupted",
        generation_id=commands[0]["generation_id"],
        played_segment_id=segment["segment_id"],
        played_content=played_content,
    )
    committed = _event(
        "committed", "user.utterance.committed", utterance_id="barge-in", text="Stop", language="en"
    )

    await controller.handle_event(*started)
    if pause_before_outcome:
        await controller.handle_event(*paused)
    await controller.handle_event(*interrupted)
    if not pause_before_outcome:
        await controller.handle_event(*paused)
    await controller.wait_idle()
    response = commands[initial_commands:]
    if not pause_before_outcome:
        await controller.handle_event(*committed)
        await controller.handle_event(*committed)
        await controller.wait_idle()

    assert len(inference.requests) == 1
    assert commands[initial_commands:] == response
    assert response[0]["type"] == "generation.start"
    assert response[-1]["type"] == "generation.finish"
    assert [command["segment"]["content"] for command in response[1:-1]] == [
        "Please don't interrupt me.",
        *remaining,
    ]


def test_qwen_manifest_pins_the_redistributable_model() -> None:
    manifest_path = (
        Path(__file__).parents[2]
        / "examples/backends/external/llm/qwen2.5-0.5b-instruct-q4-k-m.json"
    )

    manifest = load_artifact_manifest(manifest_path)
    model = manifest.artifacts[0]

    assert model.sha256 == "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
    assert model.size_bytes == 491_400_032
    assert model.licenses[0].spdx_expression == "Apache-2.0"
