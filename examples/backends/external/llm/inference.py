import json
from collections import deque
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, cast

import httpx

DEFAULT_SYSTEM_PROMPT = (
    "You are a concise factual voice assistant. Answer in the user's language using plain "
    "text. Use at most two short sentences and say when you are uncertain. Do not use "
    "Markdown, lists, stage directions, or emoji."
)
MAX_SSE_LINE_CHARS = 1_048_576


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str


class InferenceClient(Protocol):
    def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]: ...

    async def aclose(self) -> None: ...


class LlamaServerInference:
    def __init__(
        self,
        endpoint: str,
        *,
        model: str = "local",
        max_tokens: int = 128,
        temperature: float = 0.2,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not endpoint.startswith(("http://", "https://")):
            raise ValueError("endpoint must use HTTP or HTTPS")
        if not model.strip():
            raise ValueError("model cannot be blank")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("temperature must be between zero and two")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._endpoint = endpoint
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=min(timeout_seconds, 5.0)),
            trust_env=False,
        )

    def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        return self._stream(messages)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str]:
        request = {
            "model": self._model,
            "messages": [
                {"role": message.role, "content": message.content} for message in messages
            ],
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
            "stream": True,
        }
        async with self._client.stream("POST", self._endpoint, json=request) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if len(line) > MAX_SSE_LINE_CHARS:
                    raise ValueError("inference event exceeds the maximum line size")
                if not line.startswith("data:"):
                    continue
                data = line.removeprefix("data:").strip()
                if data == "[DONE]":
                    return
                event = cast(object, json.loads(data))
                if not isinstance(event, dict):
                    raise ValueError("inference event must be an object")
                choices = event.get("choices")
                if not isinstance(choices, list) or not choices:
                    continue
                choice = choices[0]
                if not isinstance(choice, dict):
                    raise ValueError("inference choice must be an object")
                delta = choice.get("delta")
                if not isinstance(delta, dict):
                    continue
                content = delta.get("content")
                if isinstance(content, str) and content:
                    yield content


@dataclass(frozen=True, slots=True)
class _ConversationTurn:
    user: str
    assistant: str

    @property
    def character_count(self) -> int:
        return len(self.user) + len(self.assistant)


class ConversationHistory:
    def __init__(
        self,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_turns: int = 8,
        max_characters: int = 8_000,
        max_user_characters: int = 2_000,
    ) -> None:
        if not system_prompt.strip():
            raise ValueError("system_prompt cannot be blank")
        if max_turns <= 0:
            raise ValueError("max_turns must be positive")
        if max_characters <= 0:
            raise ValueError("max_characters must be positive")
        if max_user_characters <= 0 or max_user_characters >= max_characters:
            raise ValueError("max_user_characters must be smaller than max_characters")
        self._system_prompt = system_prompt
        self._max_turns = max_turns
        self._max_characters = max_characters
        self._max_user_characters = max_user_characters
        self._turns: deque[_ConversationTurn] = deque()
        self._character_count = 0

    @property
    def turn_count(self) -> int:
        return len(self._turns)

    @property
    def character_count(self) -> int:
        return self._character_count

    def messages_for(self, user_text: str) -> tuple[ChatMessage, ...]:
        normalized_user = user_text.strip()[: self._max_user_characters]
        if not normalized_user:
            raise ValueError("user_text cannot be blank")
        budget = self._max_characters - len(normalized_user)
        selected: deque[_ConversationTurn] = deque()
        for turn in reversed(self._turns):
            if turn.character_count > budget:
                break
            selected.appendleft(turn)
            budget -= turn.character_count
        messages = [ChatMessage("system", self._system_prompt)]
        for turn in selected:
            messages.extend(
                (ChatMessage("user", turn.user), ChatMessage("assistant", turn.assistant))
            )
        messages.append(ChatMessage("user", normalized_user))
        return tuple(messages)

    def commit(self, user_text: str, assistant_text: str) -> None:
        user = user_text.strip()[: self._max_user_characters]
        assistant = assistant_text.strip()
        if not user or not assistant:
            raise ValueError("conversation turns cannot be blank")
        turn = _ConversationTurn(user, assistant)
        if turn.character_count > self._max_characters:
            assistant_budget = max(1, self._max_characters - len(user))
            turn = _ConversationTurn(user, assistant[:assistant_budget])
        self._turns.append(turn)
        self._character_count += turn.character_count
        while len(self._turns) > self._max_turns or self._character_count > self._max_characters:
            removed = self._turns.popleft()
            self._character_count -= removed.character_count


class SpeechTextSegmenter:
    def __init__(
        self,
        *,
        min_segment_characters: int = 16,
        max_segment_characters: int = 160,
        max_output_characters: int = 2_000,
    ) -> None:
        if min_segment_characters <= 0:
            raise ValueError("min_segment_characters must be positive")
        if max_segment_characters < min_segment_characters:
            raise ValueError("max_segment_characters must not be smaller than the minimum")
        if max_output_characters < max_segment_characters:
            raise ValueError("max_output_characters must fit at least one maximum segment")
        self._minimum = min_segment_characters
        self._maximum = max_segment_characters
        self._output_limit = max_output_characters
        self._buffer = ""
        self._accepted_characters = 0

    @property
    def output_limit_reached(self) -> bool:
        return self._accepted_characters >= self._output_limit

    def push(self, text: str) -> tuple[str, ...]:
        remaining = self._output_limit - self._accepted_characters
        accepted = text[:remaining]
        self._accepted_characters += len(accepted)
        self._buffer += accepted
        segments: list[str] = []
        while segment := self._next_segment():
            segments.append(segment)
        return tuple(segments)

    def flush(self) -> tuple[str, ...]:
        segment = self._buffer.strip()
        self._buffer = ""
        return (segment,) if segment else ()

    def _next_segment(self) -> str | None:
        if len(self._buffer) < self._minimum:
            return None
        sentence_boundary = _sentence_boundary(self._buffer, self._minimum)
        if sentence_boundary is not None:
            return self._take(sentence_boundary)
        if len(self._buffer) < self._maximum:
            return None
        whitespace = self._buffer.rfind(" ", self._minimum, self._maximum + 1)
        boundary = whitespace if whitespace >= self._minimum else self._maximum
        return self._take(boundary)

    def _take(self, boundary: int) -> str:
        segment = self._buffer[:boundary].strip()
        self._buffer = self._buffer[boundary:].lstrip()
        return segment


def _sentence_boundary(text: str, minimum: int) -> int | None:
    for index in range(minimum - 1, len(text)):
        if text[index] in ".!?…\n":
            return index + 1
    return None


__all__ = (
    "DEFAULT_SYSTEM_PROMPT",
    "ChatMessage",
    "ConversationHistory",
    "InferenceClient",
    "LlamaServerInference",
    "SpeechTextSegmenter",
)
