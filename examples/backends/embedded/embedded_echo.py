import asyncio
from collections.abc import AsyncIterator
from uuid import uuid4

from voicepatch.contracts import (
    BackendCommand,
    BackendEvent,
    CapabilityMap,
    CommandResult,
    CommandStatus,
    ContentFormat,
    GenerationFinishCommand,
    GenerationId,
    GenerationSegmentCommand,
    GenerationStartCommand,
    MessageId,
    NegotiatedCapabilities,
    SegmentId,
    SessionContext,
    SpeechSegment,
    TurnId,
    UserUtteranceCommittedEvent,
)


class EchoBackendProvider:
    @property
    def capabilities(self) -> CapabilityMap:
        return {"output.content.plain_text": True}

    async def open_session(
        self,
        context: SessionContext,
        capabilities: NegotiatedCapabilities,
    ) -> "EchoBackendSession":
        del capabilities
        return EchoBackendSession(context)


class EchoBackendSession:
    def __init__(self, context: SessionContext) -> None:
        self._context = context
        self._commands: asyncio.Queue[BackendCommand | None] = asyncio.Queue(8)
        self._closed = False
        self.rejected_results: list[CommandResult] = []

    async def send_event(self, event: BackendEvent) -> None:
        self._ensure_open()
        if isinstance(event, UserUtteranceCommittedEvent):
            for command in self._response_commands(event):
                await self._commands.put(command)

    async def send_result(self, result: CommandResult) -> None:
        self._ensure_open()
        if result.status is CommandStatus.REJECTED:
            self.rejected_results.append(result)

    def commands(self) -> AsyncIterator[BackendCommand]:
        return self._iterate_commands()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._commands.put(None)

    async def _iterate_commands(self) -> AsyncIterator[BackendCommand]:
        while True:
            command = await self._commands.get()
            if command is None:
                return
            yield command

    def _response_commands(
        self,
        event: UserUtteranceCommittedEvent,
    ) -> tuple[
        GenerationStartCommand,
        GenerationSegmentCommand,
        GenerationFinishCommand,
    ]:
        turn_id = TurnId(uuid4())
        generation_id = GenerationId(uuid4())
        return (
            GenerationStartCommand(
                message_id=MessageId(uuid4()),
                session_id=self._context.session_id,
                turn_id=turn_id,
                generation_id=generation_id,
            ),
            GenerationSegmentCommand(
                message_id=MessageId(uuid4()),
                session_id=self._context.session_id,
                turn_id=turn_id,
                generation_id=generation_id,
                segment=SpeechSegment(
                    segment_id=SegmentId(uuid4()),
                    index=0,
                    content=event.text,
                    format=ContentFormat.PLAIN_TEXT,
                    language=event.language,
                ),
            ),
            GenerationFinishCommand(
                message_id=MessageId(uuid4()),
                session_id=self._context.session_id,
                turn_id=turn_id,
                generation_id=generation_id,
            ),
        )

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("embedded backend session is closed")


__all__ = ("EchoBackendProvider", "EchoBackendSession")
