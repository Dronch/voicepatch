from collections.abc import AsyncIterator
from typing import Protocol

from voicepatch.contracts import AudioFrame, CapabilityMap, SessionContext


class TTSGeneration(Protocol):
    def audio(self) -> AsyncIterator[AudioFrame]: ...

    async def cancel(self) -> None: ...

    async def aclose(self) -> None: ...


class TTSSession[RequestT](Protocol):
    async def start_generation(
        self,
        request: RequestT,
    ) -> TTSGeneration: ...

    async def aclose(self) -> None: ...


class TTSProvider[RequestT](Protocol):
    @property
    def capabilities(self) -> CapabilityMap: ...

    async def open_session(
        self,
        context: SessionContext,
    ) -> TTSSession[RequestT]: ...


__all__ = ("TTSGeneration", "TTSProvider", "TTSSession")
