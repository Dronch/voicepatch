from collections.abc import AsyncIterator
from typing import Protocol

from voicepatch.contracts import (
    CapabilityMap,
    NegotiatedCapabilities,
    SessionContext,
)


class BackendSession[EventT, CommandT](Protocol):
    async def send_event(self, event: EventT) -> None: ...

    def commands(self) -> AsyncIterator[CommandT]: ...

    async def aclose(self) -> None: ...


class BackendProvider[EventT, CommandT](Protocol):
    @property
    def capabilities(self) -> CapabilityMap: ...

    async def open_session(
        self,
        context: SessionContext,
        capabilities: NegotiatedCapabilities,
    ) -> BackendSession[EventT, CommandT]: ...


__all__ = ("BackendProvider", "BackendSession")
