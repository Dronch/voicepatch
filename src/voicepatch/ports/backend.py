from collections.abc import AsyncIterator
from typing import Protocol

from voicepatch.contracts import (
    BackendCommand,
    BackendEvent,
    CapabilityMap,
    CommandResult,
    NegotiatedCapabilities,
    SessionContext,
)


class BackendSession(Protocol):
    async def send_event(self, event: BackendEvent) -> None: ...

    async def send_result(self, result: CommandResult) -> None: ...

    def commands(self) -> AsyncIterator[BackendCommand]: ...

    async def aclose(self) -> None: ...


class BackendProvider(Protocol):
    @property
    def capabilities(self) -> CapabilityMap: ...

    async def open_session(
        self,
        context: SessionContext,
        capabilities: NegotiatedCapabilities,
    ) -> BackendSession: ...


class BackendConnection(BackendProvider, Protocol):
    async def aclose(self) -> None: ...


__all__ = ("BackendConnection", "BackendProvider", "BackendSession")
