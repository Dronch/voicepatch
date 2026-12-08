from typing import Protocol

from voicepatch.contracts import SessionId


class LedgerStore[RecordT](Protocol):
    async def append(self, record: RecordT) -> None: ...

    async def flush(self, session_id: SessionId) -> None: ...

    async def aclose(self) -> None: ...


class EventJournal[EventT](Protocol):
    async def append(self, event: EventT) -> None: ...

    async def flush(self, session_id: SessionId) -> None: ...

    async def aclose(self) -> None: ...


__all__ = ("EventJournal", "LedgerStore")
