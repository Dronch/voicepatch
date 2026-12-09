from typing import Protocol

from voicepatch.contracts import JournalRecord, PlaybackLedgerRecord, SessionId


class LedgerStore(Protocol):
    async def append(self, record: PlaybackLedgerRecord) -> None: ...

    async def flush(self, session_id: SessionId) -> None: ...

    async def aclose(self) -> None: ...


class EventJournal(Protocol):
    async def append(self, event: JournalRecord) -> None: ...

    async def flush(self, session_id: SessionId) -> None: ...

    async def aclose(self) -> None: ...


__all__ = ("EventJournal", "LedgerStore")
