from typing import Protocol

from voicepatch.contracts import JournalRecord, PlaybackLedgerRecord, SessionId


class PersistenceUnavailable(RuntimeError):
    pass


class PersistenceLease(Protocol):
    async def wait_failed(self) -> None: ...

    def release(self) -> None: ...


class PersistenceAdmission(Protocol):
    async def reserve(self, session_id: SessionId) -> PersistenceLease: ...


class LedgerStore(Protocol):
    async def append(self, record: PlaybackLedgerRecord) -> None: ...

    async def flush(self, session_id: SessionId) -> None: ...

    async def aclose(self) -> None: ...


class EventJournal(Protocol):
    async def append(self, event: JournalRecord) -> None: ...

    async def flush(self, session_id: SessionId) -> None: ...

    async def aclose(self) -> None: ...


__all__ = (
    "EventJournal",
    "LedgerStore",
    "PersistenceAdmission",
    "PersistenceLease",
    "PersistenceUnavailable",
)
