from voicepatch.contracts import JournalRecord, PlaybackLedgerRecord, SessionId

from .scenarios import AsyncOperationScenario, ensure_open, run_scenario


class InMemoryLedgerStore:
    def __init__(
        self,
        *,
        append: AsyncOperationScenario | None = None,
        flush: AsyncOperationScenario | None = None,
        close: AsyncOperationScenario | None = None,
    ) -> None:
        self._append_scenario = append
        self._flush_scenario = flush
        self._close_scenario = close
        self.records: list[PlaybackLedgerRecord] = []
        self.flushed_sessions: list[SessionId] = []
        self.close_count = 0
        self.closed = False

    async def append(self, record: PlaybackLedgerRecord) -> None:
        ensure_open(self.closed, "ledger store")
        await run_scenario(self._append_scenario)
        self.records.append(record)

    async def flush(self, session_id: SessionId) -> None:
        ensure_open(self.closed, "ledger store")
        await run_scenario(self._flush_scenario)
        self.flushed_sessions.append(session_id)

    async def aclose(self) -> None:
        self.close_count += 1
        if self.closed:
            return
        await run_scenario(self._close_scenario)
        self.closed = True


class RecordingEventJournal:
    def __init__(
        self,
        *,
        append: AsyncOperationScenario | None = None,
        flush: AsyncOperationScenario | None = None,
        close: AsyncOperationScenario | None = None,
    ) -> None:
        self._append_scenario = append
        self._flush_scenario = flush
        self._close_scenario = close
        self.records: list[JournalRecord] = []
        self.flushed_sessions: list[SessionId] = []
        self.close_count = 0
        self.closed = False

    async def append(self, event: JournalRecord) -> None:
        ensure_open(self.closed, "event journal")
        await run_scenario(self._append_scenario)
        self.records.append(event)

    async def flush(self, session_id: SessionId) -> None:
        ensure_open(self.closed, "event journal")
        await run_scenario(self._flush_scenario)
        self.flushed_sessions.append(session_id)

    async def aclose(self) -> None:
        self.close_count += 1
        if self.closed:
            return
        await run_scenario(self._close_scenario)
        self.closed = True


class NoOpEventJournal:
    def __init__(self) -> None:
        self.close_count = 0
        self.closed = False

    async def append(self, event: JournalRecord) -> None:
        ensure_open(self.closed, "event journal")

    async def flush(self, session_id: SessionId) -> None:
        ensure_open(self.closed, "event journal")

    async def aclose(self) -> None:
        self.close_count += 1
        self.closed = True


__all__ = (
    "InMemoryLedgerStore",
    "NoOpEventJournal",
    "RecordingEventJournal",
)
