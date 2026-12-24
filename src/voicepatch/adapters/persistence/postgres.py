import asyncio
import contextlib
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from enum import StrEnum
from importlib import import_module
from typing import Protocol, Self, cast
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from voicepatch.contracts import (
    CommandResult,
    GenerationCancelCommand,
    GenerationFinishCommand,
    GenerationSegmentCommand,
    GenerationStartCommand,
    JournalRecord,
    PlaybackLedgerRecord,
    SessionId,
)
from voicepatch.observability import NO_OP_TELEMETRY, TelemetryEmitter
from voicepatch.ports import (
    Clock,
    LogLevel,
    MetricKind,
    PersistenceLease,
    PersistenceUnavailable,
    Telemetry,
)

_INSERT_SESSION = """
INSERT INTO voicepatch.sessions (session_id) VALUES (%s)
ON CONFLICT (session_id) DO NOTHING
"""
_INSERT_LEDGER = """
INSERT INTO voicepatch.playback_ledger (
    session_id, entry_id, turn_id, generation_id, segment_id, segment_index, stage,
    recorded_at_ns, audio_sample_count, sent_sample_count, played_sample_count, accuracy
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (session_id, entry_id) DO NOTHING
"""
_INSERT_JOURNAL = """
INSERT INTO voicepatch.event_journal (
    session_id, record_kind, record_id, record_type, runtime_at_ns, utterance_id,
    turn_id, generation_id, segment_id, status, outcome, error_code
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (session_id, record_kind, record_id) DO NOTHING
"""


class PersistenceMode(StrEnum):
    OFF = "off"
    BEST_EFFORT = "best_effort"
    REQUIRED = "required"


class PostgresPersistenceConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    queue_capacity: int = Field(default=1_024, gt=0)
    batch_size: int = Field(default=64, gt=0)
    write_timeout_ms: int = Field(default=500, gt=0)
    retry_limit: int = Field(default=1, ge=0)
    flush_timeout_ms: int = Field(default=1_500, gt=0)
    close_timeout_ms: int = Field(default=2_000, gt=0)

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> Self:
        names = {field: f"VOICEPATCH_POSTGRES_{field.upper()}" for field in cls.model_fields}
        return cls.model_validate(
            {field: environ[name] for field, name in names.items() if name in environ}
        )


class _Connection(Protocol):
    def pipeline(self) -> AbstractAsyncContextManager[object]: ...

    async def execute(self, query: str, params: Sequence[object]) -> object: ...


class _Pool(Protocol):
    async def open(self) -> None: ...

    async def close(self, seconds: float, /) -> None: ...

    def connection(self) -> AbstractAsyncContextManager[_Connection]: ...


@dataclass(frozen=True, slots=True)
class _Write:
    session_id: SessionId
    sql: str
    params: tuple[object, ...]


@dataclass(frozen=True, slots=True)
class _PendingWrite:
    write: _Write
    committed: asyncio.Future[bool]
    enqueued_at_ns: int


@dataclass(frozen=True, slots=True)
class _Lease:
    failed: asyncio.Event
    release: Callable[[], None]

    async def wait_failed(self) -> None:
        await self.failed.wait()


def _ledger_row(record: PlaybackLedgerRecord) -> _Write:
    return _Write(
        record.session_id,
        _INSERT_LEDGER,
        (
            record.session_id,
            uuid4(),
            record.turn_id,
            record.generation_id,
            record.segment.segment_id,
            record.segment.index,
            record.stage.value,
            record.recorded_at_ns,
            record.audio_sample_count,
            record.sent_sample_count,
            record.played_sample_count,
            record.accuracy.value,
        ),
    )


def _journal_row(record: JournalRecord) -> _Write:
    record_id: UUID
    timestamp: int | None
    match record:
        case CommandResult():
            kind, record_id, timestamp = "result", record.message_id, record.resolved_at_ns
        case (
            GenerationStartCommand()
            | GenerationSegmentCommand()
            | GenerationFinishCommand()
            | GenerationCancelCommand()
        ):
            kind, record_id, timestamp = "command", record.message_id, None
        case _:
            kind, record_id, timestamp = "event", record.event_id, record.occurred_at_ns
    error = getattr(record, "error", None)
    return _Write(
        record.session_id,
        _INSERT_JOURNAL,
        (
            record.session_id,
            kind,
            record_id,
            record.type,
            timestamp,
            getattr(record, "utterance_id", None),
            getattr(record, "turn_id", None),
            getattr(record, "generation_id", None),
            record.segment.segment_id
            if isinstance(record, GenerationSegmentCommand)
            else getattr(record, "played_segment_id", None),
            record.status.value if isinstance(record, CommandResult) else None,
            getattr(record, "outcome", None),
            error.code.value if error is not None else None,
        ),
    )


class PostgresPersistence:
    def __init__(
        self,
        dsn: str,
        mode: PersistenceMode,
        clock: Clock,
        *,
        config: PostgresPersistenceConfig | None = None,
        telemetry: Telemetry = NO_OP_TELEMETRY,
    ) -> None:
        if not dsn.strip() or mode is PersistenceMode.OFF:
            raise ValueError("postgres persistence requires a DSN and an enabled mode")
        self._dsn = dsn
        self._mode = mode
        self._config = config if config is not None else PostgresPersistenceConfig()
        self._clock = clock
        self._telemetry = TelemetryEmitter(telemetry, clock)
        self._queue: asyncio.Queue[_PendingWrite] = asyncio.Queue(self._config.queue_capacity)
        self._last_pending: dict[SessionId, asyncio.Future[bool]] = {}
        self._leases: dict[SessionId, _Lease] = {}
        self._pool: _Pool | None = None
        self._worker: asyncio.Task[None] | None = None
        self._retryable_error: tuple[type[Exception], ...] = (TimeoutError, OSError)
        self._closing = False

    async def start(self) -> None:
        if self._pool is not None or self._closing:
            raise RuntimeError("postgres persistence cannot be started again")
        pool = self._create_pool()
        self._pool = pool
        await pool.open()
        self._worker = asyncio.create_task(self._run_worker(pool), name="voicepatch:postgres")

    def _create_pool(self) -> _Pool:
        driver = import_module("psycopg")
        pools = import_module("psycopg_pool")
        self._retryable_error += (driver.OperationalError, pools.PoolTimeout)
        return cast(
            _Pool,
            pools.AsyncConnectionPool(
                self._dsn,
                min_size=0,
                max_size=1,
                max_waiting=1,
                num_workers=1,
                timeout=self._config.write_timeout_ms / 1_000,
                reconnect_timeout=self._config.write_timeout_ms / 1_000,
                open=False,
            ),
        )

    async def append(self, record: PlaybackLedgerRecord | JournalRecord) -> None:
        if self._mode is PersistenceMode.REQUIRED and record.session_id not in self._leases:
            raise PersistenceUnavailable("required persistence session has no reservation")
        row = (
            _ledger_row(record)
            if isinstance(record, PlaybackLedgerRecord)
            else _journal_row(record)
        )
        self._enqueue(row)

    async def reserve(self, session_id: SessionId) -> PersistenceLease:
        if self._mode is not PersistenceMode.REQUIRED or session_id in self._leases:
            raise RuntimeError("invalid persistence reservation")
        committed = self._enqueue(_Write(session_id, _INSERT_SESSION, (session_id,)))
        if (
            committed is None
            or not await self._wait_committed(committed, session_id)
            or self._closing
        ):
            raise PersistenceUnavailable("required persistence is unavailable")

        def release() -> None:
            self._leases.pop(session_id, None)

        lease = _Lease(asyncio.Event(), release)
        self._leases[session_id] = lease
        return lease

    async def flush(self, session_id: SessionId) -> None:
        committed = self._last_pending.get(session_id)
        if committed is not None:
            confirmed = await self._wait_committed(committed, session_id)
        else:
            confirmed = True
        lease = self._leases.get(session_id)
        if self._mode is PersistenceMode.REQUIRED and (
            not confirmed or (lease is not None and lease.failed.is_set())
        ):
            raise PersistenceUnavailable("required persistence did not flush")

    async def aclose(self) -> None:
        if self._closing:
            return
        self._closing = True
        timeout = self._config.close_timeout_ms / 1_000
        deadline = asyncio.get_running_loop().time() + timeout
        worker = self._worker
        try:
            if worker is not None:
                try:
                    async with asyncio.timeout(timeout / 2):
                        await self._queue.join()
                except TimeoutError:
                    self._telemetry.metric(
                        "voicepatch_persistence_close_timeouts_total", MetricKind.COUNTER, 1
                    )
        finally:
            if worker is not None and not worker.done():
                worker.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await worker
            while not self._queue.empty():
                self._complete((self._queue.get_nowait(),), "shutdown")
            for lease in self._leases.values():
                lease.failed.set()
            self._leases.clear()
            if self._pool is not None:
                await self._pool.close(max(0, deadline - asyncio.get_running_loop().time()))

    def _enqueue(self, write: _Write) -> asyncio.Future[bool] | None:
        if self._closing or self._worker is None or self._worker.done():
            self._report_loss((write.session_id,), "writer_unavailable")
            return None
        if self._queue.full():
            self._report_loss((write.session_id,), "queue_full")
            return None
        committed = asyncio.get_running_loop().create_future()
        self._queue.put_nowait(_PendingWrite(write, committed, self._clock.monotonic_ns()))
        self._last_pending[write.session_id] = committed
        self._record_depth()
        return committed

    async def _wait_committed(self, committed: asyncio.Future[bool], session_id: SessionId) -> bool:
        try:
            async with asyncio.timeout(self._config.flush_timeout_ms / 1_000):
                return await asyncio.shield(committed)
        except TimeoutError:
            lease = self._leases.get(session_id)
            if lease is not None:
                lease.failed.set()
            self._telemetry.metric(
                "voicepatch_persistence_flush_timeouts_total", MetricKind.COUNTER, 1
            )
            self._telemetry.log(
                "persistence.flush_timeout", LogLevel.WARNING, (("session_id", str(session_id)),)
            )
            return False

    async def _run_worker(self, pool: _Pool) -> None:
        while True:
            first = await self._queue.get()
            batch = [first]
            while len(batch) < self._config.batch_size and not self._queue.empty():
                batch.append(self._queue.get_nowait())
            self._record_depth()
            started_at_ns = self._clock.monotonic_ns()
            self._telemetry.metric(
                "voicepatch_persistence_queue_latency_ms",
                MetricKind.HISTOGRAM,
                (started_at_ns - first.enqueued_at_ns) / 1_000_000,
                unit="ms",
            )
            reason: str | None = "shutdown"
            try:
                reason = await self._persist_batch(pool, batch)
            finally:
                self._telemetry.metric(
                    "voicepatch_persistence_batch_duration_ms",
                    MetricKind.HISTOGRAM,
                    (self._clock.monotonic_ns() - started_at_ns) / 1_000_000,
                    unit="ms",
                    attributes=(("outcome", "confirmed" if reason is None else reason),),
                )
                self._complete(batch, reason)

    async def _persist_batch(self, pool: _Pool, batch: Sequence[_PendingWrite]) -> str | None:
        for attempt in range(self._config.retry_limit + 1):
            try:
                async with asyncio.timeout(self._config.write_timeout_ms / 1_000):
                    async with pool.connection() as connection, connection.pipeline():
                        await connection.execute(
                            "SELECT set_config('statement_timeout', %s, true)",
                            (str(self._config.write_timeout_ms),),
                        )
                        sessions: set[SessionId] = set()
                        for item in batch:
                            write = item.write
                            if write.session_id not in sessions and write.sql != _INSERT_SESSION:
                                await connection.execute(_INSERT_SESSION, (write.session_id,))
                            await connection.execute(write.sql, write.params)
                            sessions.add(write.session_id)
            except self._retryable_error:
                if attempt == self._config.retry_limit:
                    return "database_unavailable"
                self._telemetry.metric(
                    "voicepatch_persistence_retries_total", MetricKind.COUNTER, 1
                )
            except Exception:
                return "write_failed"
            else:
                return None
        return "database_unavailable"

    def _complete(self, batch: Sequence[_PendingWrite], reason: str | None) -> None:
        if reason is not None:
            self._report_loss(tuple(item.write.session_id for item in batch), reason)
        else:
            self._telemetry.metric(
                "voicepatch_persistence_writes_confirmed_total", MetricKind.COUNTER, len(batch)
            )
        for item in batch:
            item.committed.set_result(reason is None)
            if self._last_pending.get(item.write.session_id) is item.committed:
                del self._last_pending[item.write.session_id]
            self._queue.task_done()

    def _report_loss(self, sessions: Sequence[SessionId], reason: str) -> None:
        attributes = (("mode", self._mode.value), ("reason", reason))
        self._telemetry.metric(
            "voicepatch_persistence_writes_lost_total",
            MetricKind.COUNTER,
            len(sessions),
            attributes=attributes,
        )
        affected = set(sessions)
        session_attributes = (
            (("session_id", str(next(iter(affected)))),) if len(affected) == 1 else ()
        )
        self._telemetry.log(
            "persistence.write_lost", LogLevel.WARNING, attributes + session_attributes
        )
        for session_id in affected:
            lease = self._leases.get(session_id)
            if lease is not None:
                lease.failed.set()

    def _record_depth(self) -> None:
        self._telemetry.metric(
            "voicepatch_persistence_queue_depth", MetricKind.HISTOGRAM, self._queue.qsize()
        )


__all__ = ("PersistenceMode", "PostgresPersistence", "PostgresPersistenceConfig")
