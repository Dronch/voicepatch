import asyncio
import os
import socket
from importlib import import_module
from uuid import uuid4

import pytest

from voicepatch.adapters.persistence.postgres import (
    PersistenceMode,
    PostgresPersistence,
    PostgresPersistenceConfig,
)
from voicepatch.contracts import (
    ContentFormat,
    EventId,
    GenerationId,
    PlaybackLedgerRecord,
    PlaybackStage,
    SegmentId,
    SessionId,
    SessionStartedEvent,
    SpeechSegment,
    TurnId,
    UserUtteranceCommittedEvent,
    UtteranceId,
)
from voicepatch.ports import PersistenceUnavailable
from voicepatch.runtime.timing import SystemClock
from voicepatch.testing import TelemetryRecorder


@pytest.mark.asyncio
async def test_postgres_flush_persists_ordered_metadata_without_content() -> None:
    dsn = os.getenv("VOICEPATCH_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("set VOICEPATCH_TEST_POSTGRES_DSN for a migrated test database")
    driver = import_module("psycopg")
    session_id = SessionId(uuid4())
    store = PostgresPersistence(dsn, PersistenceMode.REQUIRED, SystemClock())
    event = UserUtteranceCommittedEvent(
        event_id=EventId(uuid4()),
        session_id=session_id,
        occurred_at_ns=100,
        utterance_id=UtteranceId(uuid4()),
        text="transcript fixture",
        final_revision=0,
        speech_started_at_ns=50,
        speech_ended_at_ns=90,
    )
    ledger = PlaybackLedgerRecord(
        session_id=session_id,
        turn_id=TurnId(uuid4()),
        generation_id=GenerationId(uuid4()),
        segment=SpeechSegment(
            segment_id=SegmentId(uuid4()),
            index=0,
            content="segment fixture",
            format=ContentFormat.PLAIN_TEXT,
        ),
        stage=PlaybackStage.SENT,
        recorded_at_ns=100,
        audio_sample_count=480,
        sent_sample_count=480,
    )
    try:
        await store.start()
        lease = await store.reserve(session_id)
        try:
            await store.append(event)
            await store.append(ledger)
            await store.append(event)
            await store.flush(session_id)
        finally:
            lease.release()
        async with await driver.AsyncConnection.connect(dsn) as connection:
            rows = await connection.execute(
                """
                SELECT metadata FROM (
                    SELECT position, to_jsonb(j) AS metadata FROM voicepatch.event_journal j
                    WHERE session_id = %s
                    UNION ALL
                    SELECT position, to_jsonb(p) AS metadata FROM voicepatch.playback_ledger p
                    WHERE session_id = %s
                ) AS timeline ORDER BY position
                """,
                (session_id, session_id),
            )
            result = [row[0] for row in await rows.fetchall()]

        assert len(result) == 2
        assert result[0]["record_id"] == str(event.event_id)
        assert result[0]["utterance_id"] == str(event.utterance_id)
        assert result[1]["segment_id"] == str(ledger.segment.segment_id)
        assert result[1]["sent_sample_count"] == 480
        assert "text" not in result[0]
        assert "content" not in result[1]
    finally:
        await store.aclose()
        async with await driver.AsyncConnection.connect(dsn) as connection:
            await connection.execute(
                "DELETE FROM voicepatch.sessions WHERE session_id = %s", (session_id,)
            )


@pytest.mark.asyncio
async def test_locked_postgres_write_expires_and_another_session_can_persist() -> None:
    dsn = os.getenv("VOICEPATCH_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("set VOICEPATCH_TEST_POSTGRES_DSN for a migrated test database")
    driver = import_module("psycopg")
    stalled_id = SessionId(uuid4())
    recovered_id = SessionId(uuid4())
    telemetry = TelemetryRecorder()
    store = PostgresPersistence(
        dsn,
        PersistenceMode.REQUIRED,
        SystemClock(),
        config=PostgresPersistenceConfig(write_timeout_ms=250),
        telemetry=telemetry,
    )
    stalled_event = SessionStartedEvent(
        session_id=stalled_id, event_id=EventId(uuid4()), occurred_at_ns=0
    )
    recovered_event = SessionStartedEvent(
        session_id=recovered_id, event_id=EventId(uuid4()), occurred_at_ns=0
    )

    async with (
        await driver.AsyncConnection.connect(dsn, autocommit=True) as connection,
        asyncio.timeout(6),
    ):
        try:
            await store.start()
            lease = await store.reserve(stalled_id)
            try:
                async with connection.transaction():
                    await connection.execute(
                        "LOCK TABLE voicepatch.event_journal IN ACCESS EXCLUSIVE MODE"
                    )
                    await store.append(stalled_event)
                    with pytest.raises(PersistenceUnavailable):
                        await store.flush(stalled_id)
                    await lease.wait_failed()
            finally:
                lease.release()
            recovered = await store.reserve(recovered_id)
            try:
                await store.append(recovered_event)
                await store.flush(recovered_id)
            finally:
                recovered.release()
            cursor = await connection.execute(
                "SELECT session_id FROM voicepatch.event_journal WHERE session_id IN (%s, %s)",
                (stalled_id, recovered_id),
            )
            sessions = await cursor.fetchall()
        finally:
            await store.aclose()
            await connection.execute(
                "DELETE FROM voicepatch.sessions WHERE session_id IN (%s, %s)",
                (stalled_id, recovered_id),
            )

    assert sessions == [(recovered_id,)]
    assert any(log.event == "persistence.write_lost" for log in telemetry.logs)
    assert not any(task.get_name() == "voicepatch:postgres" for task in asyncio.all_tasks())


@pytest.mark.asyncio
async def test_unreachable_postgres_refuses_required_admission_after_bounded_retry() -> None:
    pytest.importorskip("psycopg_pool")
    telemetry = TelemetryRecorder()
    with socket.socket() as endpoint:
        endpoint.bind(("127.0.0.1", 0))
        store = PostgresPersistence(
            f"host=127.0.0.1 port={endpoint.getsockname()[1]} dbname=voicepatch",
            PersistenceMode.REQUIRED,
            SystemClock(),
            config=PostgresPersistenceConfig(write_timeout_ms=100),
            telemetry=telemetry,
        )

        async with asyncio.timeout(4):
            try:
                await store.start()
                with pytest.raises(PersistenceUnavailable):
                    await store.reserve(SessionId(uuid4()))
            finally:
                await store.aclose()

    assert [
        metric.value
        for metric in telemetry.metrics
        if metric.name == "voicepatch_persistence_retries_total"
    ] == [1]
    assert [
        dict(metric.attributes)["reason"]
        for metric in telemetry.metrics
        if metric.name == "voicepatch_persistence_writes_lost_total"
    ] == ["database_unavailable"]
    assert not any(task.get_name() == "voicepatch:postgres" for task in asyncio.all_tasks())
