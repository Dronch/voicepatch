import os
from importlib import import_module
from uuid import uuid4

import pytest

from voicepatch.adapters.persistence.postgres import PersistenceMode, PostgresPersistence
from voicepatch.contracts import (
    ContentFormat,
    EventId,
    GenerationId,
    PlaybackLedgerRecord,
    PlaybackStage,
    SegmentId,
    SessionId,
    SpeechSegment,
    TurnId,
    UserUtteranceCommittedEvent,
    UtteranceId,
)
from voicepatch.runtime.timing import SystemClock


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
