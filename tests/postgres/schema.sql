\set ON_ERROR_STOP on

BEGIN;

INSERT INTO voicepatch.sessions (session_id)
VALUES ('00000000-0000-0000-0000-000000000001');

INSERT INTO voicepatch.event_journal (
    session_id, record_kind, record_id, record_type, runtime_at_ns
) VALUES (
    '00000000-0000-0000-0000-000000000001', 'event',
    '00000000-0000-0000-0000-000000000002', 'session.started', 100
);
INSERT INTO voicepatch.event_journal (
    session_id, record_kind, record_id, record_type, generation_id
) VALUES (
    '00000000-0000-0000-0000-000000000001', 'command',
    '00000000-0000-0000-0000-000000000003', 'generation.start',
    '00000000-0000-0000-0000-000000000004'
);
INSERT INTO voicepatch.event_journal (
    session_id, record_kind, record_id, record_type, runtime_at_ns, status
) VALUES (
    '00000000-0000-0000-0000-000000000001', 'result',
    '00000000-0000-0000-0000-000000000003', 'command.result', 100, 'accepted'
) ON CONFLICT (session_id, record_kind, record_id) DO NOTHING;
INSERT INTO voicepatch.event_journal (
    session_id, record_kind, record_id, record_type, runtime_at_ns, status
) VALUES (
    '00000000-0000-0000-0000-000000000001', 'result',
    '00000000-0000-0000-0000-000000000003', 'command.result', 100, 'accepted'
) ON CONFLICT (session_id, record_kind, record_id) DO NOTHING;

INSERT INTO voicepatch.playback_ledger (
    session_id, entry_id, turn_id, generation_id, segment_id, segment_index,
    stage, recorded_at_ns, audio_sample_count, sent_sample_count, played_sample_count, accuracy
)
SELECT '00000000-0000-0000-0000-000000000001',
       '00000000-0000-0000-0000-000000000005',
       '00000000-0000-0000-0000-000000000006',
       '00000000-0000-0000-0000-000000000004',
       '00000000-0000-0000-0000-000000000007',
       0, 'estimated_played', 100, 480, 480, 480, 'estimated_playhead'
FROM generate_series(1, 2)
ON CONFLICT (session_id, entry_id) DO NOTHING;

INSERT INTO voicepatch.event_journal (
    session_id, record_kind, record_id, record_type, runtime_at_ns, outcome
) VALUES (
    '00000000-0000-0000-0000-000000000001', 'event',
    '00000000-0000-0000-0000-000000000008', 'session.closed', 100, 'completed'
);

DO $$
DECLARE
    timeline text[];
    test_session constant uuid := '00000000-0000-0000-0000-000000000001';
BEGIN
    SELECT array_agg(entry_type ORDER BY position) INTO timeline
    FROM (
        SELECT position, record_type AS entry_type FROM voicepatch.event_journal
        WHERE session_id = test_session
        UNION ALL
        SELECT position, stage AS entry_type FROM voicepatch.playback_ledger
        WHERE session_id = test_session
    ) AS records;

    IF timeline IS DISTINCT FROM ARRAY[
        'session.started', 'generation.start', 'command.result', 'estimated_played', 'session.closed'
    ] THEN
        RAISE EXCEPTION 'Unexpected timeline: %', timeline;
    END IF;

    DELETE FROM voicepatch.sessions WHERE session_id = test_session;
    IF EXISTS (SELECT 1 FROM voicepatch.event_journal WHERE session_id = test_session)
        OR EXISTS (SELECT 1 FROM voicepatch.playback_ledger WHERE session_id = test_session)
    THEN
        RAISE EXCEPTION 'Session deletion did not remove dependent metadata';
    END IF;
END
$$;

ROLLBACK;
