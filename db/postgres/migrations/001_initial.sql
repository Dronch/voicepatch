CREATE TABLE voicepatch.sessions (
    session_id uuid PRIMARY KEY,
    first_persisted_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE SEQUENCE voicepatch.record_position AS bigint;

CREATE TABLE voicepatch.playback_ledger (
    session_id uuid NOT NULL REFERENCES voicepatch.sessions ON DELETE CASCADE,
    position bigint NOT NULL DEFAULT nextval('voicepatch.record_position'::regclass),
    entry_id uuid NOT NULL,
    turn_id uuid NOT NULL,
    generation_id uuid NOT NULL,
    segment_id uuid NOT NULL,
    segment_index bigint NOT NULL CHECK (segment_index >= 0),
    stage text NOT NULL CHECK (stage IN ('generated', 'synthesized', 'queued', 'sent', 'estimated_played')),
    recorded_at_ns bigint NOT NULL CHECK (recorded_at_ns >= 0),
    audio_sample_count bigint CHECK (audio_sample_count >= 0),
    sent_sample_count bigint NOT NULL CHECK (sent_sample_count >= 0),
    played_sample_count bigint NOT NULL CHECK (played_sample_count BETWEEN 0 AND sent_sample_count),
    accuracy text NOT NULL CHECK (accuracy IN ('exact_transport_ack', 'estimated_playhead', 'segment_boundary', 'unknown')),
    PRIMARY KEY (session_id, position),
    UNIQUE (session_id, entry_id),
    CHECK (audio_sample_count IS NULL OR sent_sample_count <= audio_sample_count)
);

CREATE TABLE voicepatch.event_journal (
    session_id uuid NOT NULL REFERENCES voicepatch.sessions ON DELETE CASCADE,
    position bigint NOT NULL DEFAULT nextval('voicepatch.record_position'::regclass),
    record_kind text NOT NULL,
    record_id uuid NOT NULL,
    record_type text NOT NULL,
    runtime_at_ns bigint CHECK (runtime_at_ns >= 0),
    utterance_id uuid,
    turn_id uuid,
    generation_id uuid,
    segment_id uuid,
    status text CHECK (status IN ('accepted', 'rejected')),
    outcome text CHECK (outcome IN ('completed', 'cancelled', 'failed', 'replaced', 'interrupted')),
    error_code text CHECK (error_code IN (
        'invalid_argument', 'protocol_error', 'unsupported_capability', 'unauthenticated',
        'permission_denied', 'not_found', 'conflict', 'failed_precondition', 'resource_exhausted',
        'deadline_exceeded', 'unavailable', 'cancelled', 'internal'
    )),
    PRIMARY KEY (session_id, position),
    UNIQUE (session_id, record_kind, record_id),
    CHECK (
        (record_kind = 'event' AND runtime_at_ns IS NOT NULL AND status IS NULL AND record_type IN (
            'session.started', 'session.closed', 'user.speech.started', 'user.speech.paused',
            'user.speech.resumed', 'user.transcript.partial', 'user.utterance.committed',
            'generation.outcome', 'playback.outcome'
        ))
        OR (record_kind = 'command' AND runtime_at_ns IS NULL AND status IS NULL AND record_type IN (
            'generation.start', 'generation.segment', 'generation.finish', 'generation.cancel'
        ))
        OR (record_kind = 'result' AND runtime_at_ns IS NOT NULL AND status IS NOT NULL
            AND record_type = 'command.result')
    )
);
