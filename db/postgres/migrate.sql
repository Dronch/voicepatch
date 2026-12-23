\set ON_ERROR_STOP on

BEGIN;
SET LOCAL lock_timeout = '10s';
SET LOCAL statement_timeout = '30s';
SELECT pg_catalog.pg_advisory_xact_lock(804817, 1);

CREATE SCHEMA IF NOT EXISTS voicepatch;

CREATE TABLE IF NOT EXISTS voicepatch.schema_migrations (
    version integer PRIMARY KEY CHECK (version > 0),
    applied_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

SELECT NOT EXISTS (
    SELECT 1 FROM voicepatch.schema_migrations WHERE version = 1
) AS apply_001 \gset
\if :apply_001
    \ir migrations/001_initial.sql
    INSERT INTO voicepatch.schema_migrations (version) VALUES (1);
\endif

COMMIT;
