# PostgreSQL session metadata

Run the versioned migration with PostgreSQL's own client before deploying
a database-backed writer. Use a migration role that can create and own the
`voicepatch` schema. The commands below use the standard PostgreSQL client
connection settings (`PGHOST`, `PGPORT`, `PGDATABASE`, and `PGUSER`).

```sh
psql -X -f db/postgres/migrate.sql
```

Migrations apply in a transaction under a migration lock. A successful
migration is recorded in `voicepatch.schema_migrations`. Run the same command
again to apply any pending versions. To verify the schema, use an empty test
database, run the migration twice, then run:

```sh
psql -X -f tests/postgres/schema.sql
```

The smoke writes and reads a synthetic session, retries writes, checks deletion
by session ID, and rolls the fixture data back. Sequence gaps are expected.

| Source | Stored metadata |
| --- | --- |
| Session identity | `session_id` and database time of the first persisted record. The start and terminal outcome are available as journal events when those events were persisted. |
| `PlaybackLedgerRecord` | Session, turn, generation and segment IDs, segment index, stage, monotonic timestamp, sample counts and playback accuracy. |
| `BackendEvent` | Event ID, type, monotonic timestamp and available utterance, turn, generation or segment IDs, outcome and error code. |
| `BackendCommand` | Message ID, command type and applicable turn, generation and segment IDs. Commands have no runtime timestamp. |
| `CommandResult` | Command message ID, resolution timestamp, status and error code. |

The projection excludes transcripts, speech segment content, audio, free-text
error details, authentication data and untrusted metadata. `first_persisted_at`
is database time. Runtime nanosecond timestamps retain their monotonic clock
domain. To read a session timeline, filter both tables by `session_id` and
order their combined rows by `position`. This is persistence order within a
session, so a writer must preserve per-session order across both ports. It is
neither a gap-free counter nor a cross-process event clock.

Writers insert the session row before its metadata rows. Journal retries use
`(session_id, record_kind, record_id)`, which keeps a command and its result
distinct even when they share a message ID. A ledger append receives a new
`entry_id` before its first write attempt. Its retries reuse that ID; distinct
appends can have identical timestamps, stage and sample counts.

This migration is an explicit deployment step. Running it adds no Python
dependency; the runtime writer and its database credentials are configured
separately. There is no scheduled deletion.
