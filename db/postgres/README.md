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
dependency. There is no scheduled deletion.

## Runtime persistence

Install the `postgres` extra in the host that runs VoicePatch. The standalone
example reads `VOICEPATCH_POSTGRES_DSN` and `VOICEPATCH_PERSISTENCE_MODE` from
the host environment. It uses `best_effort` when a DSN is supplied and `off`
otherwise.

| Mode | Behavior |
| --- | --- |
| `off` | Keeps the local stores and opens no database connection. |
| `best_effort` | Admits sessions independently of the database. Queue overflow and failed writes are reported while the session continues. |
| `required` | Confirms a session row before admission. A failed or dropped write fails its active session. Successful session closure waits for durable writes. |

`PostgresPersistence` implements both journal and ledger ports with one FIFO
worker. Pass the same store for both so their writes have a stable order.
`append` enqueues projected metadata without awaiting database I/O. `flush`
waits for writes already enqueued for the session. A transaction retries
transient failures using the same record IDs. A failed batch is not partly
committed. A timed-out confirmation is reported as unconfirmed even if a
server commit completes after the caller times out.

The default bounds are 1,024 queued writes, 64 writes per in-flight batch, one
pooled connection, a 500 ms budget per attempt, and one retry. Flush waits up
to 1,500 ms. Close gives the queue up to half of its 2,000 ms budget and uses
the remaining time for pool teardown. Set alternate bounds with
`PostgresPersistenceConfig` at composition. In required mode pass the writer
as `StandaloneDependencies.persistence_admission`. Pass the writer as a managed
resource to `create_standalone_process(..., resources=(writer,))` to include
startup and close in the supervisor lifecycle. The local example uses this
path. On SIGTERM, session flush and shared writer shutdown use the same
process deadline, which can cut the writer's local timeout short.

The local example and operations overlay also accept the following overrides
as environment variables.

| Variable | Default |
| --- | ---: |
| `VOICEPATCH_POSTGRES_QUEUE_CAPACITY` | 1,024 |
| `VOICEPATCH_POSTGRES_BATCH_SIZE` | 64 |
| `VOICEPATCH_POSTGRES_WRITE_TIMEOUT_MS` | 500 |
| `VOICEPATCH_POSTGRES_RETRY_LIMIT` | 1 |
| `VOICEPATCH_POSTGRES_FLUSH_TIMEOUT_MS` | 1,500 |
| `VOICEPATCH_POSTGRES_CLOSE_TIMEOUT_MS` | 2,000 |

Keep the flush budget above the expected queue wait and retry time if the
session must confirm a write. A shorter flush budget can expire while the
writer is still working.

For the opt-in Python integration smoke, migrate a dedicated test database
and set `VOICEPATCH_TEST_POSTGRES_DSN`, then run:

```sh
uv run --extra postgres pytest tests/integration/test_postgres_persistence.py
```
