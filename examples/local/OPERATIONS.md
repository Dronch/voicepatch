# Standalone operations runbook

The reference deployment runs one VoicePatch gateway, an external backend,
PostgreSQL 17, and an OpenTelemetry Collector. Use the fake speech profile for
these checks. It exercises sessions and persistence without model downloads.

## Start and verify

From the repository root, set `VOICEPATCH_POSTGRES_PASSWORD` to a test secret in
your environment or an untracked Compose environment file. Use a new project
name and free loopback ports for a rehearsal.

```sh
export COMPOSE_PROJECT_NAME=voicepatch-operations
export COMPOSE_FILE=examples/local/compose.yaml:examples/local/compose.operations.yaml
export VOICEPATCH_MEDIA_PORT=8180 VOICEPATCH_BROWSER_PORT=8181
docker compose up -d --build --wait --wait-timeout 60
docker compose ps -a
docker compose logs migrate
for probe in startupz livez readyz; do
  curl --fail --silent --show-error "http://127.0.0.1:${VOICEPATCH_MEDIA_PORT}/${probe}"
done
uv run --extra server python -m benchmarks.llm.media_smoke \
  --endpoint "ws://127.0.0.1:${VOICEPATCH_MEDIA_PORT}/v1/media"
```

Compose waits for PostgreSQL and the successful `migrate` job before starting
the gateway. `migrate` normally exits with code zero. The job runs the
[versioned migration](../../db/postgres/README.md) transactionally. To rerun it
against the configured database, use `docker compose run --rm --no-deps migrate`
while PostgreSQL is healthy. Schedule schema changes before starting the new
writer version. [Compose startup ordering](https://docs.docker.com/compose/how-tos/startup-order)

`startupz` becomes healthy after startup completes. `livez` stays healthy
while the process drains. `readyz` reflects gateway lifecycle and admission
gating at the listener. It can stay healthy through a database outage. The
session smoke checks the complete path, including required persistence.

## Drain and stop

Remove the gateway from new traffic at the ingress and then run
`docker compose stop voicepatch`. SIGTERM drops readiness and drains existing
sessions under the process deadline. The deadline covers session cancellation,
required persistence flush, resource shutdown, and listener shutdown. Keep the
Docker stop grace period above that deadline. Use `docker compose down` after
the gateway stops. The named database volume survives this command.

The reference deployment uses one gateway process. Keep a session's media and
backend connections on the same gateway, and route backend resume to the same
process. Postgres holds durable metadata. Active sessions and replay state live
in the gateway process, so replacing it ends those sessions.

## Backup and restore rehearsal

Run this against the test project. Use a fresh restore database name on each
rehearsal. In production, restore into an isolated PostgreSQL instance before
planning any cutover. Give only authorized operators access to the dump.

```sh
umask 077
backup_dir=$(mktemp -d)
restore_db=voicepatch_restore_check

docker compose exec -T postgres pg_dump -U voicepatch -d voicepatch \
  --format=custom > "$backup_dir/voicepatch.dump"
docker compose exec -T postgres createdb -U voicepatch "$restore_db"
docker compose exec -T postgres pg_restore -U voicepatch -d "$restore_db" \
  --single-transaction --exit-on-error < "$backup_dir/voicepatch.dump"
```

Use the session ID returned by the smoke and check that all three row counts
match between the source and restore for that closed session. Also compare the
migration versions. Restore only trusted archives. The database dump covers
this database's schema and data. Deployment credentials, cluster roles, and
exported telemetry have separate recovery procedures.
[PostgreSQL dump](https://www.postgresql.org/docs/17/app-pgdump.html)
[PostgreSQL restore](https://www.postgresql.org/docs/17/app-pgrestore.html)

```sh
session_id='<session-id-from-smoke>'
for database in voicepatch "$restore_db"; do
  docker compose exec -T postgres psql -X -U voicepatch -d "$database" \
    -v ON_ERROR_STOP=1 -v session_id="$session_id" <<'SQL'
SELECT current_database(), version FROM voicepatch.schema_migrations ORDER BY version;
SELECT
  (SELECT count(*) FROM voicepatch.sessions WHERE session_id = :'session_id'::uuid) AS sessions,
  (SELECT count(*) FROM voicepatch.event_journal WHERE session_id = :'session_id'::uuid) AS journal_rows,
  (SELECT count(*) FROM voicepatch.playback_ledger WHERE session_id = :'session_id'::uuid) AS ledger_rows;
SQL
done
```

## Diagnose degradation

| Symptom | Check | Action |
| --- | --- | --- |
| Gateway startup is blocked | `docker compose ps -a` and `docker compose logs migrate voicepatch` | Check DB connectivity and migration output, rerun the migration, then start the gateway. |
| Probes succeed but the session fails before `media.accepted` | Run the session smoke. Check `docker compose ps postgres` and look for `persistence.write_lost` in the Collector logs. | Restore DB availability, then run a fresh session smoke. Keep required persistence enabled during recovery. |
| Session connects but playback is late or uneven | Compare `voicepatch_commit_to_first_audio_ms`, `playback.buffer_underrun`, and gateway queue or provider errors. | Verify provider latency and transport cadence before changing queue sizes. |
| Collector receives no signals | Check the Collector listener, exporter endpoint, and `docker compose logs voicepatch otel-collector`. | Restore the exporter path and exercise a new session. Check telemetry separately from audio health. |

Rehearse the database failure only in the isolated test project. Run
`docker compose stop postgres`, then repeat the session smoke. The media
socket can close before delivering a structured rejection, even with close
code 1000. Confirm the failure in the Collector logs. Run
`docker compose up -d --wait postgres` and repeat the smoke with a new session
to verify recovery.

### Configuration and telemetry

| Setting | Reference value or behavior |
| --- | --- |
| `VOICEPATCH_POSTGRES_DSN`, `VOICEPATCH_PERSISTENCE_MODE` | The operations overlay uses `required` and PostgreSQL on the private network. `best_effort` keeps admitting sessions when persistence fails. `off` disables database persistence. |
| `VOICEPATCH_POSTGRES_*` writer timeouts and bounds | See the [PostgreSQL settings](../../db/postgres/README.md#runtime-persistence). |
| `VOICEPATCH_PROCESS_SHUTDOWN_TIMEOUT_MS`, `VOICEPATCH_SESSION_SHUTDOWN_TIMEOUT_MS`, `VOICEPATCH_DOCKER_STOP_GRACE_PERIOD` | 10,000 ms, 3,000 ms, and 12 s in the example. |
| `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_SERVICE_NAME` | OTLP/HTTP points to `http://otel-collector:4318` in the overlay. The service name defaults to `voicepatch`. Without an endpoint, the example skips SDK initialization. |
| HTTP `/metrics` | Available only when a host passes a `MetricsExporter`. The Compose overlay uses push-based OTLP export. |

The reference Collector writes traces, logs, and metrics to its container
logs. Look for `voicepatch.response.first_audio`, `session.run_finished`, and
`voicepatch_persistence_writes_confirmed_total`. Use `session_id` in trace or
log queries. Keep session IDs and other unbounded identifiers out of metric
labels.

## Trust and access boundaries

| Boundary | Deployment responsibility |
| --- | --- |
| Media and backend entry points | The Compose authenticators admit callers on the trusted reference network. Before exposing the service, compose real media and backend authenticators, enforce attachment authorization for verified routing scopes, and terminate TLS. Treat `transport_metadata`, caller-provided identity, and forwarding headers as untrusted input. Keep backend resume tokens private. |
| PostgreSQL and backups | Keep the database on a private network. Use a migration owner, a writer with the required schema and sequence privileges, and separately authorized read or deletion roles. Restrict access to backups and supply credentials through the deployment's secret store. The Compose role is for local rehearsal. |
| Telemetry | Restrict Collector ingress and access to logs and trace storage. Configure TLS and receiver authentication across network trust boundaries. Review provider and backend instrumentation for audio, transcript content, and credentials before enabling it. The example's detailed debug exporter is for local diagnosis. |

Postgres stores the operational projection of session, journal, and ledger
metadata. It excludes media PCM, transcript text, auth credentials, and
arbitrary transport metadata. A session's UUID can still correlate records
across systems. Exported telemetry and any independent provider or backend
logs must be reviewed separately. [OpenTelemetry security guidance](https://opentelemetry.io/docs/security/config-best-practices/)

## Delete one session's persisted metadata

Verify the target database, the exact authorized session UUID, and the
scope of the deletion. Stop the gateway and any other writers using that
store so queued writes cannot recreate the session during cleanup. The
schema cascades deletion of the parent row to its journal and ledger rows.
This procedure covers the live database. Backups and exported telemetry
require separate handling. VoicePatch does not schedule deletion.
[PostgreSQL foreign keys](https://www.postgresql.org/docs/17/ddl-constraints.html)

```sh
docker compose stop voicepatch
session_id='<authorized-session-id>'
docker compose exec -T postgres psql -X -U voicepatch -d voicepatch \
  -v ON_ERROR_STOP=1 -v session_id="$session_id" <<'SQL'
SELECT current_database(), session_id, first_persisted_at
FROM voicepatch.sessions WHERE session_id = :'session_id'::uuid;
SQL
```

Review the preview before running the deletion. Expect the authorized UUID in
`RETURNING` and zero remaining rows in all three counts. For a rehearsal with
two seeded sessions, verify that the other session's counts are unchanged.

```sh
docker compose exec -T postgres psql -X -U voicepatch -d voicepatch \
  -v ON_ERROR_STOP=1 -v session_id="$session_id" <<'SQL'
BEGIN;
SET LOCAL lock_timeout = '2s';
SET LOCAL statement_timeout = '10s';
DELETE FROM voicepatch.sessions
WHERE session_id = :'session_id'::uuid
RETURNING session_id;
COMMIT;
SELECT
  (SELECT count(*) FROM voicepatch.sessions WHERE session_id = :'session_id'::uuid) AS sessions,
  (SELECT count(*) FROM voicepatch.event_journal WHERE session_id = :'session_id'::uuid) AS journal_rows,
  (SELECT count(*) FROM voicepatch.playback_ledger WHERE session_id = :'session_id'::uuid) AS ledger_rows;
SQL
```

Restart with `docker compose up -d --wait` and verify a new session. Keep the
deletion receipt and restore checks in the operator's access-controlled records.
