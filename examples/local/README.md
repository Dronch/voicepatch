# Local protocol/runtime vertical slice

This environment exercises the complete browser, media, runtime, external
backend, playback, interruption, reconnect, and process-lifecycle path without
cloud credentials. The default `fake` speech profile requires no model downloads:
VAD uses PCM amplitude, STT returns configured text, and TTS streams a paced
tone.

Run the environment:

```console
docker compose -f examples/local/compose.yaml up --build
```

Open `http://127.0.0.1:8000`, connect the browser client, speak briefly, and
wait for the tone. Speaking again while the tone plays exercises barge-in. The
external backend deliberately reconnects once per session to exercise resume.

For the real local speech profile, fetch every pinned artifact explicitly into
one host cache:

```console
uv run python scripts/provider_artifacts.py fetch \
  src/voicepatch/adapters/vad/silero-vad-v6.3.json --cache-dir /path/to/cache
uv run python scripts/provider_artifacts.py fetch \
  src/voicepatch/adapters/stt/sherpa-streaming-zipformer-en-2023-06-26-int8.json \
  --cache-dir /path/to/cache
uv run python scripts/provider_artifacts.py fetch \
  src/voicepatch/adapters/tts/kokoro-82m-v1.0.json --cache-dir /path/to/cache
```

Then mount that cache read-only and enable the overlay:

```console
VOICEPATCH_ARTIFACT_CACHE=/path/to/cache docker compose \
  -f examples/local/compose.yaml \
  -f examples/local/compose.real.yaml \
  up --build
```

The real profile uses Silero VAD, sherpa-onnx streaming STT, and Kokoro TTS.
Model initialization is part of process startup, so `/readyz` remains unavailable
until all three shared providers have loaded and warmed successfully.
Each gateway process loads its own copy of the models and shares them across
its sessions. In the local CPU benchmark, two gateways with one session each
had lower first-audio latency than two gateways sharing a single Kokoro worker.
Budget model memory per gateway replica.

For a local conversational backend, fetch the pinned Qwen model into the same
artifact cache:

```console
uv run python scripts/provider_artifacts.py fetch \
  examples/backends/external/llm/qwen2.5-0.5b-instruct-q4-k-m.json \
  --cache-dir /path/to/cache --timeout-seconds 300
```

Then replace the deterministic echo backend with the LLM overlay:

```console
VOICEPATCH_ARTIFACT_CACHE=/path/to/cache docker compose \
  -f examples/local/compose.yaml \
  -f examples/local/compose.llm.yaml \
  up --build
```

Add `-f examples/local/compose.real.yaml` before the LLM overlay to combine it
with real VAD, STT, and TTS. The LLM model is mounted read-only and remains
outside every image. `VOICEPATCH_LLM_THREADS` defaults to four and may be tuned
for the host CPU. The base Compose file continues to use the deterministic echo
backend and does not require the model or the LLM image. The inference endpoint
is published on loopback port 8081 for local diagnostics; set
`VOICEPATCH_LLM_PORT` to change it.

The real-speech profile waits for 650 ms of silence before committing an
utterance. The base profile uses 500 ms. Override either default with
`VOICEPATCH_UTTERANCE_ENDPOINT_MS=600 docker compose ...`. Keep
`VOICEPATCH_PAUSE_NOTIFICATION_MS` below the endpoint and
`VOICEPATCH_PRE_ROLL_MS` within the inbound audio buffer.

| Setting | Reference value | When to change it |
| --- | --- | --- |
| `VOICEPATCH_INBOUND_AUDIO_QUEUE_CAPACITY_MS` / `VOICEPATCH_OUTBOUND_AUDIO_QUEUE_CAPACITY_MS` | 1,000 ms inbound, 400 ms fake or 900 ms real outbound | The real profile gives Kokoro time to synthesize the next segment while the current segment plays. Check queue depth, PCM drops, and playback delay with a representative workload before tuning. |
| `VOICEPATCH_MAX_CONSECUTIVE_AUDIO_OVERFLOWS` | 3 | Change when the deployment needs a different limit on repeated PCM drops before session failure. |
| `VOICEPATCH_OPERATION_TIMEOUT_MS` | 5,000 ms | Set the deadline for operations including waits for the next TTS frame against the selected provider's measured tail. |
| `VOICEPATCH_BACKEND_DISCONNECT_GRACE_MS` / `VOICEPATCH_BACKEND_GATEWAY_REPLAY_CAPACITY` | 10,000 ms / 128 messages | Fit the reconnect window and replay capacity to the external backend's reconnect time and message rate. |
| `VOICEPATCH_SESSION_SHUTDOWN_TIMEOUT_MS` / `VOICEPATCH_PROCESS_SHUTDOWN_TIMEOUT_MS` | 3,000 / 10,000 ms | Allow time for session cleanup and shared resources. The process deadline also applies to work that still runs during drain. |
| `VOICEPATCH_DOCKER_STOP_GRACE_PERIOD` | 12 s | Set it above the process shutdown budget when changing that budget. |

Set these variables in the host environment or in Compose's environment file.
The standalone gateway validates the runtime limits during startup.

## Optional OpenTelemetry export

To run the reference gateway directly with an existing OTLP/HTTP collector:

```console
OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318 \
  uv run --extra server --extra otlp python -m examples.local.server
```

Set `OTEL_SERVICE_NAME` to override the default service name, `voicepatch`.
The exporter sends traces, metrics, and structured runtime logs. Logs and
traces can be correlated by `session_id`, which is excluded from metric labels.
When the endpoint is unset, the gateway does not initialize the OTel SDK.

- `voicepatch_commit_to_first_audio_ms` measures from utterance commit to
  completion of the first PCM send for the next generation in that session.
- `voicepatch_barge_in_stop_ms` measures from confirmed speech to completion
  of the transport's playback break. Both histograms end at the transport.
- `playback.break_sent` records a gateway stop. `playback.buffer_underrun`
  records increases in the browser's underrun count. The local LLM backend's
  `llm.generation` event reports model generation separately.

## Postgres and OTLP Collector overlay

Use the [operations runbook](OPERATIONS.md) for startup checks, backup and
restore, failure diagnosis, and targeted session cleanup.

Set `VOICEPATCH_POSTGRES_PASSWORD` in your environment or supply it through a
local Compose environment file. From the repository root, start the overlay
with its own project name and loopback ports:

```sh
export COMPOSE_PROJECT_NAME=voicepatch-operations
export COMPOSE_FILE=examples/local/compose.yaml:examples/local/compose.operations.yaml
export VOICEPATCH_MEDIA_PORT=8180 VOICEPATCH_BROWSER_PORT=8181
docker compose up --build --wait
```

The gateway waits for the migration job to succeed, then opens its Postgres
writer in `required` mode. Postgres and the Collector are reachable from the
Compose network. The browser is at `http://127.0.0.1:8181`. To use real
speech, insert `examples/local/compose.real.yaml` before the operations
overlay in `COMPOSE_FILE` and set `VOICEPATCH_ARTIFACT_CACHE`.

With the fake speech profile, run one session without a microphone:

```sh
uv run --extra server python -m benchmarks.llm.media_smoke \
  --endpoint ws://127.0.0.1:8180/v1/media
```

Use the returned session ID to inspect the journal and playback ledger:

```sh
docker compose exec -T postgres psql -X -U voicepatch -d voicepatch \
  -v session_id='<session-id>' <<'SQL'
SELECT record_type, outcome FROM voicepatch.event_journal
WHERE session_id = :'session_id' ORDER BY position;

SELECT stage, count(*) FROM voicepatch.playback_ledger
WHERE session_id = :'session_id' GROUP BY stage ORDER BY stage;
SQL
```

Look for `session.closed` with outcome `completed` and playback rows at the
`sent` stage. Use `docker compose logs otel-collector` to see the
`voicepatch.response.first_audio` span, the
`voicepatch_commit_to_first_audio_ms` metric, and the `session.run_finished`
log. The Collector writes these signals to its container logs. Run
`docker compose down` when done. The Postgres volume keeps session metadata
between runs.

Stop the environment:

```console
docker compose -f examples/local/compose.yaml down
```

Use the same pair of Compose files and `VOICEPATCH_ARTIFACT_CACHE` when stopping
the real or LLM profile.

Only loopback host ports are published. The anonymous authenticators in this
composition trust the private Compose network and must not be copied into a
public deployment.
