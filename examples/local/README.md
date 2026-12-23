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
`VOICEPATCH_UTTERANCE_ENDPOINT_MS=350 docker compose ...`.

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
