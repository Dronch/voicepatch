# Voice session load benchmark

Run `make benchmark-smoke` locally to check that two sessions receive PCM,
interrupt playback, and drain.

## Run a capacity sweep

```sh
uv run python -m benchmarks.load.run \
  --levels 1 8 24 48 64 72 --capacity 64 --hold-seconds 6 --ramp-seconds 0.07 \
  > load-fake.json
```

Each level starts the standalone gateway on loopback. Backend and media
WebSocket clients connect in steps, send paced 20 ms frames, interrupt the first
reply, and keep sending utterances during the hold. The benchmark requests
process shutdown with sessions still attached and waits for both sides to
close. Each level has its own warmed idle RSS baseline. The fake and real
profiles use fixed response text. The LLM profile sends the recognized
transcript to the local model.

The report records the requested and admitted concurrency, test budgets,
p50/p95/p99 and sample counts, queue depth and delay, audio drops, process CPU
and RSS, and drain duration and resource snapshots. When a level violates a
budget, `first_budget_breach_sessions` identifies the lowest offered load at
which a violation was recorded. An admission rejection at the configured cap
is observed separately from latency and drop violations. Use larger holds,
more repetitions, and a higher admission cap to estimate a hardware limit.

## Run the speech and LLM profiles

Use the model cache prepared for the local Compose example. Add the pinned
LibriSpeech waveform to the same cache:

```sh
uv run python scripts/provider_artifacts.py fetch \
  benchmarks/speech/manifests/librispeech-1089-134686-0001.json \
  --cache-dir "$VOICEPATCH_ARTIFACT_CACHE"

uv run --extra vad-silero --extra stt-sherpa --extra tts-sherpa \
  python -m benchmarks.load.run --profile real \
  --artifact-cache "$VOICEPATCH_ARTIFACT_CACHE" --levels 1 2 --hold-seconds 23 \
  > load-real.json
```

For the LLM profile, start the pinned llama.cpp service from the repository root:

```sh
export VOICEPATCH_LLM_PORT=18151
docker compose -p voicepatch-load \
  -f examples/local/compose.yaml -f examples/local/compose.llm.yaml \
  up -d --wait llm

uv run --extra vad-silero --extra stt-sherpa --extra tts-sherpa \
  python -m benchmarks.load.run --profile llm \
  --artifact-cache "$VOICEPATCH_ARTIFACT_CACHE" --levels 1 2 --hold-seconds 23 \
  --inference-endpoint http://127.0.0.1:18151/v1/chat/completions \
  --inference-container voicepatch-load-llm-1 > load-llm.json
```

The real profiles need long enough holds to finish at least one dialogue
exchange. The pinned clip is 6.6 seconds before trailing silence. The LLM
profile shares a single inference server across the benchmark clients.

## Read the report

- PCM latency ends when the transport send completes. The barge-in timer starts
  at confirmed speech and ends when the transport sends the break.
- The runtime pairs an utterance commit with the next generation in that
  session. The PCM latency can include a wait for a later generation when
  the backend handles an utterance through its interruption policy.
- Histograms describe observations made during the hold. Percentiles use
  nearest rank and retain the most recent 4,096 observations per series. The
  report includes the full count and maximum. Missing samples are explicit
  budget violations. Small sample counts make the tail estimates coarse.
- A dropped PCM frame is counted for each affected consumer queue. The ratio
  divides those events by client input frames during the hold.
- Process CPU is a hold-window average as a percentage of one core. Process
  RSS covers the gateway, clients, backend handlers, and measurement buffers
  together. The RSS delta per active session divides the change from the
  warmed idle snapshot by the active count. A falling RSS during the hold
  makes this delta unsuitable as an estimate of per-session memory.
- Optional inference-container memory and CPU come from Docker stats. Container
  memory is Docker's reported usage. The inference process stays up during
  gateway drain, so its after-drain snapshot includes the loaded model.

Keep the JSON reports with the workload, build, and hardware metadata for
comparisons. Compare runs using the same profile, waveform, budgets, thread
counts, and environment.
