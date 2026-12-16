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

Both profiles wait for 500 ms of silence before committing an utterance. Override
the reference default when needed, for example with
`VOICEPATCH_UTTERANCE_ENDPOINT_MS=350 docker compose ...`.

Stop the environment:

```console
docker compose -f examples/local/compose.yaml down
```

Use the same pair of Compose files and `VOICEPATCH_ARTIFACT_CACHE` when stopping
the real profile.

Only loopback host ports are published. The anonymous authenticators in this
composition trust the private Compose network and must not be copied into a
public deployment.
