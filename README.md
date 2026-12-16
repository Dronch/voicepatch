# VoicePatch

VoicePatch has no mandatory telemetry dependency. Embedded applications can pass
a telemetry sink through `SessionRuntimeDependencies`; the default sink is a
no-op. Install the optional OpenTelemetry API adapter with:

```bash
pip install "voicepatch[otel]"
```

The host application owns the OpenTelemetry SDK, providers, exporters, and
structured-log destination. Telemetry sinks must remain non-blocking and avoid
inline network export; use batching in the host SDK.

## Standalone server

Install the optional ASGI and WebSocket dependencies with:

```bash
pip install "voicepatch[server]"
```

`voicepatch.server` provides `/v1/media` and `/v1/sessions` WebSocket boundaries,
typed environment configuration, lifecycle supervision, and optional
operational HTTP routes. The host supplies speech providers, persistence,
authentication, telemetry, and routing policy.

## Local vertical slice

Run the secret-free protocol/runtime example with:

```bash
docker compose -f examples/local/compose.yaml up --build
```

Open `http://127.0.0.1:8000` and connect to the default media endpoint. The
environment uses microphone PCM with energy-based VAD, configured STT text, a
paced TTS tone, and the external backend example. It exercises playback,
barge-in, backend resume, health checks, and graceful process lifecycle without
model weights or cloud services.

This is not a real speech-inference demo. Its anonymous endpoints are published
on host loopback only and must not be exposed as a production deployment.

An opt-in real speech overlay is also available. It keeps model downloads
explicit and mounts the artifact cache read-only:

```bash
VOICEPATCH_ARTIFACT_CACHE=/path/to/cache docker compose \
  -f examples/local/compose.yaml \
  -f examples/local/compose.real.yaml \
  up --build
```

The overlay selects Silero VAD, sherpa-onnx streaming STT, and Kokoro TTS while
retaining the same browser transport and external backend example. The local
example README contains the explicit artifact fetch commands.
