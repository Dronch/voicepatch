# VoicePatch

VoicePatch is a provider-neutral runtime for real-time speech sessions. It
connects media, voice activity detection, speech recognition, an application
backend, speech synthesis, playback, and interruption handling without tying the
application to one model vendor or transport.

VoicePatch can run as an embedded Python library or as a standalone WebSocket
service.

> [!WARNING]
> VoicePatch is alpha software. Its contracts are typed and versioned, but the
> project is not yet recommended for production traffic.

## What works today

- Embedded and standalone session runtimes
- Versioned WebSocket/JSON media and backend protocols
- Streaming playback with barge-in and cancellation
- Replaceable VAD, STT, TTS, media, backend, persistence, and telemetry ports
- Secret-free fake speech profile for development
- Opt-in local speech with Silero VAD, sherpa-onnx STT, and Kokoro TTS
- File-backed speech evaluation with captured audio and structured results
- Opt-in PostgreSQL session metadata and OpenTelemetry export for standalone

The reference real-speech profile is CPU-only and uses approximately 1 GB of
process memory on the current development baseline. Model weights are downloaded
explicitly and are not included in the package or container images.

## Quick start

Requirements: Docker with Compose and a browser with microphone access.

Start the deterministic local environment:

```console
docker compose -f examples/local/compose.yaml up --build
```

Open <http://127.0.0.1:8000>, connect, and speak. The default profile uses fake
speech providers, requires no model downloads, and exercises the complete
browser-to-backend session path, including interruption and reconnect behavior.

Stop it with:

```console
docker compose -f examples/local/compose.yaml down
```

The [local example](https://github.com/Dronch/voicepatch/blob/main/examples/local/README.md)
covers model downloads and the optional Postgres and OTLP setup. The
[operations runbook](https://github.com/Dronch/voicepatch/blob/main/examples/local/OPERATIONS.md)
covers verification, backup and restore, and session cleanup.
Python backend examples are available in
[embedded](https://github.com/Dronch/voicepatch/blob/main/examples/backends/embedded/README.md)
and
[external](https://github.com/Dronch/voicepatch/blob/main/examples/backends/external/README.md)
forms.

## Installation

Install the base Python package:

```console
pip install voicepatch
```

Optional extras keep server, telemetry, and local speech dependencies out of the
base installation:

```console
pip install "voicepatch[server]"
pip install "voicepatch[otel]"
pip install "voicepatch[server,postgres,otlp]"
pip install "voicepatch[vad-silero,stt-sherpa,tts-sherpa]"
```

The host application owns provider selection, authentication, routing,
persistence, and telemetry export. Operational HTTP routes and telemetry are
optional.

## Current boundaries

- The maintained reference transport is browser audio over WebSocket; gRPC and
  telephony adapters are not implemented yet.
- The real-speech profile is an opt-in local reference, not a production
  capacity recommendation.
- File-backed evaluation is not part of mandatory CI and its measurements are
  not production performance claims.
- Cloud speech providers are not bundled.
- The standalone reference uses one gateway process. Keep a session's media and
  backend on the same gateway. PostgreSQL stores metadata and cannot restore an
  active session after a restart.

## Development

VoicePatch requires Python 3.12 and uses `uv`:

```console
make install
make check
```

Licensed under the
[Apache License 2.0](https://github.com/Dronch/voicepatch/blob/main/LICENSE).
