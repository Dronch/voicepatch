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

`voicepatch.server` provides the `/v1/sessions` backend WebSocket composition
boundary. The host supplies its session registry, authenticator, capability
map, identifier source, and routing-scope selection policy.
