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
