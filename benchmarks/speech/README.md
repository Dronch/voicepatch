# Speech benchmark harness

The harness records the platform, CPU architecture and count, optional GPU,
Python and package versions, configured thread count, peak RSS, wall and CPU
latency, and real-time factor. Reports identify the exact artifact manifest by
SHA-256 and separate cold from warm measurements.

Run the model-free harness smoke check:

```console
make benchmark-smoke
```

Provider benchmarks must load a validated manifest before initialization and
pass its SHA-256 to `run_benchmark`. Model downloads are never implicit. Validate,
fetch, or verify a manifest with an explicit cache directory:

```console
uv run python scripts/provider_artifacts.py validate path/to/manifest.json
uv run python scripts/provider_artifacts.py fetch path/to/manifest.json \
  --cache-dir /path/to/cache
uv run python scripts/provider_artifacts.py verify path/to/manifest.json \
  --cache-dir /path/to/cache
```

Do not commit downloaded artifacts or place the cache inside a distribution or
container build context.

Run the opt-in Silero VAD silence and per-frame latency benchmark after fetching
its pinned manifest:

```console
uv run python scripts/provider_artifacts.py fetch \
  src/voicepatch/adapters/vad/silero-vad-v6.3.json --cache-dir /path/to/cache
uv run python -m benchmarks.speech.silero_vad --cache-dir /path/to/cache
```
