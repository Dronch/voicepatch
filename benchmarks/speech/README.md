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

Run the opt-in STT comparison on the same uncompressed 16-kHz mono PCM WAVE
fixture. The sherpa candidate is native streaming; both Whisper candidates are
offline quality and throughput baselines and do not produce partial results.

```console
uv run python scripts/provider_artifacts.py fetch \
  src/voicepatch/adapters/stt/sherpa-streaming-zipformer-en-2023-06-26-int8.json \
  --cache-dir /path/to/cache
uv run --with 'sherpa-onnx==2.0.4' python -m benchmarks.speech.stt_compare \
  --candidate sherpa --cache-dir /path/to/cache --audio /path/to/fixture.wav \
  --reference 'EXPECTED TRANSCRIPT'

uv run python scripts/provider_artifacts.py fetch \
  benchmarks/speech/manifests/faster-whisper-tiny.en.json \
  --cache-dir /path/to/cache
uv run --with 'faster-whisper==1.2.1' python -m benchmarks.speech.stt_compare \
  --candidate whisper-tiny --cache-dir /path/to/cache --audio /path/to/fixture.wav \
  --reference 'EXPECTED TRANSCRIPT'
```

Use `whisper-small` with its adjacent manifest for the heavier offline baseline.
The harness reports when the first non-empty streaming partial becomes available,
endpoint finalization, WER, RTF, initialization time, peak RSS, and the exact
artifact manifest and package versions. It never downloads model files itself.

Run the public sherpa adapter acceptance scenarios after explicitly fetching the
pinned CC-BY-4.0 LibriSpeech fixture:

```console
uv run python scripts/provider_artifacts.py fetch \
  benchmarks/speech/manifests/librispeech-1089-134686-0001.json \
  --cache-dir /path/to/cache
uv run --with 'sherpa-onnx==2.0.4' python -m benchmarks.speech.sherpa_adapter \
  --cache-dir /path/to/cache --enforce-gates
```

The acceptance command exercises a short utterance, a normal utterance, an epoch
restart, stable revisions and finalization, per-frame processing, and cancellation
through the public `SherpaSTTProvider` boundary. It exits unsuccessfully when a
gate is missed.

Run the opt-in Kokoro TTS acceptance benchmark after fetching its pinned
Apache-2.0 model, voice, token, and lexicon artifacts:

```console
uv run python scripts/provider_artifacts.py fetch \
  src/voicepatch/adapters/tts/kokoro-82m-v1.0.json --cache-dir /path/to/cache
uv run --extra tts-sherpa python -m benchmarks.speech.kokoro_tts \
  --cache-dir /path/to/cache --enforce-gates
```

The benchmark uses the public `KokoroTTSProvider` boundary and reports startup,
first audio, RTF, bounded 20-ms frame delivery, stable timestamps, and
cancellation. The lexicon-only sherpa-onnx 2.x frontend skips out-of-vocabulary
words; this reference adapter does not claim general English G2P coverage.

Run the opt-in real-provider vertical slice after fetching the pinned VAD, STT,
TTS, and LibriSpeech fixture manifests into the same cache:

```console
uv run --extra vad-silero --extra stt-sherpa --extra tts-sherpa \
  python -m benchmarks.speech.real_vertical_slice \
  --cache-dir /path/to/cache --enforce-gates
```

The slice runs the public session runtime with real Silero VAD, sherpa-onnx STT,
Kokoro TTS, the embedded echo backend example, and paced media transport. It
checks normal response latency and confirmed-speech interruption without using a
cloud service.

Run the opt-in file-backed eval against one WAVE file or every `.wav` file in a
directory. Accelerated mode measures quality and throughput; realtime mode also
preserves input and output media pacing. Both modes save a response WAVE and the
structured session journal for each run.

```console
uv run --extra vad-silero --extra stt-sherpa --extra tts-sherpa \
  python -m benchmarks.speech.file_eval \
  --cache-dir /path/to/cache \
  --input /path/to/input.wav \
  --output-dir /path/to/results \
  --timing accelerated \
  --reference-manifest benchmarks/speech/reference-transcripts.json
```

Pass a directory to `--input` for a corpus. An optional reference manifest is a
JSON object mapping WAVE filenames to expected transcripts; when present, the
report includes word error rate. Accelerated input defaults to `4x` so the VAD,
STT, and control paths retain streaming order; adjust it with `--input-speed`.
Model files are still resolved only from the explicit artifact cache, and this
eval is not part of mandatory CI.

## Streaming PCM resampling

`LibsamplerateResamplerFactory` provides the existing `local-speech` adapter.
Hosts can opt into `SwresampleResamplerFactory` from
`voicepatch.adapters.resampling` and supply FFmpeg's shared `libswresample` if
the system loader cannot find it:

```python
from voicepatch.adapters.resampling import SwresampleResamplerFactory
from voicepatch.contracts import AudioFormat

factory = SwresampleResamplerFactory("/path/to/libswresample.dylib")
resampler = factory.create(AudioFormat(48_000), AudioFormat(16_000))
```

The adapter targets FFmpeg 5.1–9 (libswresample ABI majors 4–7) on little-endian
hosts. It loads the
library in-process and uses one native context per stream. Call `flush()`
to finish the stream and `reset()` to discard its filter history. Serialize
calls for each stream. Deployment supplies its own shared library and matching
dependencies. FFmpeg licensing depends on the selected build. [FFmpeg licensing and build flags](https://ffmpeg.org/legal.html)

Use the pinned LibriSpeech fixture prepared above to run the comparison:

```console
uv run python -m benchmarks.speech.resampling \
  --library /path/to/libswresample.dylib --speech-wav /path/to/1089-134686-0001.wav \
  --sessions 32

VOICEPATCH_TEST_SWRESAMPLE=/path/to/libswresample.dylib \
  uv run pytest tests/adapters/test_resampling.py
```

On Linux, use the installed shared object path or omit `--library` and set
`VOICEPATCH_TEST_SWRESAMPLE=auto` for system lookup. Use `--reverse-order`
to repeat with the adapters swapped. The comparison measures passband and
stopband response, speech round-trip error, per-frame latency, conversion CPU,
and delay of a 1 ms asyncio probe. A `null` quality reading means zero
residual at PCM S16LE precision for that probe.
