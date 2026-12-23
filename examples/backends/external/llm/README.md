# Local LLM backend

This opt-in external backend turns committed VoicePatch utterances into a
bounded multi-turn conversation. It streams an OpenAI-compatible response from
a separate `llama-server`, converts token deltas into short plain-text speech
segments, and cancels inference on barge-in.

After an interrupted playback outcome and a pause in the interrupting speech,
the backend says “Please don't interrupt me” and continues the interrupted
answer. The pause works even when STT produces no transcript. A subsequent
commit of the same utterance does not trigger an LLM request. The example uses
English for the reference speech providers. If the event identifies a fully
played text prefix, the backend skips it. Without word alignment, it resumes
from the beginning of the interrupted text segment and may repeat part of that
segment. If the stop position is unknown, it plays the notice alone.

The reference configuration uses the official Apache-2.0
Qwen2.5-0.5B-Instruct Q4_K_M GGUF. Its immutable revision, checksum, size, and
license are recorded in `qwen2.5-0.5b-instruct-q4-k-m.json`. The model is never
included in Git, Python distributions, or VoicePatch images.

Because this is a local example, the backend logs recognized user utterances and
completed assistant responses as structured `llm.conversation` events by
default. Set `VOICEPATCH_LLM_LOG_CONVERSATION=0` to disable conversation logs.
Authentication data, session identifiers, raw audio, and incomplete assistant
responses are never included in these events. Bounded generation timing and
counts are logged separately.

With the LLM Compose overlay running, reproduce the inference and full media
smokes with:

```console
uv run python -m benchmarks.llm.local_inference
uv run python -m benchmarks.llm.media_smoke
```

The media smoke uses deterministic synthetic speech by default. Pass a mono
16 kHz PCM WAV through `--input-wav` when running the real-speech overlay to
exercise VAD, STT, LLM, TTS, playback, and interruption together.

One December 2026 baseline on an Apple M3 Pro through Docker Desktop arm64 used
four inference threads. Model startup was 1.65 seconds; over ten warm requests,
median/p95 time to first token was 10.7/12.0 ms and time to the first complete
text segment was 108.4/153.4 ms. Median generation speed was 174 tokens/s,
client stream cancellation was 0.8 ms, and observed llama-server RSS was 813
MiB. These are local reference measurements, not performance promises.

Qwen2.5-0.5B is intentionally small enough for a lightweight example. It can
still produce incorrect factual answers and is not a production reasoning
model.
