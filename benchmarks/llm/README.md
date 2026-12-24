# Local conversation eval

The eval sends generated speech WAVs over the media WebSocket in real time. It
uses the local real-speech gateway (Silero, Sherpa and Kokoro) and connects an
instrumented example backend over the external backend WebSocket.

Start the local LLM from the LLM example if it is not already listening on port
8081. Point the eval gateway at the same model cache. The separate Compose
project exposes only the gateway, on port 18080, so an example backend or
browser session on port 8080 can keep running.

```sh
export VOICEPATCH_ARTIFACT_CACHE=/path/to/model-cache
VOICEPATCH_MEDIA_PORT=18080 docker compose -p voicepatch-eval \
  -f examples/local/compose.yaml -f examples/local/compose.real.yaml \
  up -d --wait --build voicepatch
uv run --group llm-example python -m benchmarks.llm.conversation_eval \
  --output-dir "$(mktemp -d)/run" --gateway-container voicepatch-eval-voicepatch-1
```

WAV generation uses macOS `say` (Samantha at 165 words per minute by default).
Use `--voice` to change the voice or repeat `--case` to select cases.
Use `--fixtures-dir` to replay the same WAVs on another host without `say`.

| Case | Expected behavior |
| --- | --- |
| `clean` | Two distinct arithmetic inputs in the same session, separate committed transcripts, correct real LLM answers, audio for both turns. A direct text control sends the same questions to the LLM independently |
| `silence` | A fixed multi-segment answer completes with silence on the media input |
| `noise` | Seeded low-amplitude background noise does not trigger a speech start or stop playback |
| `echo` | Delayed, attenuated output fed back into the input is evaluated for false speech detection and false interruption |
| `interrupt` | A second speech file starts during playout, one break arrives, the backend receives an interrupted playback position followed by a cancelled generation, and the notice and remaining reply play without a second inference request |

The four playback cases use fixed model responses so the control flow can be
compared independently of LLM answer quality. Each case saves the client
playout as a WAV and records the backend events, media breaks, audio gaps,
buffer underruns and discarded samples in `report.json`. A mid-reply stall
requires an underrun followed by new audio inside the same reply. The output is produced
by a headless 20 ms PCM player with an 80 ms startup buffer. Browser AudioWorklet,
device output and browser echo cancellation are outside this run. The echo
case is a synthetic loopback stress test at 25% amplitude with a 100 ms delay.
It stops feeding echo after the first playback break to isolate the trigger.

Compare endpointing settings by replaying the same `--fixtures-dir`. Each
case reports recognition and fixture-start-to-commit timing, unexpected
playback breaks, and mid-reply stalls separately. Fixture-start-to-commit
includes the recorded speech duration. It is measured only when each fixture
has a corresponding commit.

The interruption position is checked against the backend event contract. Its
`accuracy` field is preserved in the report. With the WebSocket media transport,
client progress is diagnostic and the backend position is an estimate.

`--gateway-container` checks the dedicated gateway log for Kokoro's
`OOV word skipped` warnings during the run. For pronunciation, compare the
playout WAV with the response text. The eval does not grade pronunciation
automatically.

The command exits with status 1 if any check fails. The report is still saved.
For repeated runs use a fresh output directory.
