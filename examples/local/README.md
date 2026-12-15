# Local protocol/runtime vertical slice

This environment exercises the complete browser, media, runtime, external
backend, playback, interruption, reconnect, and process-lifecycle path without
cloud credentials or model downloads. Speech inference is intentionally not
production quality: VAD uses PCM amplitude, STT returns configured text, and TTS
streams a paced tone.

Run the environment:

```console
docker compose -f examples/local/compose.yaml up --build
```

Open `http://127.0.0.1:8000`, connect the browser client, speak briefly, and
wait for the tone. Speaking again while the tone plays exercises barge-in. The
external backend deliberately reconnects once per session to exercise resume.

Stop the environment:

```console
docker compose -f examples/local/compose.yaml down
```

Only loopback host ports are published. The anonymous authenticators in this
composition trust the private Compose network and must not be copied into a
public deployment.
