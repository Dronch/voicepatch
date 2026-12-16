# External backend

This client is an independent WebSocket/JSON integration. It imports no
VoicePatch Python modules and treats the generated files under
`schemas/json/v1/backend` as its wire contract.

The client negotiates plain-text output, acknowledges gateway messages, ignores
unknown additive event types, echoes every committed user utterance as one
generation, and resumes the same live session after a transient disconnect. The
resume token remains in memory and is never logged. Pass `--response` to replace
the echo with fixed text.

From a development checkout with the server extra installed:

```console
uv run --extra server python examples/backends/external/external_echo.py \
  ws://127.0.0.1:8080/v1/sessions
```

Set `VOICEPATCH_BACKEND_AUTHORIZATION` only when the selected standalone
authenticator expects an Authorization header.

`--forever` serves consecutive sessions. `--resume-smoke` deliberately
reconnects once after assignment to exercise the same-process resume path used
by the local Compose environment.
