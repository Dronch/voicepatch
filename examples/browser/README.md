# Browser media client

This dependency-free reference client exercises the VoicePatch v1 media
WebSocket. It captures and resamples microphone audio, sends mono PCM S16LE,
plays server PCM through a bounded ring buffer, and clears queued playback on
`playback.break`.

Serve this directory over HTTP rather than opening `index.html` directly:

```console
python -m http.server 8000 --directory examples/browser
```

Open `http://127.0.0.1:8000`, enter the standalone media endpoint, and connect.
Microphone capture requires a secure browser context; loopback HTTP origins are
treated as secure by current browsers. A disconnect ends the media session.
Reconnect always creates a new session and does not attempt media resume.
Use the `endpoint` URL query parameter to prefill the WebSocket address.
