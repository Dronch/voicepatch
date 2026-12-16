# Embedded backend

`embedded_echo.py` provides `EchoBackendProvider`, which implements the public
Python backend port and runs inside
the VoicePatch process. It requires no JSON serialization, network listener,
authentication handshake, or reconnect protocol.

Pass one provider instance through `SessionRuntimeDependencies` for direct
embedded composition. The provider creates a lightweight session handle for
each speech session. A committed user utterance produces one plain-text
generation through a bounded command queue and is echoed without changing its
recognized text or language metadata.
