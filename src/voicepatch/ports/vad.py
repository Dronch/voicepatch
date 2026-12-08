from typing import Protocol

from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    CapabilityMap,
    SessionContext,
    SpeechObservation,
)


class VADSession(Protocol):
    async def observe(self, frame: AudioFrame) -> SpeechObservation: ...

    async def aclose(self) -> None: ...


class VADProvider(Protocol):
    @property
    def capabilities(self) -> CapabilityMap: ...

    async def open_session(
        self,
        context: SessionContext,
        audio_format: AudioFormat,
    ) -> VADSession: ...


__all__ = ("VADProvider", "VADSession")
