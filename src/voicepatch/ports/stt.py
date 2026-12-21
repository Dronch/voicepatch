from collections.abc import AsyncIterator
from typing import Protocol

from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    CapabilityMap,
    SessionContext,
    TranscriptEvent,
)


class STTSession(Protocol):
    async def write(self, frame: AudioFrame) -> None: ...

    def events(self) -> AsyncIterator[TranscriptEvent]: ...

    async def start_recognition_epoch(self) -> None: ...

    async def finish_input(self) -> None: ...

    async def aclose(self) -> None: ...


class STTProvider(Protocol):
    @property
    def capabilities(self) -> CapabilityMap: ...

    async def open_session(
        self,
        context: SessionContext,
        audio_format: AudioFormat,
        language: str | None = None,
    ) -> STTSession: ...


__all__ = ("STTProvider", "STTSession")
