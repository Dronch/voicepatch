from collections.abc import AsyncIterator

from voicepatch.contracts import AudioFrame, CapabilityMap

from .scenarios import AsyncOperationScenario, AsyncStreamScenario, ensure_open, run_scenario


class FakeMediaTransport:
    def __init__(
        self,
        incoming_audio: AsyncStreamScenario[AudioFrame] | None = None,
        *,
        capabilities: CapabilityMap | None = None,
        send: AsyncOperationScenario | None = None,
        break_playback: AsyncOperationScenario | None = None,
        close: AsyncOperationScenario | None = None,
    ) -> None:
        self._incoming_audio = incoming_audio or AsyncStreamScenario()
        self._capabilities: CapabilityMap = dict(capabilities or {})
        self._send_scenario = send
        self._break_scenario = break_playback
        self._close_scenario = close
        self.sent_audio: list[AudioFrame] = []
        self.break_count = 0
        self.close_count = 0
        self.closed = False

    @property
    def capabilities(self) -> CapabilityMap:
        return self._capabilities

    def incoming_audio(self) -> AsyncIterator[AudioFrame]:
        return self._iterate_incoming_audio()

    async def send_audio(self, frame: AudioFrame) -> None:
        ensure_open(self.closed, "media transport")
        await run_scenario(self._send_scenario)
        self.sent_audio.append(frame)

    async def break_playback(self) -> None:
        ensure_open(self.closed, "media transport")
        self.break_count += 1
        await run_scenario(self._break_scenario)

    async def aclose(self) -> None:
        self.close_count += 1
        if self.closed:
            return
        await run_scenario(self._close_scenario)
        self.closed = True

    async def _iterate_incoming_audio(self) -> AsyncIterator[AudioFrame]:
        ensure_open(self.closed, "media transport")
        async for frame in self._incoming_audio.iterate():
            ensure_open(self.closed, "media transport")
            yield frame


__all__ = ("FakeMediaTransport",)
