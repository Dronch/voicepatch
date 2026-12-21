import asyncio
import math
import struct
from collections.abc import AsyncIterator

from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    CapabilityMap,
    SampleFormat,
    SessionContext,
    SpeechObservation,
    TranscriptEvent,
    TranscriptKind,
    TTSRequest,
)


def _peak_amplitude(data: bytes) -> int:
    return max(
        abs(int.from_bytes(data[offset : offset + 2], "little", signed=True))
        for offset in range(0, len(data), 2)
    )


class EnergyVADProvider:
    def __init__(self, amplitude_threshold: int) -> None:
        if not 0 < amplitude_threshold <= 32_767:
            raise ValueError("amplitude threshold must be between 1 and 32767")
        self._amplitude_threshold = amplitude_threshold

    @property
    def capabilities(self) -> CapabilityMap:
        return {}

    async def open_session(
        self,
        context: SessionContext,
        audio_format: AudioFormat,
    ) -> "EnergyVADSession":
        del context, audio_format
        return EnergyVADSession(self._amplitude_threshold)


class EnergyVADSession:
    def __init__(self, amplitude_threshold: int) -> None:
        self._amplitude_threshold = amplitude_threshold
        self._closed = False

    async def observe(self, frame: AudioFrame) -> SpeechObservation:
        if self._closed:
            raise RuntimeError("VAD session is closed")
        probability = 1.0 if _peak_amplitude(frame.data) >= self._amplitude_threshold else 0.0
        return SpeechObservation(frame.timestamp_ns, probability)

    async def aclose(self) -> None:
        self._closed = True


class ScriptedSTTProvider:
    def __init__(
        self,
        transcript: str,
        amplitude_threshold: int,
        silence_ms: int,
    ) -> None:
        if not transcript.strip():
            raise ValueError("scripted transcript cannot be blank")
        if silence_ms <= 0:
            raise ValueError("STT silence must be positive")
        self._transcript = transcript
        self._amplitude_threshold = amplitude_threshold
        self._silence_ms = silence_ms

    @property
    def capabilities(self) -> CapabilityMap:
        return {}

    async def open_session(
        self,
        context: SessionContext,
        audio_format: AudioFormat,
        language: str | None = None,
    ) -> "ScriptedSTTSession":
        del context, language
        return ScriptedSTTSession(
            audio_format,
            self._transcript,
            self._amplitude_threshold,
            self._silence_ms,
        )


class ScriptedSTTSession:
    def __init__(
        self,
        audio_format: AudioFormat,
        transcript: str,
        amplitude_threshold: int,
        silence_ms: int,
    ) -> None:
        self._audio_format = audio_format
        self._transcript = transcript
        self._amplitude_threshold = amplitude_threshold
        self._silence_samples = audio_format.sample_rate_hz * silence_ms // 1_000
        self._events: asyncio.Queue[TranscriptEvent | None] = asyncio.Queue(8)
        self._speech_seen = False
        self._silent_samples = 0
        self._revision = 0
        self._finished = False

    async def write(self, frame: AudioFrame) -> None:
        if self._finished:
            raise RuntimeError("STT input is finished")
        if _peak_amplitude(frame.data) >= self._amplitude_threshold:
            self._speech_seen = True
            self._silent_samples = 0
            return
        if not self._speech_seen:
            return
        self._silent_samples += frame.sample_count
        if self._silent_samples < self._silence_samples:
            return
        timestamp_ns = (
            frame.timestamp_ns
            + frame.sample_count * 1_000_000_000 // self._audio_format.sample_rate_hz
        )
        self._events.put_nowait(
            TranscriptEvent(
                text=self._transcript,
                kind=TranscriptKind.FINAL,
                revision=self._revision,
                timestamp_ns=timestamp_ns,
                language="en",
            )
        )
        self._revision += 1
        self._speech_seen = False
        self._silent_samples = 0

    def events(self) -> AsyncIterator[TranscriptEvent]:
        return self._iterate_events()

    async def start_recognition_epoch(self) -> None:
        if self._finished:
            return
        self._speech_seen = False
        self._silent_samples = 0

    async def finish_input(self) -> None:
        if self._finished:
            return
        self._finished = True
        await self._events.put(None)

    async def aclose(self) -> None:
        await self.finish_input()

    async def _iterate_events(self) -> AsyncIterator[TranscriptEvent]:
        while True:
            event = await self._events.get()
            if event is None:
                return
            yield event


class ToneTTSProvider:
    def __init__(self, duration_ms: int, frequency_hz: float = 440.0) -> None:
        if duration_ms <= 0:
            raise ValueError("tone duration must be positive")
        if frequency_hz <= 0:
            raise ValueError("tone frequency must be positive")
        self._duration_ms = duration_ms
        self._frequency_hz = frequency_hz

    @property
    def capabilities(self) -> CapabilityMap:
        return {"output.content.plain_text": True}

    async def open_session(self, context: SessionContext) -> "ToneTTSSession":
        del context
        return ToneTTSSession(self._duration_ms, self._frequency_hz)


class ToneTTSSession:
    def __init__(self, duration_ms: int, frequency_hz: float) -> None:
        self._duration_ms = duration_ms
        self._frequency_hz = frequency_hz
        self._closed = False

    async def start_generation(self, request: TTSRequest) -> "ToneTTSGeneration":
        if self._closed:
            raise RuntimeError("TTS session is closed")
        return ToneTTSGeneration(request, self._duration_ms, self._frequency_hz)

    async def aclose(self) -> None:
        self._closed = True


class ToneTTSGeneration:
    def __init__(self, request: TTSRequest, duration_ms: int, frequency_hz: float) -> None:
        self._request = request
        self._duration_ms = duration_ms
        self._frequency_hz = frequency_hz
        self._cancelled = False
        self._closed = False

    def audio(self) -> AsyncIterator[AudioFrame]:
        return self._iterate_audio()

    async def cancel(self) -> None:
        self._cancelled = True

    async def aclose(self) -> None:
        self._closed = True

    async def _iterate_audio(self) -> AsyncIterator[AudioFrame]:
        audio_format = self._request.output_format
        frame_ms = 20
        frame_samples = audio_format.sample_rate_hz * frame_ms // 1_000
        frame_count = math.ceil(self._duration_ms / frame_ms)
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        phase = 0
        for sequence in range(frame_count):
            if self._cancelled or self._closed:
                return
            data = bytearray(frame_samples * 2)
            for index in range(frame_samples):
                value = int(
                    4_000
                    * math.sin(
                        2
                        * math.pi
                        * self._frequency_hz
                        * (phase + index)
                        / audio_format.sample_rate_hz
                    )
                )
                struct.pack_into("<h", data, index * 2, value)
            yield AudioFrame(
                data=bytes(data),
                sample_rate_hz=audio_format.sample_rate_hz,
                channels=audio_format.channels,
                sample_format=SampleFormat.PCM_S16LE,
                timestamp_ns=sequence * frame_ms * 1_000_000,
                sequence=sequence,
            )
            phase += frame_samples
            next_frame_at = started_at + (sequence + 1) * frame_ms / 1_000
            await asyncio.sleep(max(0, next_frame_at - loop.time()))


__all__ = ("EnergyVADProvider", "ScriptedSTTProvider", "ToneTTSProvider")
