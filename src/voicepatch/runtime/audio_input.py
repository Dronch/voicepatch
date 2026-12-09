from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from voicepatch.audio import (
    AudioFrameTooLarge,
    AudioPreRollBuffer,
    AudioQueueClosed,
    InboundAudioQueue,
)
from voicepatch.contracts import AudioFrame, ErrorCode
from voicepatch.ports import Clock, MediaTransport, STTSession, VADSession

from .config import SessionRuntimeConfig, STTInputMode
from .timing import Deadline, run_with_deadline


@dataclass(frozen=True, slots=True)
class AudioInputFailure:
    code: ErrorCode
    message: str


class InboundAudioDataPlane:
    def __init__(
        self,
        transport: MediaTransport,
        vad: VADSession,
        stt: STTSession,
        config: SessionRuntimeConfig,
        clock: Clock,
        report_failure: Callable[[AudioInputFailure], Awaitable[None]],
    ) -> None:
        self._transport = transport
        self._vad = vad
        self._stt = stt
        self._config = config
        self._clock = clock
        self._report_failure = report_failure
        self._vad_queue = InboundAudioQueue(
            config.input_audio_format,
            config.inbound_audio_queue_capacity_ms,
        )
        self._stt_queue = InboundAudioQueue(
            config.input_audio_format,
            config.inbound_audio_queue_capacity_ms,
        )
        self._pre_roll = AudioPreRollBuffer(
            config.input_audio_format,
            config.pre_roll_ms,
        )
        self._overflow_counts = {"vad": 0, "stt": 0}
        self._last_sequence: int | None = None
        self._last_timestamp_ns: int | None = None
        self._failed = False
        self._speech_active = False

    async def read_transport(self) -> None:
        try:
            async for frame in self._transport.incoming_audio():
                failure = self._validate_frame(frame)
                if failure is not None:
                    await self._fail(failure)
                    return
                failures = [self._put(self._vad_queue, "vad", frame)]
                if self._config.stt_input_mode is STTInputMode.CONTINUOUS:
                    failures.append(self._put(self._stt_queue, "stt", frame))
                failure = next((item for item in failures if item is not None), None)
                if failure is not None:
                    await self._fail(failure)
                    return
        except AudioFrameTooLarge:
            await self._fail(
                AudioInputFailure(
                    ErrorCode.RESOURCE_EXHAUSTED,
                    "inbound audio frame exceeds queue capacity",
                )
            )
        except Exception:
            await self._fail(AudioInputFailure(ErrorCode.UNAVAILABLE, "media input failed"))
        finally:
            self._vad_queue.close()
            if self._config.stt_input_mode is STTInputMode.CONTINUOUS:
                self._stt_queue.close()

    async def process_vad(self) -> None:
        try:
            while True:
                frame = await self._vad_queue.get()
                observation = await self._run_operation(self._vad.observe(frame))
                if self._config.stt_input_mode is STTInputMode.VAD_GATED:
                    failure = self._route_gated_stt(frame, observation.speech_probability)
                    if failure is not None:
                        await self._fail(failure)
                        return
        except AudioQueueClosed:
            return
        finally:
            if self._config.stt_input_mode is STTInputMode.VAD_GATED:
                self._stt_queue.close()

    async def process_stt(self) -> None:
        try:
            while True:
                frame = await self._stt_queue.get()
                await self._run_operation(self._stt.write(frame))
        except AudioQueueClosed:
            await self._run_operation(self._stt.finish_input())

    def _route_gated_stt(
        self,
        frame: AudioFrame,
        speech_probability: float,
    ) -> AudioInputFailure | None:
        if not self._speech_active:
            try:
                self._pre_roll.append(frame)
            except AudioFrameTooLarge:
                self._pre_roll.clear()
                if speech_probability < self._config.vad_start_threshold:
                    return None
                self._speech_active = True
                return self._put(self._stt_queue, "stt", frame)
            if speech_probability < self._config.vad_start_threshold:
                return None
            self._speech_active = True
            for retained in self._pre_roll.frames():
                failure = self._put(self._stt_queue, "stt", retained)
                if failure is not None:
                    return failure
            self._pre_roll.clear()
            return None

        failure = self._put(self._stt_queue, "stt", frame)
        if speech_probability <= self._config.vad_end_threshold:
            self._speech_active = False
            self._pre_roll.clear()
        return failure

    def _put(
        self,
        queue: InboundAudioQueue,
        consumer: str,
        frame: AudioFrame,
    ) -> AudioInputFailure | None:
        dropped = queue.put(frame)
        if dropped.frame_count == 0:
            self._overflow_counts[consumer] = 0
            return None
        self._overflow_counts[consumer] += 1
        if self._overflow_counts[consumer] < self._config.max_consecutive_audio_overflows:
            return None
        return AudioInputFailure(
            ErrorCode.RESOURCE_EXHAUSTED,
            f"inbound audio {consumer} queue repeatedly overflowed",
        )

    def _validate_frame(self, frame: AudioFrame) -> AudioInputFailure | None:
        expected = self._config.input_audio_format
        if (
            frame.sample_rate_hz != expected.sample_rate_hz
            or frame.channels != expected.channels
            or frame.sample_format is not expected.sample_format
        ):
            return AudioInputFailure(
                ErrorCode.PROTOCOL_ERROR,
                "inbound audio format does not match the negotiated format",
            )
        if self._last_sequence is not None:
            if frame.sequence <= self._last_sequence:
                return AudioInputFailure(
                    ErrorCode.PROTOCOL_ERROR,
                    "inbound audio sequence must increase",
                )
            if frame.sequence != self._last_sequence + 1 and not frame.discontinuity:
                return AudioInputFailure(
                    ErrorCode.PROTOCOL_ERROR,
                    "inbound audio sequence gap requires a discontinuity marker",
                )
        if self._last_timestamp_ns is not None and frame.timestamp_ns <= self._last_timestamp_ns:
            return AudioInputFailure(
                ErrorCode.PROTOCOL_ERROR,
                "inbound audio timestamp must increase",
            )
        self._last_sequence = frame.sequence
        self._last_timestamp_ns = frame.timestamp_ns
        return None

    async def _fail(self, failure: AudioInputFailure) -> None:
        if self._failed:
            return
        self._failed = True
        await self._report_failure(failure)

    async def _run_operation[T](self, operation: Awaitable[T]) -> T:
        return await run_with_deadline(
            operation,
            clock=self._clock,
            deadline=Deadline.after(
                self._clock,
                self._config.operation_timeout_ms * 1_000_000,
            ),
        )


__all__ = ("AudioInputFailure", "InboundAudioDataPlane")
