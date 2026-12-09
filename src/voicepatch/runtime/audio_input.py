from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from voicepatch.audio import (
    AudioFrameTooLarge,
    AudioQueueClosed,
    InboundAudioQueue,
)
from voicepatch.contracts import AudioFrame, ErrorCode
from voicepatch.observability import TelemetryEmitter
from voicepatch.ports import (
    Clock,
    MediaTransport,
    MetricKind,
    STTSession,
    Telemetry,
    VADSession,
)
from voicepatch.turntaking import TurnEvent, TurnManager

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
        turn_manager: TurnManager,
        report_failure: Callable[[AudioInputFailure], Awaitable[None]],
        report_turn_event: Callable[[TurnEvent], Awaitable[None]],
        report_stt_discontinuity: Callable[[], Awaitable[None]],
        output_active: Callable[[], bool],
        telemetry: Telemetry,
    ) -> None:
        self._transport = transport
        self._vad = vad
        self._stt = stt
        self._config = config
        self._clock = clock
        self._turn_manager = turn_manager
        self._report_failure = report_failure
        self._report_turn_event = report_turn_event
        self._report_stt_discontinuity = report_stt_discontinuity
        self._output_active = output_active
        self._telemetry = TelemetryEmitter(telemetry, clock)
        self._vad_queue = InboundAudioQueue(
            config.input_audio_format,
            config.inbound_audio_queue_capacity_ms,
        )
        self._stt_queue = InboundAudioQueue(
            config.input_audio_format,
            config.inbound_audio_queue_capacity_ms,
        )
        self._overflow_counts = {"vad": 0, "stt": 0}
        self._last_sequence: int | None = None
        self._last_timestamp_ns: int | None = None
        self._failed = False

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
                self._record_queue_depth("inbound_vad", self._vad_queue.queued_sample_count)
                observation = await self._run_operation(self._vad.observe(frame))
                decision = self._turn_manager.observe(
                    frame,
                    observation,
                    output_active=self._output_active(),
                )
                for event in decision.events:
                    await self._report_turn_event(event)
                if self._config.stt_input_mode is STTInputMode.VAD_GATED:
                    failure = self._route_stt(decision.stt_frames)
                    if failure is not None:
                        await self._fail(failure)
                        return
        except AudioQueueClosed:
            decision = self._turn_manager.finish()
            for event in decision.events:
                await self._report_turn_event(event)
        finally:
            if self._config.stt_input_mode is STTInputMode.VAD_GATED:
                self._stt_queue.close()

    async def process_stt(self) -> None:
        try:
            while True:
                frame = await self._stt_queue.get()
                self._record_queue_depth("inbound_stt", self._stt_queue.queued_sample_count)
                if frame.discontinuity:
                    await self._report_stt_discontinuity()
                await self._run_operation(self._stt.write(frame))
        except AudioQueueClosed:
            await self._run_operation(self._stt.finish_input())

    def _route_stt(self, frames: tuple[AudioFrame, ...]) -> AudioInputFailure | None:
        for frame in frames:
            failure = self._put(self._stt_queue, "stt", frame)
            if failure is not None:
                return failure
        return None

    def _put(
        self,
        queue: InboundAudioQueue,
        consumer: str,
        frame: AudioFrame,
    ) -> AudioInputFailure | None:
        dropped = queue.put(frame)
        self._record_queue_depth(f"inbound_{consumer}", queue.queued_sample_count)
        if dropped.frame_count == 0:
            self._overflow_counts[consumer] = 0
            return None
        self._overflow_counts[consumer] += 1
        self._telemetry.metric(
            "voicepatch_audio_frames_dropped_total",
            MetricKind.COUNTER,
            dropped.frame_count,
            unit="frames",
            attributes=(("consumer", consumer),),
        )
        if self._overflow_counts[consumer] < self._config.max_consecutive_audio_overflows:
            return None
        return AudioInputFailure(
            ErrorCode.RESOURCE_EXHAUSTED,
            f"inbound audio {consumer} queue repeatedly overflowed",
        )

    def _record_queue_depth(self, queue: str, sample_count: int) -> None:
        self._telemetry.metric(
            "voicepatch_audio_queue_depth_samples",
            MetricKind.HISTOGRAM,
            sample_count,
            unit="samples",
            attributes=(("queue", queue),),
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
