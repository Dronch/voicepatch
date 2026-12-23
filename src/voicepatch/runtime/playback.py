import asyncio
import contextlib
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    ErrorCode,
    ErrorId,
    ErrorInfo,
    ErrorScope,
    GenerationId,
    GenerationOutcome,
    PlaybackAccuracy,
    PlaybackLedgerRecord,
    PlaybackStage,
    SessionId,
    SpeechSegment,
    TTSRequest,
    TurnId,
)
from voicepatch.observability import NO_OP_TELEMETRY, TelemetryEmitter
from voicepatch.ports import (
    Clock,
    IdentifierSource,
    LedgerStore,
    LogLevel,
    MediaTransport,
    MetricKind,
    Telemetry,
    TelemetryAttributes,
    TraceStatus,
    TTSGeneration,
    TTSSession,
)

from .reducer import (
    CancelGeneration,
    EmitGenerationOutcome,
    FinishGeneration,
    GenerationTerminated,
    InterruptGeneration,
    PlaybackInterruption,
    StartGeneration,
    SynthesizeSegment,
)
from .timing import Deadline, DeadlineExceeded, run_with_deadline


@dataclass(frozen=True, slots=True)
class _AudioItem:
    generation_id: GenerationId
    turn_id: TurnId
    segment: SpeechSegment
    frame: AudioFrame
    cumulative_sample_count: int


@dataclass(frozen=True, slots=True)
class _PlaybackBarrier:
    generation_id: GenerationId
    completed: asyncio.Future[None]


@dataclass(frozen=True, slots=True)
class _SegmentBarrier:
    generation_id: GenerationId
    turn_id: TurnId
    segment: SpeechSegment
    synthesized_sample_count: int


@dataclass(frozen=True, slots=True)
class _PlayedPrefix:
    generation_id: GenerationId
    segment: SpeechSegment
    sample_count: int
    content: str | None
    accuracy: PlaybackAccuracy


type _PlaybackItem = _AudioItem | _SegmentBarrier | _PlaybackBarrier
type _GenerationOperation = SynthesizeSegment | FinishGeneration


class _OutboundQueue:
    def __init__(
        self,
        audio_format: AudioFormat,
        capacity_ms: int,
        report_depth: Callable[[int], None],
    ) -> None:
        self._format = audio_format
        self._capacity_samples = audio_format.sample_rate_hz * capacity_ms // 1_000
        self._items: deque[_PlaybackItem] = deque()
        self._sample_count = 0
        self._condition = asyncio.Condition()
        self._report_depth = report_depth

    async def put(self, item: _PlaybackItem) -> None:
        sample_count = item.frame.sample_count if isinstance(item, _AudioItem) else 0
        if sample_count > self._capacity_samples:
            raise ValueError("outbound audio frame exceeds queue capacity")
        async with self._condition:
            await self._condition.wait_for(
                lambda: self._sample_count + sample_count <= self._capacity_samples
            )
            self._items.append(item)
            self._sample_count += sample_count
            self._report_depth(self._sample_count)
            self._condition.notify_all()

    async def get(self) -> _PlaybackItem:
        async with self._condition:
            await self._condition.wait_for(lambda: bool(self._items))
            item = self._items.popleft()
            if isinstance(item, _AudioItem):
                self._sample_count -= item.frame.sample_count
            self._report_depth(self._sample_count)
            self._condition.notify_all()
            return item

    async def clear(self) -> None:
        async with self._condition:
            while self._items:
                item = self._items.popleft()
                if isinstance(item, _PlaybackBarrier) and not item.completed.done():
                    item.completed.set_result(None)
            self._sample_count = 0
            self._report_depth(0)
            self._condition.notify_all()


class PlaybackRuntime:
    def __init__(
        self,
        session_id: SessionId,
        output_format: AudioFormat,
        queue_capacity_ms: int,
        operation_timeout_ms: int,
        operation_capacity: int,
        tts: TTSSession,
        transport: MediaTransport,
        ledger: LedgerStore,
        clock: Clock,
        identifiers: IdentifierSource,
        report_termination: Callable[[GenerationTerminated], Awaitable[None]],
        emit_effect: Callable[[EmitGenerationOutcome], None],
        telemetry: Telemetry = NO_OP_TELEMETRY,
    ) -> None:
        self._session_id = session_id
        self._output_format = output_format
        self._operation_timeout_ns = operation_timeout_ms * 1_000_000
        self._tts = tts
        self._transport = transport
        self._ledger = ledger
        self._clock = clock
        self._identifiers = identifiers
        self._report_termination = report_termination
        self._emit_effect = emit_effect
        self._telemetry = TelemetryEmitter(
            telemetry, clock, context=(("session_id", str(session_id)),)
        )
        self._operations: asyncio.Queue[_GenerationOperation] = asyncio.Queue(operation_capacity)
        self._outbound = _OutboundQueue(output_format, queue_capacity_ms, self._record_queue_depth)
        self._generation_idle = asyncio.Event()
        self._generation_idle.set()
        self._active_generation_id: GenerationId | None = None
        self._active_turn_id: TurnId | None = None
        self._active_tts: TTSGeneration | None = None
        self._active_send: asyncio.Task[None] | None = None
        self._active_send_generation_id: GenerationId | None = None
        self._active_send_item: _AudioItem | None = None
        self._played_prefix: _PlayedPrefix | None = None
        self._epoch = 0
        self._pending_commit_at_ns: int | None = None
        self._response_commit_at_ns: int | None = None

    def note_utterance_commit(self, timestamp_ns: int) -> None:
        self._pending_commit_at_ns = timestamp_ns

    async def apply(
        self,
        effect: (
            StartGeneration
            | CancelGeneration
            | InterruptGeneration
            | SynthesizeSegment
            | FinishGeneration
        ),
    ) -> None:
        if isinstance(effect, StartGeneration):
            self._active_generation_id = effect.generation_id
            self._active_turn_id = effect.turn_id
            self._played_prefix = None
            self._response_commit_at_ns = self._pending_commit_at_ns
            self._pending_commit_at_ns = None
            self._epoch += 1
            self._telemetry.metric("voicepatch_generations_started_total", MetricKind.COUNTER, 1)
            return
        if isinstance(effect, InterruptGeneration):
            await self._interrupt(effect)
            return
        if isinstance(effect, CancelGeneration):
            await self._cancel(effect)
            return
        if isinstance(effect, FinishGeneration):
            self._telemetry.log("generation.finish_requested", LogLevel.INFO)
        await self._operations.put(effect)

    async def shutdown(self) -> None:
        if self._active_generation_id is None or self._active_turn_id is None:
            return
        await self._cancel(
            CancelGeneration(
                self._active_generation_id,
                self._active_turn_id,
                GenerationOutcome.CANCELLED,
            )
        )

    async def wait_generation_idle(self) -> None:
        await self._generation_idle.wait()

    async def run_generation_worker(self) -> None:
        while True:
            operation = await self._operations.get()
            self._generation_idle.clear()
            try:
                if isinstance(operation, SynthesizeSegment):
                    await self._synthesize(operation)
                else:
                    await self._finish(operation)
            finally:
                self._generation_idle.set()

    async def run_playback_worker(self) -> None:
        while True:
            item = await self._outbound.get()
            if isinstance(item, _PlaybackBarrier):
                if not item.completed.done():
                    item.completed.set_result(None)
                continue
            if isinstance(item, _SegmentBarrier):
                if (
                    item.generation_id == self._active_generation_id
                    and item.synthesized_sample_count > 0
                ):
                    self._played_prefix = _PlayedPrefix(
                        generation_id=item.generation_id,
                        segment=item.segment,
                        sample_count=item.synthesized_sample_count,
                        content=item.segment.content,
                        accuracy=PlaybackAccuracy.SEGMENT_BOUNDARY,
                    )
                    self._telemetry.trace_event(
                        "voicepatch.playback.segment",
                        (("accuracy", PlaybackAccuracy.SEGMENT_BOUNDARY.value),),
                    )
                continue
            if item.generation_id != self._active_generation_id:
                self._telemetry.metric(
                    "voicepatch_late_audio_frames_total",
                    MetricKind.COUNTER,
                    1,
                    attributes=(("source", "outbound_queue"),),
                )
                continue
            send_task = asyncio.create_task(self._transport.send_audio(item.frame))
            self._active_send = send_task
            self._active_send_generation_id = item.generation_id
            self._active_send_item = item
            try:
                await self._run_operation(send_task)
            except asyncio.CancelledError:
                if item.generation_id != self._active_generation_id:
                    continue
                raise
            except DeadlineExceeded:
                await self._fail_generation(
                    item.generation_id,
                    ErrorCode.DEADLINE_EXCEEDED,
                    "media transport deadline exceeded",
                )
                continue
            except Exception:
                await self._fail_generation(
                    item.generation_id,
                    ErrorCode.UNAVAILABLE,
                    "media transport failed",
                )
                continue
            finally:
                if self._active_send is send_task:
                    self._active_send = None
                    self._active_send_generation_id = None
                    self._active_send_item = None
            if item.generation_id != self._active_generation_id:
                continue
            commit_at_ns = self._response_commit_at_ns
            if commit_at_ns is not None:
                self._response_commit_at_ns = None
                sent_at_ns = self._clock.monotonic_ns()
                self._telemetry.metric(
                    "voicepatch_commit_to_first_audio_ms",
                    MetricKind.HISTOGRAM,
                    (sent_at_ns - commit_at_ns) / 1_000_000,
                    unit="ms",
                )
                self._telemetry.trace("voicepatch.response.first_audio", commit_at_ns, sent_at_ns)
            self._played_prefix = _PlayedPrefix(
                generation_id=item.generation_id,
                segment=item.segment,
                sample_count=item.cumulative_sample_count,
                content=None,
                accuracy=PlaybackAccuracy.ESTIMATED_PLAYHEAD,
            )
            self._telemetry.metric(
                "voicepatch_playback_samples_total",
                MetricKind.COUNTER,
                item.frame.sample_count,
                unit="samples",
            )
            await self._record(item, PlaybackStage.SENT, item.cumulative_sample_count)
            await self._record(
                item,
                PlaybackStage.ESTIMATED_PLAYED,
                item.cumulative_sample_count,
                played=item.cumulative_sample_count,
            )

    async def _synthesize(self, effect: SynthesizeSegment) -> None:
        if effect.generation_id != self._active_generation_id:
            return
        epoch = self._epoch
        await self._run_operation(
            self._ledger.append(
                PlaybackLedgerRecord(
                    session_id=self._session_id,
                    turn_id=effect.turn_id,
                    generation_id=effect.generation_id,
                    segment=effect.segment,
                    stage=PlaybackStage.GENERATED,
                    recorded_at_ns=self._clock.monotonic_ns(),
                )
            )
        )
        generation: TTSGeneration | None = None
        synthesized = 0
        started_at_ns = self._clock.monotonic_ns()
        first_audio_recorded = False
        try:
            generation = await self._run_operation(
                self._tts.start_generation(
                    TTSRequest(
                        generation_id=effect.generation_id,
                        turn_id=effect.turn_id,
                        segment=effect.segment,
                        output_format=self._output_format,
                    )
                )
            )
            self._active_tts = generation
            audio = generation.audio()
            while (frame := await self._run_operation(anext(audio, None))) is not None:
                if epoch != self._epoch or effect.generation_id != self._active_generation_id:
                    self._telemetry.metric(
                        "voicepatch_late_audio_frames_total",
                        MetricKind.COUNTER,
                        1,
                        attributes=(("source", "tts"),),
                    )
                    return
                self._validate_frame(frame)
                if not first_audio_recorded:
                    first_audio_recorded = True
                    self._telemetry.metric(
                        "voicepatch_tts_first_audio_ms",
                        MetricKind.HISTOGRAM,
                        (self._clock.monotonic_ns() - started_at_ns) / 1_000_000,
                        unit="ms",
                    )
                synthesized += frame.sample_count
                item = _AudioItem(
                    effect.generation_id,
                    effect.turn_id,
                    effect.segment,
                    frame,
                    synthesized,
                )
                await self._record(item, PlaybackStage.SYNTHESIZED, synthesized)
                await self._run_operation(self._outbound.put(item))
                await self._record(item, PlaybackStage.QUEUED, synthesized)
            if epoch == self._epoch and effect.generation_id == self._active_generation_id:
                await self._run_operation(
                    self._outbound.put(
                        _SegmentBarrier(
                            effect.generation_id,
                            effect.turn_id,
                            effect.segment,
                            synthesized,
                        )
                    )
                )
                self._telemetry.trace(
                    "voicepatch.tts.segment",
                    started_at_ns,
                    self._clock.monotonic_ns(),
                )
        except DeadlineExceeded:
            await self._fail_generation(
                effect.generation_id,
                ErrorCode.DEADLINE_EXCEEDED,
                "playback operation deadline exceeded",
            )
        except Exception:
            await self._fail_generation(
                effect.generation_id,
                ErrorCode.UNAVAILABLE,
                "speech synthesis failed",
            )
        finally:
            if self._active_tts is generation:
                self._active_tts = None
            if generation is not None:
                await self._run_operation(generation.aclose())

    async def _finish(self, effect: FinishGeneration) -> None:
        if effect.generation_id != self._active_generation_id:
            return
        completed = asyncio.get_running_loop().create_future()
        await self._run_operation(
            self._outbound.put(_PlaybackBarrier(effect.generation_id, completed))
        )
        await self._run_operation(completed)
        if effect.generation_id == self._active_generation_id:
            self._active_generation_id = None
            self._active_turn_id = None
            await self._report_termination(
                GenerationTerminated(effect.generation_id, GenerationOutcome.COMPLETED)
            )

    async def _cancel(self, effect: CancelGeneration) -> None:
        self._epoch += 1
        active_tts = self._active_tts
        self._active_generation_id = None
        self._active_turn_id = None
        self._telemetry.metric(
            "voicepatch_cancellations_total",
            MetricKind.COUNTER,
            1,
            attributes=(("reason", effect.outcome.value),),
        )
        if active_tts is not None:
            await self._run_operation(active_tts.cancel())
        await self._outbound.clear()
        self._drain_operations()
        if effect.outcome is GenerationOutcome.REPLACED:
            self._emit_effect(
                EmitGenerationOutcome(
                    effect.generation_id,
                    effect.turn_id,
                    effect.outcome,
                    None,
                )
            )
        else:
            await self._report_termination(
                GenerationTerminated(effect.generation_id, effect.outcome)
            )

    async def _interrupt(self, effect: InterruptGeneration) -> None:
        if effect.generation_id != self._active_generation_id:
            return
        self._epoch += 1
        confirmed_at_ns = (
            self._clock.monotonic_ns() if effect.confirmed_at_ns is None else effect.confirmed_at_ns
        )
        active_tts = self._active_tts
        completed_send_item = self._completed_send_item(effect.generation_id)
        self._active_generation_id = None
        self._active_turn_id = None
        await self._outbound.clear()
        self._drain_operations()
        operations: list[Awaitable[None]] = [self._break_playback(confirmed_at_ns)]
        if active_tts is not None:
            operations.append(active_tts.cancel())
        if (
            self._active_send is not None
            and self._active_send_generation_id == effect.generation_id
        ):
            operations.append(self._cancel_send(self._active_send))
        results = await asyncio.gather(
            *(self._capture_operation(operation) for operation in operations)
        )
        failure = next((result for result in results if result is not None), None)
        if failure is not None:
            code = (
                ErrorCode.DEADLINE_EXCEEDED
                if isinstance(failure, DeadlineExceeded)
                else ErrorCode.UNAVAILABLE
            )
            await self._report_failure(effect.generation_id, code, "playback interruption failed")
            return
        self._telemetry.metric(
            "voicepatch_cancellations_total",
            MetricKind.COUNTER,
            1,
            attributes=(("reason", "barge_in"),),
        )
        self._telemetry.log("playback.interrupted", LogLevel.INFO)
        prefix = self._played_prefix
        if completed_send_item is not None and (
            prefix is None
            or prefix.segment.segment_id != completed_send_item.segment.segment_id
            or prefix.sample_count < completed_send_item.cumulative_sample_count
        ):
            prefix = _PlayedPrefix(
                generation_id=completed_send_item.generation_id,
                segment=completed_send_item.segment,
                sample_count=completed_send_item.cumulative_sample_count,
                content=None,
                accuracy=PlaybackAccuracy.ESTIMATED_PLAYHEAD,
            )
            await self._record(
                completed_send_item,
                PlaybackStage.SENT,
                completed_send_item.cumulative_sample_count,
            )
            await self._record(
                completed_send_item,
                PlaybackStage.ESTIMATED_PLAYED,
                completed_send_item.cumulative_sample_count,
                played=completed_send_item.cumulative_sample_count,
            )
        interruption = PlaybackInterruption()
        if prefix is not None and prefix.generation_id == effect.generation_id:
            interruption = PlaybackInterruption(
                played_segment_id=prefix.segment.segment_id,
                played_content=prefix.content,
                played_sample_count=prefix.sample_count,
                accuracy=prefix.accuracy,
            )
        await self._report_termination(
            GenerationTerminated(
                effect.generation_id,
                GenerationOutcome.CANCELLED,
                interruption=interruption,
            )
        )

    async def _break_playback(self, confirmed_at_ns: int) -> None:
        await self._transport.break_playback()
        stopped_at_ns = self._clock.monotonic_ns()
        self._telemetry.metric(
            "voicepatch_barge_in_stop_ms",
            MetricKind.HISTOGRAM,
            (stopped_at_ns - confirmed_at_ns) / 1_000_000,
            unit="ms",
        )
        self._telemetry.trace("voicepatch.playback.break", confirmed_at_ns, stopped_at_ns)
        self._telemetry.log("playback.break_sent", LogLevel.INFO)

    async def _fail_generation(
        self,
        generation_id: GenerationId,
        code: ErrorCode,
        message: str,
    ) -> None:
        if generation_id != self._active_generation_id:
            return
        self._epoch += 1
        active_tts = self._active_tts
        self._active_generation_id = None
        self._active_turn_id = None
        if active_tts is not None:
            await self._run_operation(active_tts.cancel())
        await self._outbound.clear()
        self._drain_operations()
        await self._report_failure(generation_id, code, message)

    async def _report_failure(
        self,
        generation_id: GenerationId,
        code: ErrorCode,
        message: str,
    ) -> None:
        attributes: TelemetryAttributes = (("code", code.value),)
        self._telemetry.metric(
            "voicepatch_adapter_errors_total",
            MetricKind.COUNTER,
            1,
            attributes=(("adapter", "playback"), ("operation", "generation"), *attributes),
        )
        timestamp_ns = self._clock.monotonic_ns()
        self._telemetry.trace(
            "voicepatch.playback_error",
            timestamp_ns,
            timestamp_ns,
            status=TraceStatus.ERROR,
            attributes=attributes,
        )
        self._telemetry.log("playback.error", LogLevel.ERROR, attributes)
        await self._report_termination(
            GenerationTerminated(
                generation_id,
                GenerationOutcome.FAILED,
                ErrorInfo(
                    error_id=ErrorId(self._identifiers.next_uuid()),
                    code=code,
                    message=message,
                    scope=ErrorScope.GENERATION,
                    retryable=False,
                ),
            )
        )

    async def _capture_operation(self, operation: Awaitable[None]) -> Exception | None:
        try:
            await self._run_operation(operation)
        except Exception as error:
            return error
        return None

    async def _cancel_send(self, task: asyncio.Task[None]) -> None:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    def _completed_send_item(self, generation_id: GenerationId) -> _AudioItem | None:
        task = self._active_send
        item = self._active_send_item
        if (
            task is None
            or item is None
            or item.generation_id != generation_id
            or not task.done()
            or task.cancelled()
            or task.exception() is not None
        ):
            return None
        return item

    def _record_queue_depth(self, sample_count: int) -> None:
        self._telemetry.metric(
            "voicepatch_audio_queue_depth_samples",
            MetricKind.HISTOGRAM,
            sample_count,
            unit="samples",
            attributes=(("queue", "outbound_audio"),),
        )

    async def _record(
        self,
        item: _AudioItem,
        stage: PlaybackStage,
        samples: int,
        *,
        played: int = 0,
    ) -> None:
        await self._run_operation(
            self._ledger.append(
                PlaybackLedgerRecord(
                    session_id=self._session_id,
                    turn_id=item.turn_id,
                    generation_id=item.generation_id,
                    segment=item.segment,
                    stage=stage,
                    recorded_at_ns=self._clock.monotonic_ns(),
                    audio_sample_count=samples,
                    sent_sample_count=samples
                    if stage in (PlaybackStage.SENT, PlaybackStage.ESTIMATED_PLAYED)
                    else 0,
                    played_sample_count=played,
                    accuracy=(
                        PlaybackAccuracy.ESTIMATED_PLAYHEAD
                        if stage is PlaybackStage.ESTIMATED_PLAYED
                        else PlaybackAccuracy.UNKNOWN
                    ),
                )
            )
        )

    def _validate_frame(self, frame: AudioFrame) -> None:
        if (
            frame.sample_rate_hz != self._output_format.sample_rate_hz
            or frame.channels != self._output_format.channels
            or frame.sample_format is not self._output_format.sample_format
        ):
            raise ValueError("TTS audio format does not match session output format")

    def _drain_operations(self) -> None:
        while not self._operations.empty():
            self._operations.get_nowait()

    async def _run_operation[T](self, operation: Awaitable[T]) -> T:
        return await run_with_deadline(
            operation,
            clock=self._clock,
            deadline=Deadline.after(self._clock, self._operation_timeout_ns),
        )


__all__ = ("PlaybackRuntime",)
