import asyncio
import contextlib
from collections.abc import Awaitable, Collection
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

from voicepatch.contracts import (
    BackendCommand,
    BackendEvent,
    BackendSubscription,
    CommandResult,
    ErrorCode,
    ErrorId,
    ErrorInfo,
    ErrorScope,
    EventId,
    GenerationOutcomeEvent,
    NegotiatedCapabilities,
    PlaybackOutcomeEvent,
    SessionClosedEvent,
    SessionContext,
    SessionOutcome,
    SessionStartedEvent,
    TranscriptEvent,
    TranscriptKind,
    UserSpeechPausedEvent,
    UserSpeechResumedEvent,
    UserSpeechStartedEvent,
    UserTranscriptPartialEvent,
    UserUtteranceCommittedEvent,
    UtteranceId,
)
from voicepatch.observability import NO_OP_TELEMETRY, TelemetryEmitter
from voicepatch.ports import (
    BackendProvider,
    BackendSession,
    Clock,
    EventJournal,
    IdentifierSource,
    LedgerStore,
    LogLevel,
    MediaTransport,
    MetricKind,
    PersistenceLease,
    PersistenceUnavailable,
    STTProvider,
    STTSession,
    Telemetry,
    TelemetryAttributes,
    TraceStatus,
    TTSProvider,
    TTSSession,
    VADProvider,
    VADSession,
)
from voicepatch.turntaking import (
    SpeechPaused as TurnSpeechPaused,
)
from voicepatch.turntaking import (
    SpeechResumed as TurnSpeechResumed,
)
from voicepatch.turntaking import (
    SpeechStarted as TurnSpeechStarted,
)
from voicepatch.turntaking import (
    TurnEvent,
    TurnManager,
)
from voicepatch.turntaking import (
    UtteranceCommitted as TurnUtteranceCommitted,
)

from .audio_input import AudioInputFailure, InboundAudioDataPlane
from .capabilities import negotiate_subscriptions, should_emit_backend_event
from .commands import CommandProcessor
from .config import SessionRuntimeConfig
from .control_queue import BoundedControlQueue, ControlQueueFull
from .playback import PlaybackRuntime
from .reducer import (
    BackendConnected,
    CancelGeneration,
    EmitGenerationOutcome,
    EmitPlaybackOutcome,
    EmitSessionClosed,
    EmitSessionStarted,
    EmitSpeechPaused,
    EmitSpeechResumed,
    EmitSpeechStarted,
    EmitUtteranceCommitted,
    FinishGeneration,
    GenerationTerminated,
    InterruptGeneration,
    ReducerEffect,
    ReducerInput,
    SessionActivated,
    SessionDrainRequested,
    SessionTerminated,
    SpeechPaused,
    SpeechResumed,
    SpeechStarted,
    StartGeneration,
    SynthesizeSegment,
    UtteranceCommitted,
    UtteranceTranscript,
    reduce_session,
)
from .state import OutputPhase, SessionLifecycle, SessionState, UserSpeechPhase
from .timing import Deadline, DeadlineExceeded, run_with_deadline
from .transcripts import TranscriptAssembler, TranscriptBufferFull


@dataclass(frozen=True, slots=True)
class SessionRuntimeDependencies:
    transport: MediaTransport
    backend_provider: BackendProvider
    vad_provider: VADProvider
    stt_provider: STTProvider
    tts_provider: TTSProvider
    ledger_store: LedgerStore
    event_journal: EventJournal
    clock: Clock
    identifiers: IdentifierSource
    telemetry: Telemetry = NO_OP_TELEMETRY
    persistence: PersistenceLease | None = None


@dataclass(frozen=True, slots=True)
class _SessionHandles:
    backend: BackendSession
    vad: VADSession
    stt: STTSession
    tts: TTSSession


@dataclass(frozen=True, slots=True)
class _ShutdownRequested:
    termination: SessionTerminated


@dataclass(frozen=True, slots=True)
class _RecordCommand:
    command: BackendCommand


@dataclass(frozen=True, slots=True)
class _SendCommandResult:
    result: CommandResult


@dataclass(frozen=True, slots=True)
class _EmitTranscriptPartial:
    utterance_id: UtteranceId
    transcript: TranscriptEvent


@dataclass(frozen=True, slots=True)
class _StartSTTRecognitionEpoch:
    pass


type _RuntimeEffect = (
    ReducerEffect
    | _RecordCommand
    | _SendCommandResult
    | _EmitTranscriptPartial
    | _StartSTTRecognitionEpoch
)


@dataclass(frozen=True, slots=True)
class _EffectSucceeded:
    effect: _RuntimeEffect


@dataclass(frozen=True, slots=True)
class _EffectFailed:
    effect: _RuntimeEffect
    error: Exception


@dataclass(frozen=True, slots=True)
class _TurnEventReceived:
    event: TurnEvent


@dataclass(frozen=True, slots=True)
class _TranscriptReceived:
    event: TranscriptEvent


@dataclass(frozen=True, slots=True)
class _STTDiscontinuity:
    pass


@dataclass(frozen=True, slots=True)
class _BackendCommandReceived:
    command: BackendCommand


@dataclass(frozen=True, slots=True)
class _StopEffects:
    pass


type _ControlMessage = (
    ReducerInput
    | _ShutdownRequested
    | _EffectSucceeded
    | _EffectFailed
    | _TurnEventReceived
    | _TranscriptReceived
    | _STTDiscontinuity
    | _BackendCommandReceived
)
type _EffectMessage = _RuntimeEffect | _StopEffects


@dataclass(frozen=True, slots=True)
class _ControlEnvelope:
    message: _ControlMessage
    enqueued_at_ns: int


@dataclass(frozen=True, slots=True)
class _EffectEnvelope:
    message: _EffectMessage
    enqueued_at_ns: int


class SessionRuntimeError(RuntimeError):
    pass


class SessionStartupError(SessionRuntimeError):
    pass


class SessionEffectError(SessionRuntimeError):
    pass


class SessionRuntime:
    def __init__(
        self,
        context: SessionContext,
        negotiated_capabilities: NegotiatedCapabilities,
        config: SessionRuntimeConfig,
        dependencies: SessionRuntimeDependencies,
        subscriptions: Collection[BackendSubscription] = (),
    ) -> None:
        self._context = context
        self._negotiated_capabilities = negotiated_capabilities
        self._config = config
        self._dependencies = dependencies
        self._subscriptions = negotiate_subscriptions(
            subscriptions,
            negotiated_capabilities,
        )
        self._telemetry = TelemetryEmitter(
            dependencies.telemetry,
            dependencies.clock,
            context=(("session_id", str(context.session_id)),),
        )
        self._state = SessionState.initial(context.session_id)
        self._control_queue = BoundedControlQueue[_ControlEnvelope](config.control_queue_capacity)
        self._effect_queue = BoundedControlQueue[_EffectEnvelope](config.control_queue_capacity)
        self._transcripts = TranscriptAssembler(config.transcript_buffer_capacity_chars)
        self._commands = CommandProcessor(
            config.command_result_cache_capacity,
            dependencies.clock,
            dependencies.identifiers,
        )
        self._playback: PlaybackRuntime | None = None
        self._handles: _SessionHandles | None = None
        self._pending_shutdown: SessionTerminated | None = None
        self._started = asyncio.Event()
        self._draining = asyncio.Event()
        self._finished = asyncio.Event()
        self._run_called = False
        self._running = False
        self._shutdown_requested = False
        self._run_started_at_ns: int | None = None
        self._first_backend_command_received = False
        self._backend_available = True

    @property
    def state(self) -> SessionState:
        return self._state

    @property
    def running(self) -> bool:
        return self._running

    async def wait_started(self) -> None:
        if self._started.is_set():
            return
        started = asyncio.create_task(self._started.wait())
        finished = asyncio.create_task(self._finished.wait())
        try:
            done, _ = await asyncio.wait(
                (started, finished),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if finished in done and not self._started.is_set():
                raise SessionStartupError("session ended before startup completed")
        finally:
            await _cancel_and_wait(started)
            await _cancel_and_wait(finished)

    async def request_shutdown(
        self,
        outcome: SessionOutcome = SessionOutcome.COMPLETED,
        error: ErrorInfo | None = None,
    ) -> None:
        if not self._running or self._finished.is_set():
            raise RuntimeError("session runtime is not running")
        if self._shutdown_requested:
            raise RuntimeError("session shutdown is already requested")
        termination = SessionTerminated(outcome=outcome, error=error)
        self._shutdown_requested = True
        await self._put_control(_ShutdownRequested(termination))

    async def run(self) -> SessionState:
        if self._run_called:
            raise RuntimeError("session runtime can only run once")
        self._run_called = True
        self._running = True
        self._run_started_at_ns = self._dependencies.clock.monotonic_ns()
        self._telemetry.metric("voicepatch_sessions_active", MetricKind.UP_DOWN_COUNTER, 1)
        self._telemetry.log("session.run_started", LogLevel.INFO)
        stack = AsyncExitStack()
        await stack.__aenter__()
        session_tasks_completed = False
        try:
            stack.push_async_callback(self._dependencies.transport.aclose)
            self._handles = await self._open_handles(stack)
            if self._dependencies.persistence is None:
                stack.push_async_callback(
                    self._dependencies.ledger_store.flush,
                    self._context.session_id,
                )
                stack.push_async_callback(
                    self._dependencies.event_journal.flush,
                    self._context.session_id,
                )
            await self._run_session_tasks()
            session_tasks_completed = True
            return self._state
        finally:
            try:
                await run_with_deadline(
                    stack.aclose(),
                    clock=self._dependencies.clock,
                    deadline=Deadline.after(
                        self._dependencies.clock,
                        self._config.shutdown_timeout_ms * 1_000_000,
                    ),
                )
            finally:
                ended_at_ns = self._dependencies.clock.monotonic_ns()
                outcome = (
                    self._state.terminal_outcome.value
                    if session_tasks_completed and self._state.terminal_outcome is not None
                    else "failed"
                )
                status = (
                    TraceStatus.OK
                    if session_tasks_completed
                    and self._state.terminal_outcome is not SessionOutcome.FAILED
                    and self._state.lifecycle is SessionLifecycle.TERMINATED
                    else TraceStatus.ERROR
                )
                self._telemetry.trace(
                    "voicepatch.session",
                    self._require_run_started_at_ns(),
                    ended_at_ns,
                    status=status,
                    attributes=(("outcome", outcome),),
                )
                self._telemetry.metric("voicepatch_sessions_active", MetricKind.UP_DOWN_COUNTER, -1)
                self._telemetry.metric(
                    "voicepatch_sessions_total",
                    MetricKind.COUNTER,
                    1,
                    attributes=(("outcome", outcome),),
                )
                self._telemetry.metric(
                    "voicepatch_session_duration_ms",
                    MetricKind.HISTOGRAM,
                    (ended_at_ns - self._require_run_started_at_ns()) / 1_000_000,
                    unit="ms",
                    attributes=(("outcome", outcome),),
                )
                self._telemetry.log(
                    "session.run_finished",
                    LogLevel.INFO if status is TraceStatus.OK else LogLevel.ERROR,
                    (("outcome", outcome),),
                )
                self._running = False
                self._finished.set()

    async def _open_handles(self, stack: AsyncExitStack) -> _SessionHandles:
        try:
            backend = await self._run_operation(
                self._dependencies.backend_provider.open_session(
                    self._context,
                    self._negotiated_capabilities,
                )
            )
            stack.push_async_callback(backend.aclose)
            vad = await self._run_operation(
                self._dependencies.vad_provider.open_session(
                    self._context,
                    self._config.input_audio_format,
                )
            )
            stack.push_async_callback(vad.aclose)
            stt = await self._run_operation(
                self._dependencies.stt_provider.open_session(
                    self._context,
                    self._config.input_audio_format,
                )
            )
            stack.push_async_callback(stt.aclose)
            tts = await self._run_operation(
                self._dependencies.tts_provider.open_session(self._context)
            )
            stack.push_async_callback(tts.aclose)
        except Exception as error:
            self._adapter_error("runtime", "open_handles", ErrorCode.UNAVAILABLE)
            raise SessionStartupError("could not open session handles") from error
        return _SessionHandles(backend=backend, vad=vad, stt=stt, tts=tts)

    async def _run_session_tasks(self) -> None:
        handles = self._require_handles()
        turn_manager = TurnManager(
            self._config.input_audio_format,
            self._dependencies.identifiers,
            start_threshold=self._config.vad_start_threshold,
            end_threshold=self._config.vad_end_threshold,
            start_confirmation_ms=self._config.speech_start_confirmation_ms,
            pause_notification_ms=self._config.pause_notification_ms,
            utterance_endpoint_ms=self._config.utterance_endpoint_ms,
            pre_roll_ms=self._config.pre_roll_ms,
        )
        audio_input = InboundAudioDataPlane(
            self._dependencies.transport,
            handles.vad,
            handles.stt,
            self._config,
            self._dependencies.clock,
            turn_manager,
            self._report_audio_input_failure,
            self._report_turn_event,
            self._report_stt_discontinuity,
            lambda: self._state.output.phase is not OutputPhase.IDLE,
            self._dependencies.telemetry,
        )
        self._playback = PlaybackRuntime(
            self._context.session_id,
            self._config.output_audio_format,
            self._config.outbound_audio_queue_capacity_ms,
            self._config.operation_timeout_ms,
            self._config.control_queue_capacity,
            handles.tts,
            self._dependencies.transport,
            self._dependencies.ledger_store,
            self._dependencies.clock,
            self._dependencies.identifiers,
            self._report_generation_termination,
            self._enqueue_effect,
            self._dependencies.telemetry,
        )
        try:
            async with asyncio.TaskGroup() as task_group:
                control = task_group.create_task(
                    self._run_control_actor(),
                    name=f"voicepatch:{self._context.session_id}:control",
                )
                effects = task_group.create_task(
                    self._run_effect_executor(),
                    name=f"voicepatch:{self._context.session_id}:effects",
                )
                reader = task_group.create_task(
                    audio_input.read_transport(),
                    name=f"voicepatch:{self._context.session_id}:audio-reader",
                )
                vad = task_group.create_task(
                    audio_input.process_vad(),
                    name=f"voicepatch:{self._context.session_id}:vad",
                )
                stt = task_group.create_task(
                    audio_input.process_stt(),
                    name=f"voicepatch:{self._context.session_id}:stt",
                )
                transcript_events = task_group.create_task(
                    self._read_stt_events(handles.stt),
                    name=f"voicepatch:{self._context.session_id}:stt-events",
                )
                backend_commands = task_group.create_task(
                    self._read_backend_commands(handles.backend),
                    name=f"voicepatch:{self._context.session_id}:backend-commands",
                )
                generation_worker = task_group.create_task(
                    self._playback.run_generation_worker(),
                    name=f"voicepatch:{self._context.session_id}:generation",
                )
                playback_worker = task_group.create_task(
                    self._playback.run_playback_worker(),
                    name=f"voicepatch:{self._context.session_id}:playback",
                )
                draining = task_group.create_task(
                    self._draining.wait(),
                    name=f"voicepatch:{self._context.session_id}:draining",
                )
                persistence = self._dependencies.persistence
                persistence_monitor = (
                    task_group.create_task(
                        self._watch_persistence(persistence),
                        name=f"voicepatch:{self._context.session_id}:persistence",
                    )
                    if persistence is not None
                    else None
                )
                await asyncio.wait(
                    (control, draining),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                await _cancel_and_wait(draining)
                reader.cancel()
                await _cancel_and_wait(reader)
                backend_commands.cancel()
                await _cancel_and_wait(backend_commands)
                await self._require_playback().shutdown()
                await run_with_deadline(
                    asyncio.gather(
                        vad,
                        stt,
                        transcript_events,
                        control,
                        effects,
                        self._require_playback().wait_generation_idle(),
                    ),
                    clock=self._dependencies.clock,
                    deadline=Deadline.after(
                        self._dependencies.clock,
                        self._config.shutdown_timeout_ms * 1_000_000,
                    ),
                )
                generation_worker.cancel()
                playback_worker.cancel()
                await _cancel_and_wait(generation_worker)
                await _cancel_and_wait(playback_worker)
                if persistence_monitor is not None:
                    await _cancel_and_wait(persistence_monitor)
        except* Exception as errors:
            raise SessionRuntimeError("session task failed") from errors

    async def _report_audio_input_failure(self, failure: AudioInputFailure) -> None:
        error = ErrorInfo(
            error_id=ErrorId(self._dependencies.identifiers.next_uuid()),
            code=failure.code,
            message=failure.message,
            scope=ErrorScope.SESSION,
            retryable=failure.code is ErrorCode.UNAVAILABLE,
        )
        self._adapter_error("media", "input", failure.code)
        await self._put_control(
            _ShutdownRequested(SessionTerminated(outcome=SessionOutcome.FAILED, error=error))
        )

    async def _report_turn_event(self, event: TurnEvent) -> None:
        await self._put_control(_TurnEventReceived(event))

    async def _report_stt_discontinuity(self) -> None:
        await self._put_control(_STTDiscontinuity())

    async def _read_stt_events(self, stt: STTSession) -> None:
        async for event in stt.events():
            await self._put_control(_TranscriptReceived(event))

    async def _read_backend_commands(self, backend: BackendSession) -> None:
        try:
            async for command in backend.commands():
                await self._put_control(_BackendCommandReceived(command))
        except asyncio.CancelledError:
            raise
        except Exception:
            await self._report_backend_termination()
            return

    async def _report_backend_termination(self) -> None:
        self._backend_available = False
        await self._put_control(
            _ShutdownRequested(
                SessionTerminated(
                    outcome=SessionOutcome.FAILED,
                    error=ErrorInfo(
                        error_id=ErrorId(self._dependencies.identifiers.next_uuid()),
                        code=ErrorCode.UNAVAILABLE,
                        message="backend command stream terminated",
                        scope=ErrorScope.SESSION,
                        retryable=True,
                    ),
                )
            )
        )

    async def _report_generation_termination(self, event: GenerationTerminated) -> None:
        await self._put_control(event)

    async def _watch_persistence(self, persistence: PersistenceLease) -> None:
        await persistence.wait_failed()
        await self._put_control(
            _ShutdownRequested(SessionTerminated(SessionOutcome.FAILED, self._persistence_error()))
        )

    def _persistence_error(self) -> ErrorInfo:
        return ErrorInfo(
            error_id=ErrorId(self._dependencies.identifiers.next_uuid()),
            code=ErrorCode.UNAVAILABLE,
            message="required persistence is unavailable",
            scope=ErrorScope.SESSION,
            retryable=False,
        )

    async def _run_control_actor(self) -> None:
        self._apply(BackendConnected())
        self._apply(SessionActivated())
        while True:
            envelope = await self._control_queue.get()
            self._record_queue_dequeue(
                "control", envelope.enqueued_at_ns, self._control_queue.qsize()
            )
            message = envelope.message
            if isinstance(message, _EffectFailed):
                code = (
                    ErrorCode.DEADLINE_EXCEEDED
                    if isinstance(message.error, DeadlineExceeded)
                    else ErrorCode.INTERNAL
                )
                self._adapter_error("runtime", type(message.effect).__name__, code)
                raise SessionEffectError("session effect failed") from message.error
            if isinstance(message, _EffectSucceeded):
                if isinstance(message.effect, EmitSessionStarted):
                    self._started.set()
                if isinstance(message.effect, EmitSessionClosed):
                    self._enqueue_effect(_StopEffects())
                    return
                continue
            if isinstance(message, _TurnEventReceived):
                self._apply_turn_event(message.event, envelope.enqueued_at_ns)
                self._maybe_terminate()
                continue
            if isinstance(message, _TranscriptReceived):
                try:
                    accepted = self._transcripts.accept(message.event)
                except TranscriptBufferFull:
                    self._start_shutdown(
                        SessionTerminated(
                            outcome=SessionOutcome.FAILED,
                            error=ErrorInfo(
                                error_id=ErrorId(self._dependencies.identifiers.next_uuid()),
                                code=ErrorCode.RESOURCE_EXHAUSTED,
                                message="transcript buffer capacity exceeded",
                                scope=ErrorScope.SESSION,
                                retryable=False,
                            ),
                        )
                    )
                else:
                    utterance_id = self._state.user_speech.utterance_id
                    if (
                        accepted
                        and message.event.kind is TranscriptKind.PARTIAL
                        and utterance_id is not None
                        and BackendSubscription.USER_TRANSCRIPT_PARTIAL in self._subscriptions
                    ):
                        self._enqueue_effect(_EmitTranscriptPartial(utterance_id, message.event))
                continue
            if isinstance(message, _STTDiscontinuity):
                self._transcripts.start_recognition_epoch()
                continue
            if isinstance(message, _BackendCommandReceived):
                self._process_backend_command(message.command)
                continue
            if isinstance(message, _ShutdownRequested):
                self._start_shutdown(message.termination)
                continue
            self._apply(message)
            self._maybe_terminate()

    def _start_shutdown(self, termination: SessionTerminated) -> None:
        if (
            self._pending_shutdown is None
            or self._pending_shutdown.outcome is not SessionOutcome.FAILED
        ):
            self._pending_shutdown = termination
        if self._state.lifecycle is SessionLifecycle.ACTIVE:
            self._apply(SessionDrainRequested())
            self._draining.set()
        self._maybe_terminate()

    def _process_backend_command(self, command: BackendCommand) -> None:
        if not self._first_backend_command_received:
            self._first_backend_command_received = True
            self._telemetry.metric(
                "voicepatch_backend_first_command_ms",
                MetricKind.HISTOGRAM,
                (self._dependencies.clock.monotonic_ns() - self._require_run_started_at_ns())
                / 1_000_000,
                unit="ms",
            )
        resolution = self._commands.process(self._state, command)
        self._telemetry.metric(
            "voicepatch_backend_commands_total",
            MetricKind.COUNTER,
            1,
            attributes=(
                ("command", command.type),
                ("status", resolution.result.status.value),
            ),
        )
        self._enqueue_effect(_RecordCommand(command))
        previous = self._state
        self._state = resolution.state
        self._record_state_transitions(previous, self._state)
        self._enqueue_effect(_SendCommandResult(resolution.result))
        for effect in resolution.effects:
            self._enqueue_effect(effect)

    async def _run_effect_executor(self) -> None:
        while True:
            envelope = await self._effect_queue.get()
            self._record_queue_dequeue(
                "effect", envelope.enqueued_at_ns, self._effect_queue.qsize()
            )
            effect = envelope.message
            if isinstance(effect, _StopEffects):
                return
            try:
                if (
                    isinstance(effect, EmitSessionClosed)
                    and self._dependencies.persistence is not None
                ):
                    await self._execute_effect(effect, envelope.enqueued_at_ns)
                else:
                    await self._run_operation(self._execute_effect(effect, envelope.enqueued_at_ns))
            except Exception as error:
                await self._put_control(_EffectFailed(effect, error))
            else:
                await self._put_control(_EffectSucceeded(effect))

    async def _execute_effect(self, effect: _RuntimeEffect, enqueued_at_ns: int) -> None:
        handles = self._require_handles()
        if isinstance(effect, _RecordCommand):
            await self._dependencies.event_journal.append(effect.command)
            return
        if isinstance(effect, _SendCommandResult):
            if self._backend_available:
                await handles.backend.send_result(effect.result)
            await self._dependencies.event_journal.append(effect.result)
            return
        if isinstance(effect, _StartSTTRecognitionEpoch):
            await handles.stt.start_recognition_epoch()
            return
        if isinstance(
            effect,
            (
                StartGeneration,
                CancelGeneration,
                InterruptGeneration,
                SynthesizeSegment,
                FinishGeneration,
            ),
        ):
            await self._require_playback().apply(effect)
            return
        event: BackendEvent
        if isinstance(effect, EmitSessionStarted):
            event = SessionStartedEvent(
                event_id=EventId(self._dependencies.identifiers.next_uuid()),
                session_id=self._context.session_id,
                occurred_at_ns=self._dependencies.clock.monotonic_ns(),
            )
        elif isinstance(effect, EmitSessionClosed):
            event = SessionClosedEvent(
                event_id=EventId(self._dependencies.identifiers.next_uuid()),
                session_id=self._context.session_id,
                occurred_at_ns=self._dependencies.clock.monotonic_ns(),
                outcome=effect.outcome,
                error=effect.error,
            )
        elif isinstance(effect, EmitSpeechStarted):
            event = UserSpeechStartedEvent(
                event_id=EventId(self._dependencies.identifiers.next_uuid()),
                session_id=self._context.session_id,
                occurred_at_ns=self._dependencies.clock.monotonic_ns(),
                utterance_id=effect.utterance_id,
            )
        elif isinstance(effect, EmitSpeechPaused):
            event = UserSpeechPausedEvent(
                event_id=EventId(self._dependencies.identifiers.next_uuid()),
                session_id=self._context.session_id,
                occurred_at_ns=self._dependencies.clock.monotonic_ns(),
                utterance_id=effect.utterance_id,
            )
        elif isinstance(effect, EmitSpeechResumed):
            event = UserSpeechResumedEvent(
                event_id=EventId(self._dependencies.identifiers.next_uuid()),
                session_id=self._context.session_id,
                occurred_at_ns=self._dependencies.clock.monotonic_ns(),
                utterance_id=effect.utterance_id,
            )
        elif isinstance(effect, _EmitTranscriptPartial):
            event = UserTranscriptPartialEvent(
                event_id=EventId(self._dependencies.identifiers.next_uuid()),
                session_id=self._context.session_id,
                occurred_at_ns=self._dependencies.clock.monotonic_ns(),
                utterance_id=effect.utterance_id,
                text=effect.transcript.text,
                revision=effect.transcript.revision,
                stability=effect.transcript.stability,
                language=effect.transcript.language,
            )
        elif isinstance(effect, EmitUtteranceCommitted):
            self._require_playback().note_utterance_commit(enqueued_at_ns)
            event = UserUtteranceCommittedEvent(
                event_id=EventId(self._dependencies.identifiers.next_uuid()),
                session_id=self._context.session_id,
                occurred_at_ns=max(
                    effect.committed_at_ns,
                    self._dependencies.clock.monotonic_ns(),
                ),
                utterance_id=effect.utterance_id,
                text=effect.text,
                final_revision=effect.final_revision,
                speech_started_at_ns=effect.speech_started_at_ns,
                speech_ended_at_ns=effect.speech_ended_at_ns,
                language=effect.language,
            )
        elif isinstance(effect, EmitGenerationOutcome):
            event = GenerationOutcomeEvent(
                event_id=EventId(self._dependencies.identifiers.next_uuid()),
                session_id=self._context.session_id,
                occurred_at_ns=self._dependencies.clock.monotonic_ns(),
                turn_id=effect.turn_id,
                generation_id=effect.generation_id,
                outcome=effect.outcome,
                error=effect.error,
            )
            self._telemetry.metric(
                "voicepatch_generation_outcomes_total",
                MetricKind.COUNTER,
                1,
                attributes=(("outcome", effect.outcome.value),),
            )
            self._telemetry.log(
                "generation.finished",
                LogLevel.ERROR if effect.error is not None else LogLevel.INFO,
                (("outcome", effect.outcome.value),),
            )
        elif isinstance(effect, EmitPlaybackOutcome):
            event = PlaybackOutcomeEvent(
                event_id=EventId(self._dependencies.identifiers.next_uuid()),
                session_id=self._context.session_id,
                occurred_at_ns=self._dependencies.clock.monotonic_ns(),
                turn_id=effect.turn_id,
                generation_id=effect.generation_id,
                outcome=effect.outcome,
                played_segment_id=effect.played_segment_id,
                played_content=effect.played_content,
                played_sample_count=effect.played_sample_count,
                accuracy=effect.accuracy,
                error=effect.error,
            )
            self._telemetry.metric(
                "voicepatch_playback_outcomes_total",
                MetricKind.COUNTER,
                1,
                attributes=(
                    ("outcome", effect.outcome.value),
                    ("accuracy", effect.accuracy.value),
                ),
            )
        else:
            raise SessionEffectError(f"unsupported session effect: {type(effect).__name__}")
        if not should_emit_backend_event(event.type, self._subscriptions):
            return
        if isinstance(event, SessionClosedEvent) and self._dependencies.persistence is not None:
            await self._close_with_required_persistence(event, handles.backend)
            return
        if self._backend_available:
            await handles.backend.send_event(event)
        await self._dependencies.event_journal.append(event)

    async def _close_with_required_persistence(
        self, event: SessionClosedEvent, backend: BackendSession
    ) -> None:
        unavailable = False
        try:
            await self._run_operation(self._persist_session_close(event))
        except (PersistenceUnavailable, DeadlineExceeded):
            unavailable = True
            if event.outcome is not SessionOutcome.FAILED:
                event = event.model_copy(
                    update={"outcome": SessionOutcome.FAILED, "error": self._persistence_error()}
                )
        if self._backend_available:
            await self._run_operation(backend.send_event(event))
        if unavailable and self._state.terminal_outcome is not SessionOutcome.FAILED:
            raise PersistenceUnavailable("required persistence failed during session close")

    async def _persist_session_close(self, event: SessionClosedEvent) -> None:
        await self._dependencies.event_journal.append(event)
        await self._dependencies.ledger_store.flush(event.session_id)
        await self._dependencies.event_journal.flush(event.session_id)

    def _apply_turn_event(self, event: TurnEvent, observed_at_ns: int) -> None:
        if (
            self._state.lifecycle is SessionLifecycle.DRAINING
            and self._state.user_speech.phase is UserSpeechPhase.IDLE
        ):
            return
        if isinstance(event, TurnSpeechStarted):
            self._apply(SpeechStarted(event.utterance_id, event.barge_in, observed_at_ns))
            if event.barge_in:
                self._telemetry.metric("voicepatch_barge_ins_total", MetricKind.COUNTER, 1)
        elif isinstance(event, TurnSpeechPaused):
            self._apply(SpeechPaused(event.utterance_id))
        elif isinstance(event, TurnSpeechResumed):
            self._apply(SpeechResumed(event.utterance_id))
        elif isinstance(event, TurnUtteranceCommitted):
            if self._transcripts.is_duplicate_commit(event.utterance_id):
                return
            transcript = self._transcripts.commit(event)
            self._enqueue_effect(_StartSTTRecognitionEpoch())
            self._telemetry.metric("voicepatch_utterances_committed_total", MetricKind.COUNTER, 1)
            timestamp_ns = self._dependencies.clock.monotonic_ns()
            self._telemetry.trace(
                "voicepatch.utterance",
                timestamp_ns,
                timestamp_ns,
                attributes=(
                    ("has_transcript", transcript is not None),
                    (
                        "acoustic_duration_ms",
                        (event.speech_ended_at_ns - event.speech_started_at_ns) / 1_000_000,
                    ),
                ),
            )
            if transcript is None:
                self._apply(UtteranceCommitted(event.utterance_id))
            else:
                self._apply(
                    UtteranceCommitted(
                        utterance_id=transcript.utterance_id,
                        transcript=UtteranceTranscript(
                            text=transcript.text,
                            final_revision=transcript.final_revision,
                            speech_started_at_ns=transcript.speech_started_at_ns,
                            speech_ended_at_ns=transcript.speech_ended_at_ns,
                            committed_at_ns=transcript.committed_at_ns,
                            language=transcript.language,
                        ),
                    )
                )

    def _apply(self, input: ReducerInput) -> None:
        previous = self._state
        result = reduce_session(self._state, input)
        if result.rejection is not None:
            raise SessionRuntimeError(result.rejection.message)
        self._state = result.state
        self._record_state_transitions(previous, self._state)
        for effect in result.effects:
            self._enqueue_effect(effect)

    def _maybe_terminate(self) -> None:
        if self._pending_shutdown is None:
            return
        if self._state.lifecycle is not SessionLifecycle.DRAINING:
            return
        if self._state.user_speech.phase is not UserSpeechPhase.IDLE:
            return
        if self._state.output.phase is not OutputPhase.IDLE:
            return
        termination = self._pending_shutdown
        self._pending_shutdown = None
        self._apply(termination)

    def _enqueue_effect(self, effect: _EffectMessage) -> None:
        enqueued_at_ns = self._dependencies.clock.monotonic_ns()
        try:
            self._effect_queue.put_nowait(_EffectEnvelope(effect, enqueued_at_ns))
        except ControlQueueFull as error:
            self._telemetry.metric(
                "voicepatch_queue_overflows_total",
                MetricKind.COUNTER,
                1,
                attributes=(("queue", "effect"),),
            )
            self._telemetry.log("queue.overflow", LogLevel.ERROR, (("queue", "effect"),))
            raise SessionRuntimeError("session effect queue is full") from error
        self._record_queue_depth("effect", self._effect_queue.qsize())

    async def _put_control(self, message: _ControlMessage) -> None:
        if self._control_queue.qsize() >= self._control_queue.capacity:
            self._telemetry.metric(
                "voicepatch_queue_overflows_total",
                MetricKind.COUNTER,
                1,
                attributes=(("queue", "control"),),
            )
        enqueued_at_ns = self._dependencies.clock.monotonic_ns()
        await self._control_queue.put(_ControlEnvelope(message, enqueued_at_ns))
        self._record_queue_depth("control", self._control_queue.qsize())

    def _record_queue_dequeue(self, queue: str, enqueued_at_ns: int, depth: int) -> None:
        self._record_queue_depth(queue, depth)
        self._telemetry.metric(
            "voicepatch_queue_latency_ms",
            MetricKind.HISTOGRAM,
            (self._dependencies.clock.monotonic_ns() - enqueued_at_ns) / 1_000_000,
            unit="ms",
            attributes=(("queue", queue),),
        )

    def _record_queue_depth(self, queue: str, depth: int) -> None:
        self._telemetry.metric(
            "voicepatch_queue_depth_items",
            MetricKind.HISTOGRAM,
            depth,
            unit="items",
            attributes=(("queue", queue),),
        )

    def _record_state_transitions(self, previous: SessionState, current: SessionState) -> None:
        transitions = (
            ("session", previous.lifecycle.value, current.lifecycle.value),
            ("speech", previous.user_speech.phase.value, current.user_speech.phase.value),
            ("output", previous.output.phase.value, current.output.phase.value),
            ("backend", previous.backend_link.value, current.backend_link.value),
        )
        timestamp_ns = self._dependencies.clock.monotonic_ns()
        for machine, previous_phase, current_phase in transitions:
            if previous_phase == current_phase:
                continue
            attributes: TelemetryAttributes = (
                ("machine", machine),
                ("from", previous_phase),
                ("to", current_phase),
            )
            self._telemetry.metric(
                "voicepatch_state_transitions_total",
                MetricKind.COUNTER,
                1,
                attributes=attributes,
            )
            self._telemetry.trace(
                "voicepatch.state_transition",
                timestamp_ns,
                timestamp_ns,
                attributes=attributes,
            )

    def _adapter_error(self, adapter: str, operation: str, code: ErrorCode) -> None:
        attributes: TelemetryAttributes = (
            ("adapter", adapter),
            ("operation", operation),
            ("code", code.value),
        )
        self._telemetry.metric(
            "voicepatch_adapter_errors_total",
            MetricKind.COUNTER,
            1,
            attributes=attributes,
        )
        self._telemetry.log("adapter.error", LogLevel.ERROR, attributes)

    def _require_run_started_at_ns(self) -> int:
        if self._run_started_at_ns is None:
            raise SessionRuntimeError("session run has not started")
        return self._run_started_at_ns

    async def _run_operation[T](self, operation: Awaitable[T]) -> T:
        return await run_with_deadline(
            operation,
            clock=self._dependencies.clock,
            deadline=Deadline.after(
                self._dependencies.clock,
                self._config.operation_timeout_ms * 1_000_000,
            ),
        )

    def _require_handles(self) -> _SessionHandles:
        if self._handles is None:
            raise SessionRuntimeError("session handles are not open")
        return self._handles

    def _require_playback(self) -> PlaybackRuntime:
        if self._playback is None:
            raise SessionRuntimeError("playback runtime is not initialized")
        return self._playback


async def _cancel_and_wait(task: asyncio.Future[Any]) -> None:
    if not task.done():
        task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


__all__ = (
    "SessionEffectError",
    "SessionRuntime",
    "SessionRuntimeDependencies",
    "SessionRuntimeError",
    "SessionStartupError",
)
