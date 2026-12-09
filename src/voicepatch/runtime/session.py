import asyncio
import contextlib
from collections.abc import Awaitable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

from voicepatch.contracts import (
    BackendCommand,
    BackendEvent,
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
    UserSpeechPausedEvent,
    UserSpeechResumedEvent,
    UserSpeechStartedEvent,
    UserUtteranceCommittedEvent,
)
from voicepatch.ports import (
    BackendProvider,
    BackendSession,
    Clock,
    EventJournal,
    IdentifierSource,
    LedgerStore,
    MediaTransport,
    STTProvider,
    STTSession,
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
from .timing import Deadline, run_with_deadline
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


type _RuntimeEffect = ReducerEffect | _RecordCommand | _SendCommandResult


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
    ) -> None:
        self._context = context
        self._negotiated_capabilities = negotiated_capabilities
        self._config = config
        self._dependencies = dependencies
        self._state = SessionState.initial(context.session_id)
        self._control_queue = BoundedControlQueue[_ControlMessage](config.control_queue_capacity)
        self._effect_queue = BoundedControlQueue[_EffectMessage](config.control_queue_capacity)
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
        await self._control_queue.put(_ShutdownRequested(termination))

    async def run(self) -> SessionState:
        if self._run_called:
            raise RuntimeError("session runtime can only run once")
        self._run_called = True
        self._running = True
        stack = AsyncExitStack()
        await stack.__aenter__()
        try:
            stack.push_async_callback(self._dependencies.transport.aclose)
            self._handles = await self._open_handles(stack)
            stack.push_async_callback(
                self._dependencies.ledger_store.flush,
                self._context.session_id,
            )
            stack.push_async_callback(
                self._dependencies.event_journal.flush,
                self._context.session_id,
            )
            await self._run_session_tasks()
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
        await self._control_queue.put(
            _ShutdownRequested(SessionTerminated(outcome=SessionOutcome.FAILED, error=error))
        )

    async def _report_turn_event(self, event: TurnEvent) -> None:
        await self._control_queue.put(_TurnEventReceived(event))

    async def _report_stt_discontinuity(self) -> None:
        await self._control_queue.put(_STTDiscontinuity())

    async def _read_stt_events(self, stt: STTSession) -> None:
        async for event in stt.events():
            await self._control_queue.put(_TranscriptReceived(event))

    async def _read_backend_commands(self, backend: BackendSession) -> None:
        async for command in backend.commands():
            await self._control_queue.put(_BackendCommandReceived(command))

    async def _report_generation_termination(self, event: GenerationTerminated) -> None:
        await self._control_queue.put(event)

    async def _run_control_actor(self) -> None:
        self._apply(BackendConnected())
        self._apply(SessionActivated())
        while True:
            message = await self._control_queue.get()
            if isinstance(message, _EffectFailed):
                raise SessionEffectError("session effect failed") from message.error
            if isinstance(message, _EffectSucceeded):
                if isinstance(message.effect, EmitSessionStarted):
                    self._started.set()
                if isinstance(message.effect, EmitSessionClosed):
                    self._enqueue_effect(_StopEffects())
                    return
                continue
            if isinstance(message, _TurnEventReceived):
                self._apply_turn_event(message.event)
                self._maybe_terminate()
                continue
            if isinstance(message, _TranscriptReceived):
                try:
                    self._transcripts.accept(message.event)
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
        self._pending_shutdown = termination
        if self._state.lifecycle is SessionLifecycle.ACTIVE:
            self._apply(SessionDrainRequested())
            self._draining.set()
        self._maybe_terminate()

    def _process_backend_command(self, command: BackendCommand) -> None:
        resolution = self._commands.process(self._state, command)
        self._enqueue_effect(_RecordCommand(command))
        self._state = resolution.state
        self._enqueue_effect(_SendCommandResult(resolution.result))
        for effect in resolution.effects:
            self._enqueue_effect(effect)

    async def _run_effect_executor(self) -> None:
        while True:
            effect = await self._effect_queue.get()
            if isinstance(effect, _StopEffects):
                return
            try:
                await self._run_operation(self._execute_effect(effect))
            except Exception as error:
                await self._control_queue.put(_EffectFailed(effect, error))
            else:
                await self._control_queue.put(_EffectSucceeded(effect))

    async def _execute_effect(self, effect: _RuntimeEffect) -> None:
        handles = self._require_handles()
        if isinstance(effect, _RecordCommand):
            await self._dependencies.event_journal.append(effect.command)
            return
        if isinstance(effect, _SendCommandResult):
            await handles.backend.send_result(effect.result)
            await self._dependencies.event_journal.append(effect.result)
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
        elif isinstance(effect, EmitUtteranceCommitted):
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
        else:
            raise SessionEffectError(f"unsupported session effect: {type(effect).__name__}")
        await handles.backend.send_event(event)
        await self._dependencies.event_journal.append(event)

    def _apply_turn_event(self, event: TurnEvent) -> None:
        if (
            self._state.lifecycle is SessionLifecycle.DRAINING
            and self._state.user_speech.phase is UserSpeechPhase.IDLE
        ):
            return
        if isinstance(event, TurnSpeechStarted):
            self._apply(SpeechStarted(event.utterance_id, barge_in=event.barge_in))
        elif isinstance(event, TurnSpeechPaused):
            self._apply(SpeechPaused(event.utterance_id))
        elif isinstance(event, TurnSpeechResumed):
            self._apply(SpeechResumed(event.utterance_id))
        elif isinstance(event, TurnUtteranceCommitted):
            if self._transcripts.is_duplicate_commit(event.utterance_id):
                return
            transcript = self._transcripts.commit(event)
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
        result = reduce_session(self._state, input)
        if result.rejection is not None:
            raise SessionRuntimeError(result.rejection.message)
        self._state = result.state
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
        try:
            self._effect_queue.put_nowait(effect)
        except ControlQueueFull as error:
            raise SessionRuntimeError("session effect queue is full") from error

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
