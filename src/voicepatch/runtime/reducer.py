from dataclasses import dataclass, replace

from voicepatch.contracts import (
    ErrorCode,
    ErrorInfo,
    ErrorScope,
    GenerationCancelCommand,
    GenerationFinishCommand,
    GenerationId,
    GenerationOutcome,
    GenerationSegmentCommand,
    GenerationStartCommand,
    PlaybackAccuracy,
    PlaybackOutcome,
    SegmentId,
    SessionId,
    SessionOutcome,
    SpeechSegment,
    TurnId,
    UtteranceId,
)

from .state import (
    ActiveGeneration,
    BackendLinkPhase,
    OutputPhase,
    OutputState,
    SessionLifecycle,
    SessionState,
    UserSpeechPhase,
    UserSpeechState,
)


@dataclass(frozen=True, slots=True)
class SessionActivated:
    pass


@dataclass(frozen=True, slots=True)
class SessionDrainRequested:
    pass


@dataclass(frozen=True, slots=True)
class SessionTerminated:
    outcome: SessionOutcome
    error: ErrorInfo | None = None

    def __post_init__(self) -> None:
        _validate_outcome_error(self.outcome is SessionOutcome.FAILED, self.error)


@dataclass(frozen=True, slots=True)
class BackendConnected:
    pass


@dataclass(frozen=True, slots=True)
class BackendDisconnected:
    pass


@dataclass(frozen=True, slots=True)
class BackendClosed:
    pass


@dataclass(frozen=True, slots=True)
class SpeechStarted:
    utterance_id: UtteranceId
    barge_in: bool = False
    confirmed_at_ns: int | None = None


@dataclass(frozen=True, slots=True)
class SpeechPaused:
    utterance_id: UtteranceId


@dataclass(frozen=True, slots=True)
class SpeechResumed:
    utterance_id: UtteranceId


@dataclass(frozen=True, slots=True)
class UtteranceTranscript:
    text: str
    final_revision: int
    speech_started_at_ns: int
    speech_ended_at_ns: int
    committed_at_ns: int
    language: str | None = None

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("committed transcript cannot be blank")
        if self.final_revision < 0:
            raise ValueError("final transcript revision must be non-negative")
        if not 0 <= self.speech_started_at_ns <= self.speech_ended_at_ns:
            raise ValueError("speech timestamps are invalid")
        if self.committed_at_ns < self.speech_ended_at_ns:
            raise ValueError("transcript commit cannot precede speech end")
        if self.language is not None and not self.language.strip():
            raise ValueError("transcript language cannot be blank")


@dataclass(frozen=True, slots=True)
class UtteranceCommitted:
    utterance_id: UtteranceId
    transcript: UtteranceTranscript | None = None


@dataclass(frozen=True, slots=True)
class PlaybackInterruption:
    played_segment_id: SegmentId | None = None
    played_content: str | None = None
    played_sample_count: int = 0
    accuracy: PlaybackAccuracy = PlaybackAccuracy.UNKNOWN

    def __post_init__(self) -> None:
        if self.played_sample_count < 0:
            raise ValueError("played_sample_count must be non-negative")


@dataclass(frozen=True, slots=True)
class GenerationTerminated:
    generation_id: GenerationId
    outcome: GenerationOutcome
    error: ErrorInfo | None = None
    interruption: PlaybackInterruption | None = None

    def __post_init__(self) -> None:
        _validate_outcome_error(self.outcome is GenerationOutcome.FAILED, self.error)
        if self.interruption is not None and self.outcome is not GenerationOutcome.CANCELLED:
            raise ValueError("playback interruption requires a cancelled generation")


type ReducerInput = (
    SessionActivated
    | SessionDrainRequested
    | SessionTerminated
    | BackendConnected
    | BackendDisconnected
    | BackendClosed
    | SpeechStarted
    | SpeechPaused
    | SpeechResumed
    | UtteranceCommitted
    | GenerationStartCommand
    | GenerationSegmentCommand
    | GenerationFinishCommand
    | GenerationCancelCommand
    | GenerationTerminated
)


@dataclass(frozen=True, slots=True)
class EmitSessionStarted:
    pass


@dataclass(frozen=True, slots=True)
class EmitSessionClosed:
    outcome: SessionOutcome
    error: ErrorInfo | None


@dataclass(frozen=True, slots=True)
class EmitSpeechStarted:
    utterance_id: UtteranceId


@dataclass(frozen=True, slots=True)
class EmitSpeechPaused:
    utterance_id: UtteranceId


@dataclass(frozen=True, slots=True)
class EmitSpeechResumed:
    utterance_id: UtteranceId


@dataclass(frozen=True, slots=True)
class EmitUtteranceCommitted:
    utterance_id: UtteranceId
    text: str
    final_revision: int
    speech_started_at_ns: int
    speech_ended_at_ns: int
    committed_at_ns: int
    language: str | None


@dataclass(frozen=True, slots=True)
class StartGeneration:
    generation_id: GenerationId
    turn_id: TurnId


@dataclass(frozen=True, slots=True)
class CancelGeneration:
    generation_id: GenerationId
    turn_id: TurnId
    outcome: GenerationOutcome


@dataclass(frozen=True, slots=True)
class SynthesizeSegment:
    generation_id: GenerationId
    turn_id: TurnId
    segment: SpeechSegment


@dataclass(frozen=True, slots=True)
class FinishGeneration:
    generation_id: GenerationId
    turn_id: TurnId


@dataclass(frozen=True, slots=True)
class InterruptGeneration:
    generation_id: GenerationId
    turn_id: TurnId
    confirmed_at_ns: int | None = None


@dataclass(frozen=True, slots=True)
class EmitGenerationOutcome:
    generation_id: GenerationId
    turn_id: TurnId
    outcome: GenerationOutcome
    error: ErrorInfo | None


@dataclass(frozen=True, slots=True)
class EmitPlaybackOutcome:
    generation_id: GenerationId
    turn_id: TurnId
    outcome: PlaybackOutcome
    played_segment_id: SegmentId | None
    played_content: str | None
    played_sample_count: int
    accuracy: PlaybackAccuracy
    error: ErrorInfo | None = None


type ReducerEffect = (
    EmitSessionStarted
    | EmitSessionClosed
    | EmitSpeechStarted
    | EmitSpeechPaused
    | EmitSpeechResumed
    | EmitUtteranceCommitted
    | StartGeneration
    | CancelGeneration
    | SynthesizeSegment
    | FinishGeneration
    | InterruptGeneration
    | EmitGenerationOutcome
    | EmitPlaybackOutcome
)


@dataclass(frozen=True, slots=True)
class ReducerRejection:
    code: ErrorCode
    scope: ErrorScope
    message: str


@dataclass(frozen=True, slots=True)
class ReducerResult:
    state: SessionState
    effects: tuple[ReducerEffect, ...] = ()
    rejection: ReducerRejection | None = None

    @property
    def accepted(self) -> bool:
        return self.rejection is None


def reduce_session(state: SessionState, input: ReducerInput) -> ReducerResult:
    if state.lifecycle is SessionLifecycle.TERMINATED:
        return _reject(
            state,
            ErrorCode.FAILED_PRECONDITION,
            ErrorScope.SESSION,
            "session is already terminated",
        )
    if isinstance(input, SessionActivated):
        return _activate_session(state)
    if isinstance(input, SessionDrainRequested):
        return _begin_drain(state)
    if isinstance(input, SessionTerminated):
        return _terminate_session(state, input)
    if isinstance(input, BackendConnected):
        return _connect_backend(state)
    if isinstance(input, BackendDisconnected):
        return _disconnect_backend(state)
    if isinstance(input, BackendClosed):
        return _close_backend(state)
    if isinstance(input, SpeechStarted):
        return _start_speech(state, input)
    if isinstance(input, SpeechPaused):
        return _pause_speech(state, input)
    if isinstance(input, SpeechResumed):
        return _resume_speech(state, input)
    if isinstance(input, UtteranceCommitted):
        return _commit_utterance(state, input)
    if isinstance(input, GenerationStartCommand):
        return _start_generation(state, input)
    if isinstance(input, GenerationSegmentCommand):
        return _accept_segment(state, input)
    if isinstance(input, GenerationFinishCommand):
        return _finish_generation(state, input)
    if isinstance(input, GenerationCancelCommand):
        return _cancel_generation(state, input)
    return _terminate_generation(state, input)


def _activate_session(state: SessionState) -> ReducerResult:
    if state.lifecycle is not SessionLifecycle.CREATED:
        return _invalid_session_transition(state, "session can only activate from created")
    if state.backend_link is not BackendLinkPhase.CONNECTED:
        return _reject(
            state,
            ErrorCode.FAILED_PRECONDITION,
            ErrorScope.SESSION,
            "backend must be connected before session activation",
        )
    return _accept(
        replace(state, lifecycle=SessionLifecycle.ACTIVE),
        EmitSessionStarted(),
    )


def _begin_drain(state: SessionState) -> ReducerResult:
    if state.lifecycle is not SessionLifecycle.ACTIVE:
        return _invalid_session_transition(state, "only an active session can start draining")
    return _accept(replace(state, lifecycle=SessionLifecycle.DRAINING))


def _terminate_session(state: SessionState, input: SessionTerminated) -> ReducerResult:
    if state.lifecycle not in (SessionLifecycle.CREATED, SessionLifecycle.DRAINING):
        return _invalid_session_transition(
            state,
            "session must drain before termination",
        )
    if state.user_speech.phase is not UserSpeechPhase.IDLE:
        return _session_not_quiescent(state, "user speech is still active")
    if state.output.phase is not OutputPhase.IDLE:
        return _session_not_quiescent(state, "output generation is still active")
    next_state = replace(
        state,
        lifecycle=SessionLifecycle.TERMINATED,
        backend_link=BackendLinkPhase.CLOSED,
        terminal_outcome=input.outcome,
        terminal_error=input.error,
    )
    return _accept(next_state, EmitSessionClosed(input.outcome, input.error))


def _connect_backend(state: SessionState) -> ReducerResult:
    if state.backend_link not in (
        BackendLinkPhase.CONNECTING,
        BackendLinkPhase.DISCONNECTED,
    ):
        return _invalid_backend_transition(state, "backend cannot connect from its current state")
    return _accept(replace(state, backend_link=BackendLinkPhase.CONNECTED))


def _disconnect_backend(state: SessionState) -> ReducerResult:
    if state.backend_link is not BackendLinkPhase.CONNECTED:
        return _invalid_backend_transition(state, "only a connected backend can disconnect")
    return _accept(replace(state, backend_link=BackendLinkPhase.DISCONNECTED))


def _close_backend(state: SessionState) -> ReducerResult:
    if state.backend_link is BackendLinkPhase.CLOSED:
        return _invalid_backend_transition(state, "backend link is already closed")
    return _accept(replace(state, backend_link=BackendLinkPhase.CLOSED))


def _start_speech(state: SessionState, input: SpeechStarted) -> ReducerResult:
    if state.lifecycle is not SessionLifecycle.ACTIVE:
        return _invalid_speech_transition(state, "speech cannot start outside an active session")
    if state.user_speech.phase is not UserSpeechPhase.IDLE:
        return _invalid_speech_transition(state, "user speech is already active")
    next_speech = UserSpeechState(UserSpeechPhase.SPEAKING, input.utterance_id)
    next_state = replace(state, user_speech=next_speech)
    active = state.output.generation
    if input.barge_in and active is not None and state.output.phase is not OutputPhase.CANCELLING:
        next_state = replace(
            next_state,
            output=replace(state.output, phase=OutputPhase.CANCELLING),
        )
        return _accept(
            next_state,
            InterruptGeneration(active.generation_id, active.turn_id, input.confirmed_at_ns),
            EmitSpeechStarted(input.utterance_id),
        )
    return _accept(next_state, EmitSpeechStarted(input.utterance_id))


def _pause_speech(state: SessionState, input: SpeechPaused) -> ReducerResult:
    if state.user_speech.phase is not UserSpeechPhase.SPEAKING:
        return _invalid_speech_transition(state, "only active speech can pause")
    if state.user_speech.utterance_id != input.utterance_id:
        return _invalid_speech_transition(state, "utterance does not match active speech")
    next_speech = UserSpeechState(UserSpeechPhase.PAUSED, input.utterance_id)
    return _accept(
        replace(state, user_speech=next_speech),
        EmitSpeechPaused(input.utterance_id),
    )


def _resume_speech(state: SessionState, input: SpeechResumed) -> ReducerResult:
    if state.user_speech.phase is not UserSpeechPhase.PAUSED:
        return _invalid_speech_transition(state, "only paused speech can resume")
    if state.user_speech.utterance_id != input.utterance_id:
        return _invalid_speech_transition(state, "utterance does not match paused speech")
    next_speech = UserSpeechState(UserSpeechPhase.SPEAKING, input.utterance_id)
    return _accept(
        replace(state, user_speech=next_speech),
        EmitSpeechResumed(input.utterance_id),
    )


def _commit_utterance(state: SessionState, input: UtteranceCommitted) -> ReducerResult:
    if state.user_speech.phase not in (UserSpeechPhase.SPEAKING, UserSpeechPhase.PAUSED):
        return _invalid_speech_transition(state, "no active utterance can be committed")
    if state.user_speech.utterance_id != input.utterance_id:
        return _invalid_speech_transition(state, "utterance does not match active speech")
    next_state = replace(state, user_speech=UserSpeechState())
    transcript = input.transcript
    if transcript is None:
        return _accept(next_state)
    return _accept(
        next_state,
        EmitUtteranceCommitted(
            utterance_id=input.utterance_id,
            text=transcript.text,
            final_revision=transcript.final_revision,
            speech_started_at_ns=transcript.speech_started_at_ns,
            speech_ended_at_ns=transcript.speech_ended_at_ns,
            committed_at_ns=transcript.committed_at_ns,
            language=transcript.language,
        ),
    )


def _start_generation(state: SessionState, command: GenerationStartCommand) -> ReducerResult:
    rejection = _validate_generation_command(state, command.session_id)
    if rejection is not None:
        return rejection
    if state.lifecycle is not SessionLifecycle.ACTIVE:
        return _reject_generation(state, "new output is forbidden while draining")

    generation = ActiveGeneration(command.generation_id, command.turn_id)
    next_output = OutputState(OutputPhase.ACCEPTING, generation)
    if state.output.generation is None:
        if command.replaces_generation_id is not None:
            return _reject_generation(state, "replacement generation is not active")
        return _accept(
            replace(state, output=next_output),
            StartGeneration(command.generation_id, command.turn_id),
        )

    active = state.output.generation
    if command.replaces_generation_id != active.generation_id:
        return _reject(
            state,
            ErrorCode.CONFLICT,
            ErrorScope.GENERATION,
            "another output generation is active",
        )
    if state.output.phase is OutputPhase.CANCELLING:
        return _reject_generation(state, "active generation is already cancelling")
    return _accept(
        replace(state, output=next_output),
        CancelGeneration(active.generation_id, active.turn_id, GenerationOutcome.REPLACED),
        StartGeneration(command.generation_id, command.turn_id),
    )


def _accept_segment(state: SessionState, command: GenerationSegmentCommand) -> ReducerResult:
    rejection = _validate_generation_command(state, command.session_id)
    if rejection is not None:
        return rejection
    if state.lifecycle is not SessionLifecycle.ACTIVE:
        return _reject_generation(state, "new output is forbidden while draining")
    active = _matching_generation(state, command.generation_id, command.turn_id)
    if isinstance(active, ReducerResult):
        return active
    if state.output.phase is not OutputPhase.ACCEPTING:
        return _reject_generation(state, "generation no longer accepts segments")
    if command.segment.index != active.next_segment_index:
        return _reject_generation(state, "segment index is not the next expected index")

    next_generation = replace(active, next_segment_index=active.next_segment_index + 1)
    next_output = replace(state.output, generation=next_generation)
    return _accept(
        replace(state, output=next_output),
        SynthesizeSegment(command.generation_id, command.turn_id, command.segment),
    )


def _finish_generation(state: SessionState, command: GenerationFinishCommand) -> ReducerResult:
    rejection = _validate_generation_command(state, command.session_id)
    if rejection is not None:
        return rejection
    active = _matching_generation(state, command.generation_id, command.turn_id)
    if isinstance(active, ReducerResult):
        return active
    if state.output.phase is not OutputPhase.ACCEPTING:
        return _reject_generation(state, "generation cannot finish from its current state")
    return _accept(
        replace(state, output=replace(state.output, phase=OutputPhase.FINISHING)),
        FinishGeneration(active.generation_id, active.turn_id),
    )


def _cancel_generation(state: SessionState, command: GenerationCancelCommand) -> ReducerResult:
    rejection = _validate_generation_command(state, command.session_id)
    if rejection is not None:
        return rejection
    active = _matching_generation(state, command.generation_id, command.turn_id)
    if isinstance(active, ReducerResult):
        return active
    if state.output.phase is OutputPhase.CANCELLING:
        return _reject_generation(state, "generation is already cancelling")
    return _accept(
        replace(state, output=replace(state.output, phase=OutputPhase.CANCELLING)),
        CancelGeneration(active.generation_id, active.turn_id, GenerationOutcome.CANCELLED),
    )


def _terminate_generation(state: SessionState, input: GenerationTerminated) -> ReducerResult:
    active = state.output.generation
    if active is None:
        return _reject_generation(state, "no output generation is active")
    if active.generation_id != input.generation_id:
        return _reject(
            state,
            ErrorCode.NOT_FOUND,
            ErrorScope.GENERATION,
            "generation is not active",
        )
    if (
        input.outcome is GenerationOutcome.COMPLETED
        and state.output.phase is not OutputPhase.FINISHING
    ):
        return _reject_generation(state, "generation cannot complete before finish")
    effects: list[ReducerEffect] = []
    if input.interruption is not None:
        effects.append(
            EmitPlaybackOutcome(
                generation_id=active.generation_id,
                turn_id=active.turn_id,
                outcome=PlaybackOutcome.INTERRUPTED,
                played_segment_id=input.interruption.played_segment_id,
                played_content=input.interruption.played_content,
                played_sample_count=input.interruption.played_sample_count,
                accuracy=input.interruption.accuracy,
            )
        )
    effects.append(
        EmitGenerationOutcome(
            active.generation_id,
            active.turn_id,
            input.outcome,
            input.error,
        )
    )
    return _accept(replace(state, output=OutputState()), *effects)


def _validate_generation_command(
    state: SessionState,
    session_id: SessionId,
) -> ReducerResult | None:
    if session_id != state.session_id:
        return _reject(
            state,
            ErrorCode.NOT_FOUND,
            ErrorScope.MESSAGE,
            "command targets another session",
        )
    if state.backend_link is not BackendLinkPhase.CONNECTED:
        return _reject(
            state,
            ErrorCode.UNAVAILABLE,
            ErrorScope.MESSAGE,
            "backend link is not connected",
        )
    return None


def _matching_generation(
    state: SessionState,
    generation_id: GenerationId,
    turn_id: TurnId,
) -> ActiveGeneration | ReducerResult:
    active = state.output.generation
    if active is None or active.generation_id != generation_id:
        return _reject(
            state,
            ErrorCode.NOT_FOUND,
            ErrorScope.GENERATION,
            "generation is not active",
        )
    if active.turn_id != turn_id:
        return _reject_generation(state, "turn does not match active generation")
    return active


def _accept(state: SessionState, *effects: ReducerEffect) -> ReducerResult:
    return ReducerResult(state=state, effects=effects)


def _reject(
    state: SessionState,
    code: ErrorCode,
    scope: ErrorScope,
    message: str,
) -> ReducerResult:
    return ReducerResult(
        state=state,
        rejection=ReducerRejection(code=code, scope=scope, message=message),
    )


def _invalid_session_transition(state: SessionState, message: str) -> ReducerResult:
    return _reject(state, ErrorCode.FAILED_PRECONDITION, ErrorScope.SESSION, message)


def _session_not_quiescent(state: SessionState, message: str) -> ReducerResult:
    return _reject(state, ErrorCode.FAILED_PRECONDITION, ErrorScope.SESSION, message)


def _invalid_backend_transition(state: SessionState, message: str) -> ReducerResult:
    return _reject(state, ErrorCode.FAILED_PRECONDITION, ErrorScope.SESSION, message)


def _invalid_speech_transition(state: SessionState, message: str) -> ReducerResult:
    return _reject(state, ErrorCode.FAILED_PRECONDITION, ErrorScope.SESSION, message)


def _reject_generation(state: SessionState, message: str) -> ReducerResult:
    return _reject(state, ErrorCode.FAILED_PRECONDITION, ErrorScope.GENERATION, message)


def _validate_outcome_error(is_failure: bool, error: ErrorInfo | None) -> None:
    if is_failure and error is None:
        raise ValueError("failed outcome requires error details")
    if not is_failure and error is not None:
        raise ValueError("error details require failed outcome")


__all__ = (
    "BackendClosed",
    "BackendConnected",
    "BackendDisconnected",
    "CancelGeneration",
    "EmitGenerationOutcome",
    "EmitPlaybackOutcome",
    "EmitSessionClosed",
    "EmitSessionStarted",
    "EmitSpeechPaused",
    "EmitSpeechResumed",
    "EmitSpeechStarted",
    "EmitUtteranceCommitted",
    "FinishGeneration",
    "GenerationTerminated",
    "InterruptGeneration",
    "PlaybackInterruption",
    "ReducerEffect",
    "ReducerInput",
    "ReducerRejection",
    "ReducerResult",
    "SessionActivated",
    "SessionDrainRequested",
    "SessionTerminated",
    "SpeechPaused",
    "SpeechResumed",
    "SpeechStarted",
    "StartGeneration",
    "SynthesizeSegment",
    "UtteranceCommitted",
    "UtteranceTranscript",
    "reduce_session",
)
