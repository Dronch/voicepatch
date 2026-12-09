from uuid import uuid4

from voicepatch.contracts import (
    ContentFormat,
    ErrorCode,
    GenerationCancelCommand,
    GenerationFinishCommand,
    GenerationId,
    GenerationOutcome,
    GenerationSegmentCommand,
    GenerationStartCommand,
    MessageId,
    PlaybackAccuracy,
    PlaybackOutcome,
    SegmentId,
    SessionId,
    SessionOutcome,
    SpeechSegment,
    TurnId,
    UtteranceId,
)
from voicepatch.runtime.reducer import (
    BackendClosed,
    BackendConnected,
    CancelGeneration,
    EmitGenerationOutcome,
    EmitPlaybackOutcome,
    EmitSessionStarted,
    EmitSpeechPaused,
    EmitSpeechResumed,
    EmitSpeechStarted,
    EmitUtteranceCommitted,
    FinishGeneration,
    GenerationTerminated,
    InterruptGeneration,
    PlaybackInterruption,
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
from voicepatch.runtime.state import (
    BackendLinkPhase,
    OutputPhase,
    SessionLifecycle,
    SessionState,
    UserSpeechPhase,
)


def _active_state() -> SessionState:
    state = SessionState.initial(SessionId(uuid4()))
    connected = reduce_session(state, BackendConnected())
    activated = reduce_session(connected.state, SessionActivated())
    return activated.state


def _start_command(
    state: SessionState,
    *,
    generation_id: GenerationId | None = None,
    turn_id: TurnId | None = None,
    replaces_generation_id: GenerationId | None = None,
) -> GenerationStartCommand:
    return GenerationStartCommand(
        message_id=MessageId(uuid4()),
        session_id=state.session_id,
        generation_id=(generation_id if generation_id is not None else GenerationId(uuid4())),
        turn_id=turn_id if turn_id is not None else TurnId(uuid4()),
        replaces_generation_id=replaces_generation_id,
    )


def test_activation_requires_connected_backend() -> None:
    state = SessionState.initial(SessionId(uuid4()))

    result = reduce_session(state, SessionActivated())

    assert not result.accepted
    assert result.rejection is not None
    assert result.rejection.code is ErrorCode.FAILED_PRECONDITION
    assert result.state is state
    assert result.effects == ()


def test_state_machines_change_orthogonally() -> None:
    state = SessionState.initial(SessionId(uuid4()))
    connected = reduce_session(state, BackendConnected())
    activated = reduce_session(connected.state, SessionActivated())

    assert connected.state.lifecycle is SessionLifecycle.CREATED
    assert connected.state.backend_link is BackendLinkPhase.CONNECTED
    assert activated.state.lifecycle is SessionLifecycle.ACTIVE
    assert activated.state.backend_link is BackendLinkPhase.CONNECTED
    assert activated.state.user_speech == state.user_speech
    assert activated.state.output == state.output
    assert activated.effects == (EmitSessionStarted(),)


def test_speech_transitions_return_to_idle_after_commit() -> None:
    state = _active_state()
    utterance_id = UtteranceId(uuid4())

    started = reduce_session(state, SpeechStarted(utterance_id))
    paused = reduce_session(started.state, SpeechPaused(utterance_id))
    resumed = reduce_session(paused.state, SpeechResumed(utterance_id))
    committed = reduce_session(resumed.state, UtteranceCommitted(utterance_id))

    assert started.state.user_speech.phase is UserSpeechPhase.SPEAKING
    assert paused.state.user_speech.phase is UserSpeechPhase.PAUSED
    assert resumed.state.user_speech.phase is UserSpeechPhase.SPEAKING
    assert committed.state.user_speech.phase is UserSpeechPhase.IDLE
    assert started.effects == (EmitSpeechStarted(utterance_id),)
    assert paused.effects == (EmitSpeechPaused(utterance_id),)
    assert resumed.effects == (EmitSpeechResumed(utterance_id),)
    assert committed.effects == ()


def test_confirmed_barge_in_cancels_output_and_reports_played_prefix() -> None:
    state = _active_state()
    start = _start_command(state)
    started_generation = reduce_session(state, start)
    utterance_id = UtteranceId(uuid4())

    interrupted = reduce_session(
        started_generation.state,
        SpeechStarted(utterance_id, barge_in=True),
    )
    terminated = reduce_session(
        interrupted.state,
        GenerationTerminated(
            start.generation_id,
            GenerationOutcome.CANCELLED,
            interruption=PlaybackInterruption(
                played_sample_count=480,
                accuracy=PlaybackAccuracy.ESTIMATED_PLAYHEAD,
            ),
        ),
    )

    assert interrupted.state.user_speech.phase is UserSpeechPhase.SPEAKING
    assert interrupted.state.output.phase is OutputPhase.CANCELLING
    assert interrupted.effects == (
        InterruptGeneration(start.generation_id, start.turn_id),
        EmitSpeechStarted(utterance_id),
    )
    assert terminated.state.output.phase is OutputPhase.IDLE
    assert terminated.effects == (
        EmitPlaybackOutcome(
            generation_id=start.generation_id,
            turn_id=start.turn_id,
            outcome=PlaybackOutcome.INTERRUPTED,
            played_segment_id=None,
            played_content=None,
            played_sample_count=480,
            accuracy=PlaybackAccuracy.ESTIMATED_PLAYHEAD,
        ),
        EmitGenerationOutcome(
            start.generation_id,
            start.turn_id,
            GenerationOutcome.CANCELLED,
            None,
        ),
    )


def test_transcript_commit_emits_materialized_utterance() -> None:
    state = _active_state()
    utterance_id = UtteranceId(uuid4())
    started = reduce_session(state, SpeechStarted(utterance_id))
    transcript = UtteranceCommitted(
        utterance_id=utterance_id,
        transcript=UtteranceTranscript(
            text="Hello",
            final_revision=2,
            speech_started_at_ns=10,
            speech_ended_at_ns=20,
            committed_at_ns=30,
            language="en",
        ),
    )

    committed = reduce_session(started.state, transcript)

    assert committed.state.user_speech.phase is UserSpeechPhase.IDLE
    assert committed.effects == (
        EmitUtteranceCommitted(
            utterance_id=utterance_id,
            text="Hello",
            final_revision=2,
            speech_started_at_ns=10,
            speech_ended_at_ns=20,
            committed_at_ns=30,
            language="en",
        ),
    )


def test_new_output_is_rejected_while_draining() -> None:
    state = _active_state()
    draining = reduce_session(state, SessionDrainRequested())
    command = _start_command(draining.state)

    first = reduce_session(draining.state, command)
    second = reduce_session(draining.state, command)

    assert first == second
    assert not first.accepted
    assert first.state is draining.state
    assert first.effects == ()


def test_segment_is_rejected_after_generation_cancel() -> None:
    state = _active_state()
    start_command = _start_command(state)
    started = reduce_session(state, start_command)
    cancel = GenerationCancelCommand(
        message_id=MessageId(uuid4()),
        session_id=state.session_id,
        turn_id=start_command.turn_id,
        generation_id=start_command.generation_id,
    )
    cancelled = reduce_session(started.state, cancel)
    segment = GenerationSegmentCommand(
        message_id=MessageId(uuid4()),
        session_id=state.session_id,
        turn_id=start_command.turn_id,
        generation_id=start_command.generation_id,
        segment=SpeechSegment(
            segment_id=SegmentId(uuid4()),
            index=0,
            content="Hello",
            format=ContentFormat.PLAIN_TEXT,
        ),
    )

    result = reduce_session(cancelled.state, segment)

    assert cancelled.state.output.phase is OutputPhase.CANCELLING
    assert not result.accepted
    assert result.state is cancelled.state
    assert result.effects == ()


def test_generation_accepts_ordered_segment_and_completes_after_finish() -> None:
    state = _active_state()
    start_command = _start_command(state)
    started = reduce_session(state, start_command)
    segment = SpeechSegment(
        segment_id=SegmentId(uuid4()),
        index=0,
        content="Hello",
        format=ContentFormat.PLAIN_TEXT,
    )
    segment_command = GenerationSegmentCommand(
        message_id=MessageId(uuid4()),
        session_id=state.session_id,
        turn_id=start_command.turn_id,
        generation_id=start_command.generation_id,
        segment=segment,
    )
    accepted_segment = reduce_session(started.state, segment_command)
    finish_command = GenerationFinishCommand(
        message_id=MessageId(uuid4()),
        session_id=state.session_id,
        turn_id=start_command.turn_id,
        generation_id=start_command.generation_id,
    )
    finishing = reduce_session(accepted_segment.state, finish_command)
    completed = reduce_session(
        finishing.state,
        GenerationTerminated(start_command.generation_id, GenerationOutcome.COMPLETED),
    )

    assert accepted_segment.state.output.generation is not None
    assert accepted_segment.state.output.generation.next_segment_index == 1
    assert accepted_segment.effects == (
        SynthesizeSegment(start_command.generation_id, start_command.turn_id, segment),
    )
    assert finishing.state.output.phase is OutputPhase.FINISHING
    assert finishing.effects == (
        FinishGeneration(start_command.generation_id, start_command.turn_id),
    )
    assert completed.state.output.phase is OutputPhase.IDLE
    assert completed.effects == (
        EmitGenerationOutcome(
            start_command.generation_id,
            start_command.turn_id,
            GenerationOutcome.COMPLETED,
            None,
        ),
    )


def test_replacement_switches_active_generation_atomically() -> None:
    state = _active_state()
    original = _start_command(state)
    started = reduce_session(state, original)
    replacement = _start_command(
        started.state,
        replaces_generation_id=original.generation_id,
    )

    result = reduce_session(started.state, replacement)

    assert result.accepted
    assert result.state.output.generation is not None
    assert result.state.output.generation.generation_id == replacement.generation_id
    assert result.effects == (
        CancelGeneration(
            original.generation_id,
            original.turn_id,
            outcome=GenerationOutcome.REPLACED,
        ),
        StartGeneration(replacement.generation_id, replacement.turn_id),
    )


def test_repeated_terminal_event_is_rejected() -> None:
    state = _active_state()
    draining = reduce_session(state, SessionDrainRequested())
    backend_closed = reduce_session(draining.state, BackendClosed())
    terminal = SessionTerminated(SessionOutcome.COMPLETED)
    terminated = reduce_session(backend_closed.state, terminal)

    repeated = reduce_session(terminated.state, terminal)

    assert terminated.accepted
    assert terminated.state.lifecycle is SessionLifecycle.TERMINATED
    assert not repeated.accepted
    assert repeated.state is terminated.state
    assert repeated.effects == ()
