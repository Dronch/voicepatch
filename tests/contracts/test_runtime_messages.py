from typing import Any, cast
from uuid import uuid4

import pytest
from pydantic import TypeAdapter, ValidationError

from voicepatch.contracts import (
    BackendCommand,
    CommandResult,
    CommandStatus,
    ContentFormat,
    ErrorCode,
    ErrorId,
    ErrorInfo,
    ErrorScope,
    EventId,
    GenerationId,
    GenerationSegmentCommand,
    GenerationStartCommand,
    MessageId,
    PlaybackLedgerRecord,
    PlaybackStage,
    SegmentId,
    SessionId,
    SpeechSegment,
    TurnId,
    UserUtteranceCommittedEvent,
    UtteranceId,
)


def test_backend_command_round_trips_through_discriminated_contract() -> None:
    command = GenerationSegmentCommand(
        message_id=MessageId(uuid4()),
        session_id=SessionId(uuid4()),
        turn_id=TurnId(uuid4()),
        generation_id=GenerationId(uuid4()),
        segment=SpeechSegment(
            segment_id=SegmentId(uuid4()),
            index=0,
            content="Hello",
            format=ContentFormat.PLAIN_TEXT,
        ),
    )

    adapter = TypeAdapter[BackendCommand](cast(Any, BackendCommand))
    parsed = adapter.validate_python(command.model_dump(mode="json"))

    assert parsed == command


def test_generation_cannot_replace_itself() -> None:
    generation_id = GenerationId(uuid4())

    with pytest.raises(ValidationError):
        GenerationStartCommand(
            message_id=MessageId(uuid4()),
            session_id=SessionId(uuid4()),
            turn_id=TurnId(uuid4()),
            generation_id=generation_id,
            replaces_generation_id=generation_id,
        )


def test_committed_utterance_cannot_precede_speech_end() -> None:
    with pytest.raises(ValidationError):
        UserUtteranceCommittedEvent(
            event_id=EventId(uuid4()),
            session_id=SessionId(uuid4()),
            occurred_at_ns=19,
            utterance_id=UtteranceId(uuid4()),
            text="Hello",
            final_revision=2,
            speech_started_at_ns=10,
            speech_ended_at_ns=20,
        )


def test_rejected_command_requires_error_details() -> None:
    with pytest.raises(ValidationError):
        CommandResult(
            message_id=MessageId(uuid4()),
            session_id=SessionId(uuid4()),
            resolved_at_ns=10,
            status=CommandStatus.REJECTED,
        )


def test_rejected_command_accepts_error_details() -> None:
    result = CommandResult(
        message_id=MessageId(uuid4()),
        session_id=SessionId(uuid4()),
        resolved_at_ns=10,
        status=CommandStatus.REJECTED,
        error=ErrorInfo(
            error_id=ErrorId(uuid4()),
            code=ErrorCode.CONFLICT,
            message="Another generation is active",
            scope=ErrorScope.GENERATION,
            retryable=False,
        ),
    )

    assert result.error is not None


def test_playback_ledger_rejects_impossible_sample_progress() -> None:
    with pytest.raises(ValueError):
        PlaybackLedgerRecord(
            session_id=SessionId(uuid4()),
            turn_id=TurnId(uuid4()),
            generation_id=GenerationId(uuid4()),
            segment=SpeechSegment(
                segment_id=SegmentId(uuid4()),
                index=0,
                content="Hello",
                format=ContentFormat.PLAIN_TEXT,
            ),
            stage=PlaybackStage.ESTIMATED_PLAYED,
            recorded_at_ns=10,
            audio_sample_count=320,
            sent_sample_count=160,
            played_sample_count=161,
        )
