from uuid import uuid4

import pytest
from pydantic import ValidationError

from voicepatch.contracts import (
    CapabilityRequest,
    ConnectionId,
    ConversationId,
    ErrorCode,
    ErrorId,
    ErrorInfo,
    ErrorScope,
    SessionContext,
    SessionId,
    SessionPrincipal,
    SubjectId,
)


def test_session_context_keeps_identity_separate_from_transport_metadata() -> None:
    context = SessionContext(
        session_id=SessionId(uuid4()),
        conversation_id=ConversationId(uuid4()),
        connection_id=ConnectionId(uuid4()),
        principal=SessionPrincipal(
            subject_id=SubjectId("user-123"),
            authentication_method="oidc",
            verified=True,
        ),
        transport_metadata={"caller_number": "+12025550123"},
    )

    assert context.principal.subject_id == "user-123"
    assert context.transport_metadata == {"caller_number": "+12025550123"}


def test_verified_principal_requires_authentication_method() -> None:
    with pytest.raises(ValidationError):
        SessionPrincipal(subject_id=SubjectId("user-123"), verified=True)


def test_capability_cannot_be_required_and_preferred() -> None:
    with pytest.raises(ValidationError):
        CapabilityRequest(
            required={"streaming_stt": True},
            preferred={"streaming_stt": True},
        )


def test_retry_delay_requires_retryable_error() -> None:
    with pytest.raises(ValidationError):
        ErrorInfo(
            error_id=ErrorId(uuid4()),
            code=ErrorCode.RESOURCE_EXHAUSTED,
            message="Inbound audio queue overflowed",
            scope=ErrorScope.SESSION,
            retryable=False,
            retry_after_ms=100,
        )
