from uuid import uuid4

import pytest
from pydantic import ValidationError

from voicepatch.contracts import (
    BackendAttachmentRequest,
    BackendAuthentication,
    BackendPrincipal,
    ConnectionId,
    ConversationId,
    RoutingScopeId,
    SessionAuthentication,
    SessionContext,
    SessionId,
    SessionPrincipal,
    SubjectId,
    TenantId,
)


class _AllowlistSessionAuthenticator:
    async def authenticate_session(self, credentials: dict[str, object]) -> SessionAuthentication:
        claims = credentials["claims"]
        assert isinstance(claims, dict)
        return SessionAuthentication(
            principal=SessionPrincipal(
                tenant_id=TenantId(str(claims["tenant"])),
                subject_id=SubjectId(str(claims["subject"])),
                roles=frozenset({str(claims["role"])}),
                authentication_method="test-token",
                verified=True,
            ),
            routing_scope=RoutingScopeId(str(claims["tenant"])),
        )


@pytest.mark.asyncio
async def test_auth_boundary_exposes_only_allowlisted_identity() -> None:
    raw_credentials: dict[str, object] = {
        "authorization": "Bearer raw-secret-token",
        "cookie": "session=raw-secret-cookie",
        "claims": {
            "tenant": "tenant-1",
            "subject": "caller-1",
            "role": "caller",
            "private_claim": "must-not-cross",
        },
    }
    authentication = await _AllowlistSessionAuthenticator().authenticate_session(raw_credentials)
    context = SessionContext(
        session_id=SessionId(uuid4()),
        conversation_id=ConversationId(uuid4()),
        connection_id=ConnectionId(uuid4()),
        principal=authentication.principal,
    )

    serialized = context.model_dump_json()

    assert context.principal.subject_id == "caller-1"
    assert "raw-secret-token" not in serialized
    assert "raw-secret-cookie" not in serialized
    assert "private_claim" not in serialized


def test_backend_identity_is_distinct_from_session_principal() -> None:
    session_authentication = SessionAuthentication(
        principal=SessionPrincipal(subject_id=SubjectId("caller-1")),
        routing_scope=RoutingScopeId("tenant-1"),
    )
    backend_authentication = BackendAuthentication(
        principal=BackendPrincipal(subject_id=SubjectId("agent-1")),
        routing_scopes=frozenset({RoutingScopeId("tenant-1")}),
    )
    attachment = BackendAttachmentRequest(
        session_id=SessionId(uuid4()),
        routing_scope=session_authentication.routing_scope,
        session_principal=session_authentication.principal,
    )

    assert attachment.session_principal.subject_id == "caller-1"
    assert backend_authentication.principal.subject_id == "agent-1"
    assert "agent-1" not in attachment.model_dump_json()


def test_auth_results_reject_unrestricted_fields() -> None:
    with pytest.raises(ValidationError):
        SessionAuthentication.model_validate(
            {
                "principal": {},
                "routing_scope": "tenant-1",
                "authorization": "Bearer secret",
            }
        )
