from uuid import uuid4

import pytest

from voicepatch.adapters.auth import (
    LocalAnonymousBackendAuthenticator,
    LocalAnonymousSessionAuthenticator,
    RoutingScopeAuthorizer,
)
from voicepatch.contracts import (
    BackendAttachmentRequest,
    BackendAuthentication,
    BackendPrincipal,
    ErrorCode,
    RoutingScopeId,
    SessionId,
    SessionPrincipal,
)
from voicepatch.ports import AuthenticationRejected

LOCAL_SCOPE = RoutingScopeId("local")


def test_anonymous_authentication_requires_explicit_local_mode() -> None:
    with pytest.raises(ValueError, match="explicit local-development mode"):
        LocalAnonymousSessionAuthenticator(
            LOCAL_SCOPE,
            local_development=False,
        )


@pytest.mark.asyncio
async def test_local_anonymous_authentication_and_attachment() -> None:
    session_authenticator = LocalAnonymousSessionAuthenticator(
        LOCAL_SCOPE,
        local_development=True,
    )
    backend_authenticator = LocalAnonymousBackendAuthenticator(
        LOCAL_SCOPE,
        local_development=True,
    )
    session = await session_authenticator.authenticate_session("127.0.0.1")
    backend = await backend_authenticator.authenticate_backend("::1")
    attachment = BackendAttachmentRequest(
        session_id=SessionId(uuid4()),
        routing_scope=session.routing_scope,
        session_principal=session.principal,
    )

    await RoutingScopeAuthorizer().authorize_attachment(backend, attachment)

    assert not session.principal.verified
    assert not backend.principal.verified
    assert backend.routing_scopes == frozenset({LOCAL_SCOPE})


@pytest.mark.asyncio
async def test_local_anonymous_authentication_rejects_remote_peer() -> None:
    authenticator = LocalAnonymousSessionAuthenticator(
        LOCAL_SCOPE,
        local_development=True,
    )

    with pytest.raises(AuthenticationRejected) as raised:
        await authenticator.authenticate_session("203.0.113.10")

    assert raised.value.code is ErrorCode.PERMISSION_DENIED


@pytest.mark.asyncio
async def test_backend_attachment_requires_authorized_routing_scope() -> None:
    backend = BackendAuthentication(
        principal=BackendPrincipal(
            authentication_method="test",
            verified=True,
        ),
        routing_scopes=frozenset({RoutingScopeId("tenant-a")}),
    )
    attachment = BackendAttachmentRequest(
        session_id=SessionId(uuid4()),
        routing_scope=RoutingScopeId("tenant-b"),
        session_principal=SessionPrincipal(),
    )

    with pytest.raises(AuthenticationRejected) as raised:
        await RoutingScopeAuthorizer().authorize_attachment(backend, attachment)

    assert raised.value.code is ErrorCode.PERMISSION_DENIED
