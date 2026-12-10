from ipaddress import ip_address

from voicepatch.contracts import (
    BackendAuthentication,
    BackendPrincipal,
    ErrorCode,
    RoutingScopeId,
    SessionAuthentication,
    SessionPrincipal,
)
from voicepatch.ports import AuthenticationRejected


def _require_local_mode(local_development: bool) -> None:
    if not local_development:
        raise ValueError("anonymous authentication requires explicit local-development mode")


def _require_loopback(peer_host: str) -> None:
    try:
        is_loopback = ip_address(peer_host).is_loopback
    except ValueError as error:
        raise AuthenticationRejected(
            ErrorCode.UNAUTHENTICATED,
            "anonymous authentication requires a valid loopback peer",
        ) from error
    if not is_loopback:
        raise AuthenticationRejected(
            ErrorCode.PERMISSION_DENIED,
            "anonymous authentication is restricted to loopback peers",
        )


class LocalAnonymousSessionAuthenticator:
    def __init__(
        self,
        routing_scope: RoutingScopeId,
        *,
        local_development: bool,
    ) -> None:
        _require_local_mode(local_development)
        self._routing_scope = routing_scope

    async def authenticate_session(self, peer_host: str) -> SessionAuthentication:
        _require_loopback(peer_host)
        return SessionAuthentication(
            principal=SessionPrincipal(),
            routing_scope=self._routing_scope,
        )


class LocalAnonymousBackendAuthenticator:
    def __init__(
        self,
        routing_scope: RoutingScopeId,
        *,
        local_development: bool,
    ) -> None:
        _require_local_mode(local_development)
        self._routing_scope = routing_scope

    async def authenticate_backend(self, peer_host: str) -> BackendAuthentication:
        _require_loopback(peer_host)
        return BackendAuthentication(
            principal=BackendPrincipal(),
            routing_scopes=frozenset({self._routing_scope}),
        )


__all__ = (
    "LocalAnonymousBackendAuthenticator",
    "LocalAnonymousSessionAuthenticator",
)
