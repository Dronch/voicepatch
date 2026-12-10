from typing import Protocol

from voicepatch.contracts import (
    BackendAttachmentRequest,
    BackendAuthentication,
    ErrorCode,
    SessionAuthentication,
)


class AuthenticationRejected(Exception):
    def __init__(self, code: ErrorCode, message: str) -> None:
        if code not in {ErrorCode.UNAUTHENTICATED, ErrorCode.PERMISSION_DENIED}:
            raise ValueError("authentication rejection requires an auth error code")
        if not message.strip():
            raise ValueError("authentication rejection message cannot be blank")
        self.code = code
        self.message = message
        super().__init__(message)


class SessionAuthenticator[CredentialsT](Protocol):
    async def authenticate_session(
        self,
        credentials: CredentialsT,
    ) -> SessionAuthentication: ...


class BackendAuthenticator[CredentialsT](Protocol):
    async def authenticate_backend(
        self,
        credentials: CredentialsT,
    ) -> BackendAuthentication: ...


class BackendAttachmentAuthorizer(Protocol):
    async def authorize_attachment(
        self,
        backend: BackendAuthentication,
        attachment: BackendAttachmentRequest,
    ) -> None: ...


__all__ = (
    "AuthenticationRejected",
    "BackendAttachmentAuthorizer",
    "BackendAuthenticator",
    "SessionAuthenticator",
)
