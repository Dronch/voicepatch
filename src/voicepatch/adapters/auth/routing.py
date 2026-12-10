from voicepatch.contracts import BackendAttachmentRequest, BackendAuthentication, ErrorCode
from voicepatch.ports import AuthenticationRejected


class RoutingScopeAuthorizer:
    async def authorize_attachment(
        self,
        backend: BackendAuthentication,
        attachment: BackendAttachmentRequest,
    ) -> None:
        if attachment.routing_scope not in backend.routing_scopes:
            raise AuthenticationRejected(
                ErrorCode.PERMISSION_DENIED,
                "backend is not authorized for the session routing scope",
            )


__all__ = ("RoutingScopeAuthorizer",)
