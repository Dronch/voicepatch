from starlette.applications import Starlette
from starlette.routing import WebSocketRoute

from .backend import BackendWebSocketEndpoint
from .media import MediaWebSocketEndpoint


def create_websocket_app(
    *,
    backend: BackendWebSocketEndpoint | None = None,
    media: MediaWebSocketEndpoint | None = None,
) -> Starlette:
    routes = []
    if backend is not None:
        routes.append(WebSocketRoute("/v1/sessions", backend.handle))
    if media is not None:
        routes.append(WebSocketRoute("/v1/media", media.handle))
    if not routes:
        raise ValueError("at least one WebSocket endpoint is required")
    return Starlette(routes=routes)


__all__ = ("create_websocket_app",)
