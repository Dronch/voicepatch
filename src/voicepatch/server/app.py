from starlette.applications import Starlette
from starlette.routing import BaseRoute, WebSocketRoute

from .backend import BackendWebSocketEndpoint
from .media import MediaWebSocketEndpoint
from .operations import OperationalHttpAdapter


def create_websocket_app(
    *,
    backend: BackendWebSocketEndpoint | None = None,
    media: MediaWebSocketEndpoint | None = None,
    operational: OperationalHttpAdapter | None = None,
) -> Starlette:
    routes: list[BaseRoute] = []
    if backend is not None:
        routes.append(WebSocketRoute("/v1/sessions", backend.handle))
    if media is not None:
        routes.append(WebSocketRoute("/v1/media", media.handle))
    if operational is not None:
        routes.extend(operational.routes())
    if not routes:
        raise ValueError("at least one endpoint is required")
    return Starlette(routes=routes)


__all__ = ("create_websocket_app",)
