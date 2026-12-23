from collections.abc import Awaitable, Callable

from starlette.applications import Starlette
from starlette.responses import Response
from starlette.routing import BaseRoute, WebSocketRoute
from starlette.websockets import WebSocket

from .backend import BackendWebSocketEndpoint
from .media import MediaWebSocketEndpoint
from .operations import OperationalHttpAdapter


def _session_route(
    path: str,
    handle: Callable[[WebSocket], Awaitable[None]],
    accepting: Callable[[], bool] | None,
) -> WebSocketRoute:
    if accepting is None:
        return WebSocketRoute(path, handle)

    async def guarded(websocket: WebSocket) -> None:
        if not accepting():
            await websocket.send_denial_response(Response(status_code=503))
            return
        await handle(websocket)

    return WebSocketRoute(path, guarded)


def create_websocket_app(
    *,
    backend: BackendWebSocketEndpoint | None = None,
    media: MediaWebSocketEndpoint | None = None,
    operational: OperationalHttpAdapter | None = None,
    accepting_sessions: Callable[[], bool] | None = None,
) -> Starlette:
    routes: list[BaseRoute] = []
    if backend is not None:
        routes.append(_session_route("/v1/sessions", backend.handle, accepting_sessions))
    if media is not None:
        routes.append(_session_route("/v1/media", media.handle, accepting_sessions))
    if operational is not None:
        routes.extend(operational.routes())
    if not routes:
        raise ValueError("at least one endpoint is required")
    return Starlette(routes=routes)


__all__ = ("create_websocket_app",)
