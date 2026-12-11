from typing import Any

import pytest
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from voicepatch.server import OperationalHttpAdapter, ProcessLifecycle, create_websocket_app


async def _status(app: Any, path: str) -> int:
    route = next(item for item in app.routes if isinstance(item, Route) and item.path == path)
    request = Request(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 1),
            "server": ("127.0.0.1", 80),
            "root_path": "",
        }
    )
    response = await route.endpoint(request)
    assert isinstance(response, Response)
    return response.status_code


@pytest.mark.asyncio
async def test_operational_health_tracks_lifecycle_without_metrics_route() -> None:
    lifecycle = ProcessLifecycle()
    app = create_websocket_app(operational=OperationalHttpAdapter(lifecycle))

    starting = (
        await _status(app, "/livez"),
        await _status(app, "/readyz"),
        await _status(app, "/startupz"),
    )
    lifecycle.mark_ready()
    ready = (
        await _status(app, "/livez"),
        await _status(app, "/readyz"),
        await _status(app, "/startupz"),
    )
    lifecycle.mark_draining()
    draining = (
        await _status(app, "/livez"),
        await _status(app, "/readyz"),
        await _status(app, "/startupz"),
    )
    paths = {route.path for route in app.routes if isinstance(route, Route)}

    assert starting == (200, 503, 503)
    assert ready == (200, 200, 200)
    assert draining == (200, 503, 200)
    assert "/metrics" not in paths
