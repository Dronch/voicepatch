import asyncio
import socket

import pytest

from voicepatch.server import (
    OperationalHttpAdapter,
    ProcessLifecycle,
    UvicornListener,
    create_websocket_app,
)


def _available_port() -> int:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    port = int(listener.getsockname()[1])
    listener.close()
    return port


@pytest.mark.asyncio
async def test_uvicorn_listener_starts_and_closes_without_owning_signals() -> None:
    port = _available_port()
    app = create_websocket_app(operational=OperationalHttpAdapter(ProcessLifecycle()))
    listener = UvicornListener(app, "127.0.0.1", port, 64 * 1024)
    serving = asyncio.create_task(listener.serve())

    await listener.wait_started()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(b"GET /livez HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
    await writer.drain()
    response = await reader.read()
    writer.close()
    await writer.wait_closed()
    await listener.aclose()
    await serving

    assert response.startswith(b"HTTP/1.1 200 OK")
