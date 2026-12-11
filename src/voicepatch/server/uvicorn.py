import asyncio
import contextlib
import socket
from collections.abc import Iterator
from typing import Any

import uvicorn


class _SupervisorUvicornServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config, startup_done: asyncio.Event) -> None:
        super().__init__(config)
        self._startup_done = startup_done
        self.startup_error: BaseException | None = None

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        try:
            await super().startup(sockets)
        except BaseException as error:
            self.startup_error = error
            raise
        finally:
            self._startup_done.set()

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield


class UvicornListener:
    def __init__(
        self,
        app: Any,
        host: str,
        port: int,
        max_websocket_message_bytes: int,
    ) -> None:
        if not host.strip():
            raise ValueError("host cannot be blank")
        if not 1 <= port <= 65_535:
            raise ValueError("port must be between 1 and 65535")
        if max_websocket_message_bytes <= 0:
            raise ValueError("max_websocket_message_bytes must be positive")
        self._app = app
        self._host = host
        self._port = port
        self._max_websocket_message_bytes = max_websocket_message_bytes
        self._startup_done = asyncio.Event()
        self._server: _SupervisorUvicornServer | None = None
        self._socket: socket.socket | None = None
        self._startup_error: BaseException | None = None
        self._close_requested = False

    async def serve(self) -> None:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((self._host, self._port))
            listener.listen()
            listener.setblocking(False)
        except BaseException as error:
            listener.close()
            self._startup_error = error
            self._startup_done.set()
            raise
        self._socket = listener
        server = _SupervisorUvicornServer(
            uvicorn.Config(
                self._app,
                host=self._host,
                port=self._port,
                lifespan="off",
                log_level="warning",
                ws="websockets-sansio",
                ws_max_size=self._max_websocket_message_bytes,
                ws_per_message_deflate=False,
            ),
            self._startup_done,
        )
        self._server = server
        if self._close_requested:
            server.should_exit = True
        try:
            await server.serve(sockets=[listener])
            if not self._close_requested:
                raise RuntimeError("listener stopped unexpectedly")
        except BaseException as error:
            if not self._startup_done.is_set():
                self._startup_error = error
                self._startup_done.set()
            raise
        finally:
            listener.close()

    async def wait_started(self) -> None:
        await self._startup_done.wait()
        error = self._startup_error
        server = self._server
        if error is not None:
            raise RuntimeError("listener failed before bind") from error
        if server is None:
            raise RuntimeError("listener stopped before startup")
        if server.startup_error is not None:
            raise RuntimeError("listener startup failed") from server.startup_error
        if not server.started:
            raise RuntimeError("listener did not reach started state")

    async def stop_accepting(self) -> None:
        return

    async def aclose(self) -> None:
        self._close_requested = True
        server = self._server
        if server is not None:
            server.should_exit = True


__all__ = ("UvicornListener",)
