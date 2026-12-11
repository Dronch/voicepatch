from typing import Protocol

from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from .lifecycle import ProcessLifecycle


class MetricsExporter(Protocol):
    @property
    def content_type(self) -> str: ...

    async def render(self) -> bytes: ...


class OperationalHttpAdapter:
    def __init__(
        self,
        lifecycle: ProcessLifecycle,
        metrics_exporter: MetricsExporter | None = None,
    ) -> None:
        self._lifecycle = lifecycle
        self._metrics_exporter = metrics_exporter

    def routes(self) -> tuple[Route, ...]:
        routes = [
            Route("/livez", self._live),
            Route("/readyz", self._ready),
            Route("/startupz", self._startup),
        ]
        if self._metrics_exporter is not None:
            routes.append(Route("/metrics", self._metrics))
        return tuple(routes)

    async def _live(self, request: Request) -> Response:
        del request
        return _health_response(self._lifecycle.is_live)

    async def _ready(self, request: Request) -> Response:
        del request
        return _health_response(self._lifecycle.is_ready)

    async def _startup(self, request: Request) -> Response:
        del request
        return _health_response(self._lifecycle.startup_complete)

    async def _metrics(self, request: Request) -> Response:
        del request
        exporter = self._metrics_exporter
        if exporter is None:
            return Response(status_code=404)
        return Response(
            content=await exporter.render(),
            headers={"content-type": exporter.content_type},
        )


def _health_response(healthy: bool) -> Response:
    return Response(
        content="ok\n" if healthy else "unavailable\n",
        media_type="text/plain",
        status_code=200 if healthy else 503,
    )


__all__ = ("MetricsExporter", "OperationalHttpAdapter")
