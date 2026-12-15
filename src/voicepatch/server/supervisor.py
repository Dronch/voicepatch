import asyncio
import contextlib
import signal
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from voicepatch.observability import NO_OP_TELEMETRY, SafeTelemetry
from voicepatch.ports import Clock, MetricKind, MetricRecord, Telemetry
from voicepatch.runtime.timing import Deadline, DeadlineExceeded, run_with_deadline

from .lifecycle import ProcessLifecycle


class ProcessListener(Protocol):
    async def serve(self) -> None: ...

    async def wait_started(self) -> None: ...

    async def stop_accepting(self) -> None: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class ProcessInitializer(Protocol):
    async def start(self) -> None: ...


class SessionSupervisor(Protocol):
    def bind_task_group(self, task_group: asyncio.TaskGroup) -> None: ...

    async def begin_draining(self) -> None: ...

    async def wait_drained(self) -> None: ...

    async def aclose(self) -> None: ...


class StandaloneSupervisor:
    def __init__(
        self,
        lifecycle: ProcessLifecycle,
        sessions: SessionSupervisor,
        listeners: Sequence[ProcessListener],
        clock: Clock,
        shutdown_timeout_ms: int,
        telemetry: Telemetry = NO_OP_TELEMETRY,
        *,
        initializers: Sequence[ProcessInitializer] = (),
    ) -> None:
        if not listeners:
            raise ValueError("standalone supervisor requires at least one listener")
        if shutdown_timeout_ms <= 0:
            raise ValueError("shutdown_timeout_ms must be positive")
        self._lifecycle = lifecycle
        self._sessions = sessions
        self._listeners = tuple(listeners)
        self._clock = clock
        self._shutdown_timeout_ns = shutdown_timeout_ms * 1_000_000
        self._telemetry = SafeTelemetry(telemetry)
        self._initializers = tuple(initializers)
        self._shutdown_requested = asyncio.Event()
        self._run_called = False

    def request_shutdown(self) -> None:
        self._shutdown_requested.set()

    async def run(self) -> None:
        if self._run_called:
            raise RuntimeError("standalone supervisor can only run once")
        self._run_called = True
        serve_tasks: tuple[asyncio.Task[None], ...] = ()
        try:
            async with asyncio.TaskGroup() as task_group:
                self._sessions.bind_task_group(task_group)
                serve_tasks = tuple(
                    task_group.create_task(
                        listener.serve(),
                        name=f"voicepatch:listener:{index}",
                    )
                    for index, listener in enumerate(self._listeners)
                )
                await asyncio.gather(*(listener.wait_started() for listener in self._listeners))
                await asyncio.gather(*(initializer.start() for initializer in self._initializers))
                self._lifecycle.mark_ready()
                await self._shutdown_requested.wait()
                self._lifecycle.mark_draining()
                try:
                    await run_with_deadline(
                        self._drain(serve_tasks),
                        clock=self._clock,
                        deadline=Deadline.after(self._clock, self._shutdown_timeout_ns),
                    )
                except DeadlineExceeded:
                    self._telemetry.record_metric(
                        MetricRecord(
                            "voicepatch_process_forced_shutdowns_total",
                            MetricKind.COUNTER,
                            1,
                        )
                    )
                    await self._force_close(serve_tasks)
        except BaseException:
            self._lifecycle.mark_failed()
            await asyncio.shield(self._force_close(serve_tasks))
            raise
        self._lifecycle.mark_stopped()

    async def run_with_signals(self) -> None:
        loop = asyncio.get_running_loop()
        installed: list[signal.Signals] = []
        for process_signal in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(process_signal, self.request_shutdown)
            except (NotImplementedError, RuntimeError):
                continue
            installed.append(process_signal)
        try:
            await self.run()
        finally:
            for process_signal in installed:
                loop.remove_signal_handler(process_signal)

    async def _drain(self, serve_tasks: tuple[asyncio.Task[None], ...]) -> None:
        await asyncio.gather(*(listener.stop_accepting() for listener in self._listeners))
        await self._sessions.begin_draining()
        await self._sessions.wait_drained()
        await asyncio.gather(*(listener.aclose() for listener in self._listeners))
        await asyncio.gather(*serve_tasks)
        await self._sessions.aclose()

    async def _force_close(self, serve_tasks: tuple[asyncio.Task[None], ...]) -> None:
        await asyncio.gather(
            self._sessions.aclose(),
            *(listener.aclose() for listener in self._listeners),
            return_exceptions=True,
        )
        for task in serve_tasks:
            if not task.done():
                task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.gather(*serve_tasks, return_exceptions=True)


__all__ = (
    "ProcessInitializer",
    "ProcessListener",
    "SessionSupervisor",
    "StandaloneSupervisor",
)
