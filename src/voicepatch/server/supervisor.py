import asyncio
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


@runtime_checkable
class ProcessResource(ProcessInitializer, Protocol):
    async def aclose(self) -> None: ...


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
        self._started_resources: list[ProcessResource] = []
        self._shutdown_requested = asyncio.Event()
        self._run_called = False

    def request_shutdown(self) -> None:
        self._shutdown_requested.set()

    async def run(self) -> None:
        if self._run_called:
            raise RuntimeError("standalone supervisor can only run once")
        self._run_called = True
        serve_tasks: tuple[asyncio.Task[None], ...] = ()
        shutdown_deadline: Deadline | None = None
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
                if await self._start_until_shutdown():
                    self._lifecycle.mark_ready()
                    await self._shutdown_requested.wait()
                    self._lifecycle.mark_draining()
                shutdown_deadline = Deadline.after(self._clock, self._shutdown_timeout_ns)
                await self._shutdown(serve_tasks, shutdown_deadline)
        except BaseException:
            self._lifecycle.mark_failed()
            await self._shutdown(
                serve_tasks,
                shutdown_deadline or Deadline.after(self._clock, self._shutdown_timeout_ns),
                drain=False,
            )
            raise
        self._lifecycle.mark_stopped()

    async def _start_until_shutdown(self) -> bool:
        startup = asyncio.create_task(self._start())
        stopping = asyncio.create_task(self._shutdown_requested.wait())
        try:
            await asyncio.wait((startup, stopping), return_when=asyncio.FIRST_COMPLETED)
            if startup.done():
                await startup
            return not self._shutdown_requested.is_set()
        finally:
            for task in (startup, stopping):
                if not task.done():
                    task.cancel()
            await asyncio.gather(startup, stopping, return_exceptions=True)

    async def _start(self) -> None:
        async with asyncio.TaskGroup() as task_group:
            for listener in self._listeners:
                task_group.create_task(listener.wait_started())
        async with asyncio.TaskGroup() as task_group:
            for initializer in self._initializers:
                task_group.create_task(self._start_initializer(initializer))

    async def _start_initializer(self, initializer: ProcessInitializer) -> None:
        if isinstance(initializer, ProcessResource):
            self._started_resources.append(initializer)
        await initializer.start()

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

    async def _drain(self) -> None:
        await asyncio.gather(*(listener.stop_accepting() for listener in self._listeners))
        await self._sessions.begin_draining()
        await self._sessions.wait_drained()

    async def _shutdown(
        self,
        serve_tasks: tuple[asyncio.Task[None], ...],
        deadline: Deadline,
        *,
        drain: bool = True,
    ) -> None:
        cleanup_reserve_ns = min(self._shutdown_timeout_ns // 4, 1_000_000_000)
        forced = False
        try:
            if drain:
                try:
                    await run_with_deadline(
                        self._drain(),
                        clock=self._clock,
                        deadline=Deadline(deadline.expires_at_ns - cleanup_reserve_ns),
                    )
                except DeadlineExceeded:
                    forced = True
            try:
                await run_with_deadline(
                    self._sessions.aclose(),
                    clock=self._clock,
                    deadline=Deadline(deadline.expires_at_ns - cleanup_reserve_ns // 2),
                )
            except DeadlineExceeded:
                forced = True
            except Exception:
                self._record_cleanup_errors("sessions", 1)
            try:
                await run_with_deadline(
                    self._close_resources(serve_tasks),
                    clock=self._clock,
                    deadline=deadline,
                )
            except DeadlineExceeded:
                forced = True
        finally:
            if forced:
                self._telemetry.record_metric(
                    MetricRecord("voicepatch_process_forced_shutdowns_total", MetricKind.COUNTER, 1)
                )
            for task in serve_tasks:
                if not task.done():
                    task.cancel()

    async def _close_resources(self, serve_tasks: tuple[asyncio.Task[None], ...]) -> None:
        resources = tuple(self._started_resources)
        self._started_resources.clear()
        results = await asyncio.gather(
            *(resource.aclose() for resource in resources),
            return_exceptions=True,
        )
        self._record_cleanup_errors(
            "resources", sum(isinstance(item, BaseException) for item in results)
        )
        results = await asyncio.gather(
            *(listener.aclose() for listener in self._listeners), return_exceptions=True
        )
        self._record_cleanup_errors(
            "listeners", sum(isinstance(item, BaseException) for item in results)
        )
        await asyncio.gather(*serve_tasks, return_exceptions=True)

    def _record_cleanup_errors(self, resource: str, count: int) -> None:
        if count:
            self._telemetry.record_metric(
                MetricRecord(
                    "voicepatch_process_cleanup_errors_total",
                    MetricKind.COUNTER,
                    count,
                    attributes=(("resource", resource),),
                )
            )


__all__ = (
    "ProcessInitializer",
    "ProcessListener",
    "ProcessResource",
    "SessionSupervisor",
    "StandaloneSupervisor",
)
