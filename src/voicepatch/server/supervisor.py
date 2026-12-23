import asyncio
import signal
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from voicepatch.observability import NO_OP_TELEMETRY, TelemetryEmitter
from voicepatch.ports import Clock, LogLevel, MetricKind, MetricRecord, Telemetry, TraceStatus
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
        event_loop_interval_ms: int | None = None,
    ) -> None:
        if not listeners:
            raise ValueError("standalone supervisor requires at least one listener")
        if shutdown_timeout_ms <= 0:
            raise ValueError("shutdown_timeout_ms must be positive")
        if event_loop_interval_ms is not None and event_loop_interval_ms <= 0:
            raise ValueError("event_loop_interval_ms must be positive")
        self._lifecycle = lifecycle
        self._sessions = sessions
        self._listeners = tuple(listeners)
        self._clock = clock
        self._shutdown_timeout_ns = shutdown_timeout_ms * 1_000_000
        self._telemetry = TelemetryEmitter(telemetry, clock)
        self._event_loop_interval_ms = event_loop_interval_ms
        self._initializers = tuple(initializers)
        self._telemetry_resource = (
            telemetry
            if isinstance(telemetry, ProcessResource)
            and any(resource is telemetry for resource in self._initializers)
            else None
        )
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
                probe = (
                    task_group.create_task(
                        self._measure_event_loop_lag(self._event_loop_interval_ms)
                    )
                    if self._event_loop_interval_ms is not None
                    else None
                )
                try:
                    if await self._start_until_shutdown():
                        self._lifecycle.mark_ready()
                        self._telemetry.log("process.ready", LogLevel.INFO)
                        await self._shutdown_requested.wait()
                        self._lifecycle.mark_draining()
                        self._telemetry.log("process.draining", LogLevel.INFO)
                    shutdown_deadline = Deadline.after(self._clock, self._shutdown_timeout_ns)
                    await self._shutdown(serve_tasks, shutdown_deadline)
                finally:
                    if probe is not None:
                        probe.cancel()
        except BaseException:
            self._lifecycle.mark_failed()
            self._telemetry.log("process.failed", LogLevel.ERROR)
            await self._shutdown(
                serve_tasks,
                shutdown_deadline or Deadline.after(self._clock, self._shutdown_timeout_ns),
                drain=False,
            )
            raise
        self._lifecycle.mark_stopped()

    async def _measure_event_loop_lag(self, interval_ms: int) -> None:
        interval_ns = interval_ms * 1_000_000
        while True:
            expected_ns = self._clock.monotonic_ns() + interval_ns
            await self._clock.sleep_until_ns(expected_ns)
            self._telemetry.metric(
                "voicepatch_event_loop_lag_ms",
                MetricKind.HISTOGRAM,
                max(0, self._clock.monotonic_ns() - expected_ns) / 1_000_000,
                unit="ms",
            )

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
        if self._telemetry_resource is not None:
            await self._start_initializer(self._telemetry_resource)
        async with asyncio.TaskGroup() as task_group:
            for initializer in self._initializers:
                if initializer is not self._telemetry_resource:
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
                drain_started_ns = self._clock.monotonic_ns()
                drain_completed = False
                try:
                    await run_with_deadline(
                        self._drain(),
                        clock=self._clock,
                        deadline=Deadline(deadline.expires_at_ns - cleanup_reserve_ns),
                    )
                    drain_completed = True
                except DeadlineExceeded:
                    forced = True
                    self._report_forced_shutdown()
                finally:
                    drain_finished_ns = self._clock.monotonic_ns()
                    self._telemetry.metric(
                        "voicepatch_process_drain_ms",
                        MetricKind.HISTOGRAM,
                        (drain_finished_ns - drain_started_ns) / 1_000_000,
                        unit="ms",
                    )
                    self._telemetry.trace(
                        "voicepatch.process.drain",
                        drain_started_ns,
                        drain_finished_ns,
                        status=TraceStatus.OK if drain_completed else TraceStatus.ERROR,
                    )
            try:
                await run_with_deadline(
                    self._sessions.aclose(),
                    clock=self._clock,
                    deadline=Deadline(deadline.expires_at_ns - cleanup_reserve_ns // 2),
                )
            except DeadlineExceeded:
                if not forced:
                    self._report_forced_shutdown()
                forced = True
            except Exception:
                self._record_cleanup_errors("sessions", 1)
            telemetry = self._telemetry_resource
            flush_telemetry = telemetry is not None and any(
                resource is telemetry for resource in self._started_resources
            )
            telemetry_reserve_ns = cleanup_reserve_ns // 4 if flush_telemetry else 0
            try:
                await run_with_deadline(
                    self._close_resources(serve_tasks),
                    clock=self._clock,
                    deadline=Deadline(deadline.expires_at_ns - telemetry_reserve_ns),
                )
            except DeadlineExceeded:
                if not forced:
                    self._report_forced_shutdown()
                forced = True
            if telemetry is not None and flush_telemetry:
                self._started_resources.remove(telemetry)
                try:
                    await run_with_deadline(
                        telemetry.aclose(), clock=self._clock, deadline=deadline
                    )
                except DeadlineExceeded:
                    if not forced:
                        self._report_forced_shutdown()
                except Exception:
                    self._record_cleanup_errors("telemetry", 1)
        finally:
            for task in serve_tasks:
                if not task.done():
                    task.cancel()

    async def _close_resources(self, serve_tasks: tuple[asyncio.Task[None], ...]) -> None:
        telemetry = self._telemetry_resource
        resources = tuple(
            resource for resource in self._started_resources if resource is not telemetry
        )
        self._started_resources[:] = [
            resource for resource in self._started_resources if resource is telemetry
        ]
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

    def _report_forced_shutdown(self) -> None:
        self._telemetry.metric("voicepatch_process_forced_shutdowns_total", MetricKind.COUNTER, 1)
        self._telemetry.log("process.shutdown_forced", LogLevel.WARNING)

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
