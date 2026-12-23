import asyncio

import pytest

from voicepatch.ports import TraceStatus
from voicepatch.server import ProcessLifecycle, ProcessPhase, StandaloneSupervisor
from voicepatch.testing import ManualClock, TelemetryRecorder


class _Listener:
    def __init__(self, *, startup_error: Exception | None = None) -> None:
        self._startup_error = startup_error
        self._started = asyncio.Event()
        self._closed = asyncio.Event()
        self.stop_accepting_count = 0
        self.close_count = 0

    async def serve(self) -> None:
        self._started.set()
        await self._closed.wait()

    async def wait_started(self) -> None:
        await self._started.wait()
        if self._startup_error is not None:
            raise self._startup_error

    async def stop_accepting(self) -> None:
        self.stop_accepting_count += 1

    async def aclose(self) -> None:
        self.close_count += 1
        self._closed.set()


class _Sessions:
    def __init__(self, *, block_drain: bool = False) -> None:
        self._block_drain = block_drain
        self._drained = asyncio.Event()
        self.begin_count = 0
        self.close_count = 0
        self.task_group: asyncio.TaskGroup | None = None

    def bind_task_group(self, task_group: asyncio.TaskGroup) -> None:
        self.task_group = task_group

    async def begin_draining(self) -> None:
        self.begin_count += 1
        if not self._block_drain:
            self._drained.set()

    async def wait_drained(self) -> None:
        await self._drained.wait()

    async def aclose(self) -> None:
        self.close_count += 1
        self._drained.set()


class _Initializer:
    def __init__(
        self, *, startup_error: Exception | None = None, block_close: bool = False
    ) -> None:
        self._startup_error = startup_error
        self._block_close = block_close
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.closing = asyncio.Event()
        self.start_exited = asyncio.Event()
        self.start_count = 0

    async def start(self) -> None:
        self.start_count += 1
        self.started.set()
        try:
            if self._startup_error is not None:
                raise self._startup_error
            await self.release.wait()
        finally:
            self.start_exited.set()

    async def aclose(self) -> None:
        assert self.start_exited.is_set()
        self.closing.set()
        if self._block_close:
            await asyncio.Future[None]()


async def _wait_for_phase(lifecycle: ProcessLifecycle, phase: ProcessPhase) -> None:
    for _ in range(100):
        if lifecycle.phase is phase:
            return
        await asyncio.sleep(0)
    raise AssertionError(f"process did not reach {phase}")


@pytest.mark.asyncio
async def test_supervisor_marks_unready_before_graceful_drain() -> None:
    lifecycle = ProcessLifecycle()
    sessions = _Sessions()
    listener = _Listener()
    supervisor = StandaloneSupervisor(
        lifecycle,
        sessions,
        (listener,),
        ManualClock(),
        1_000,
    )
    running = asyncio.create_task(supervisor.run())
    await _wait_for_phase(lifecycle, ProcessPhase.READY)

    supervisor.request_shutdown()
    await running

    assert lifecycle.phase is ProcessPhase.STOPPED
    assert sessions.begin_count == 1
    assert sessions.close_count == 1
    assert listener.stop_accepting_count == 1
    assert listener.close_count == 1


@pytest.mark.asyncio
async def test_supervisor_stays_unready_while_initializers_warm_up() -> None:
    lifecycle = ProcessLifecycle()
    sessions = _Sessions()
    listener = _Listener()
    initializer = _Initializer()
    supervisor = StandaloneSupervisor(
        lifecycle,
        sessions,
        (listener,),
        ManualClock(),
        1_000,
        initializers=(initializer,),
    )
    running = asyncio.create_task(supervisor.run())
    await initializer.started.wait()

    assert lifecycle.phase is ProcessPhase.STARTING
    assert not lifecycle.is_ready
    assert not lifecycle.startup_complete

    initializer.release.set()
    await _wait_for_phase(lifecycle, ProcessPhase.READY)
    supervisor.request_shutdown()
    await running

    assert initializer.start_count == 1


@pytest.mark.asyncio
async def test_supervisor_forces_cleanup_after_shared_deadline() -> None:
    clock = ManualClock()
    telemetry = TelemetryRecorder()
    lifecycle = ProcessLifecycle(telemetry)
    sessions = _Sessions(block_drain=True)
    listener = _Listener()
    supervisor = StandaloneSupervisor(
        lifecycle,
        sessions,
        (listener,),
        clock,
        100,
        telemetry,
        event_loop_interval_ms=10,
    )
    running = asyncio.create_task(supervisor.run())
    await _wait_for_phase(lifecycle, ProcessPhase.READY)
    clock.advance_ns(15_000_000)
    supervisor.request_shutdown()
    await _wait_for_phase(lifecycle, ProcessPhase.DRAINING)
    for _ in range(100):
        if clock.pending_waiter_count == 2:
            break
        await asyncio.sleep(0)

    clock.advance_ns(75_000_000)
    await running

    assert lifecycle.phase is ProcessPhase.STOPPED
    assert sessions.close_count == 1
    assert listener.close_count == 1
    assert any(
        metric.name == "voicepatch_process_forced_shutdowns_total" for metric in telemetry.metrics
    )
    assert any(log.event == "process.shutdown_forced" for log in telemetry.logs)
    assert any(
        trace.name == "voicepatch.process.drain" and trace.status is TraceStatus.ERROR
        for trace in telemetry.traces
    )
    assert [
        metric.value for metric in telemetry.metrics if metric.name == "voicepatch_process_drain_ms"
    ] == [75]
    assert any(
        metric.name == "voicepatch_event_loop_lag_ms" and metric.value == 5
        for metric in telemetry.metrics
    )


@pytest.mark.asyncio
async def test_supervisor_rolls_back_startup_failure() -> None:
    lifecycle = ProcessLifecycle()
    sessions = _Sessions()
    listener = _Listener(startup_error=RuntimeError("bind failed"))
    supervisor = StandaloneSupervisor(
        lifecycle,
        sessions,
        (listener,),
        ManualClock(),
        1_000,
    )

    with pytest.raises(ExceptionGroup):
        await supervisor.run()

    assert lifecycle.phase is ProcessPhase.FAILED
    assert sessions.close_count == 1
    assert listener.close_count == 1


@pytest.mark.asyncio
async def test_supervisor_stays_failed_when_initializer_fails() -> None:
    lifecycle = ProcessLifecycle()
    sessions = _Sessions()
    listener = _Listener()
    warming = _Initializer()
    initializer = _Initializer(startup_error=RuntimeError("model load failed"))
    supervisor = StandaloneSupervisor(
        lifecycle,
        sessions,
        (listener,),
        ManualClock(),
        1_000,
        initializers=(warming, initializer),
    )

    with pytest.raises(ExceptionGroup):
        await supervisor.run()

    assert lifecycle.phase is ProcessPhase.FAILED
    assert not lifecycle.is_ready
    assert sessions.close_count == 1
    assert listener.close_count == 1
    assert warming.closing.is_set()
    assert initializer.closing.is_set()


@pytest.mark.asyncio
async def test_supervisor_worker_close_shares_the_process_deadline() -> None:
    clock = ManualClock()
    telemetry = TelemetryRecorder()
    lifecycle = ProcessLifecycle(telemetry)
    listener = _Listener()
    worker = _Initializer(block_close=True)
    worker.release.set()
    supervisor = StandaloneSupervisor(
        lifecycle,
        _Sessions(block_drain=True),
        (listener,),
        clock,
        100,
        telemetry,
        initializers=(worker,),
    )
    running = asyncio.create_task(supervisor.run())
    await _wait_for_phase(lifecycle, ProcessPhase.READY)

    supervisor.request_shutdown()
    await _wait_for_phase(lifecycle, ProcessPhase.DRAINING)
    clock.advance_ns(75_000_000)
    await worker.closing.wait()
    clock.advance_ns(25_000_000)
    await running

    assert lifecycle.phase is ProcessPhase.STOPPED
    assert clock.monotonic_ns() == 100_000_000
    assert (
        sum(
            metric.value
            for metric in telemetry.metrics
            if metric.name == "voicepatch_process_forced_shutdowns_total"
        )
        == 1
    )
