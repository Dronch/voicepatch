import asyncio

import pytest

from voicepatch.runtime.timing import Deadline, DeadlineExceeded, run_with_deadline
from voicepatch.testing import ManualClock


@pytest.mark.asyncio
async def test_manual_clock_wakes_due_waiters_in_registration_order() -> None:
    clock = ManualClock()
    wake_order: list[str] = []

    async def wait(name: str) -> None:
        await clock.sleep_until_ns(10)
        wake_order.append(name)

    tasks = [asyncio.create_task(wait(name)) for name in ("first", "second", "third")]
    await asyncio.sleep(0)

    clock.advance_to_ns(9)
    completed_before_deadline = any(task.done() for task in tasks)
    clock.advance_ns(1)
    await asyncio.gather(*tasks)

    assert not completed_before_deadline
    assert wake_order == ["first", "second", "third"]
    assert clock.pending_waiter_count == 0


@pytest.mark.asyncio
async def test_manual_clock_removes_cancelled_waiter() -> None:
    clock = ManualClock()
    task = asyncio.create_task(clock.sleep_until_ns(10))
    await asyncio.sleep(0)
    pending_before_cancel = clock.pending_waiter_count
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert pending_before_cancel == 1
    assert clock.pending_waiter_count == 0


@pytest.mark.asyncio
async def test_deadline_cancels_the_operation() -> None:
    clock = ManualClock()
    operation_started = asyncio.Event()
    operation_cancelled = asyncio.Event()

    async def operation() -> None:
        operation_started.set()
        try:
            await asyncio.Future()
        finally:
            operation_cancelled.set()

    task = asyncio.create_task(
        run_with_deadline(
            operation(),
            clock=clock,
            deadline=Deadline.after(clock, 10),
        )
    )
    await operation_started.wait()
    pending_before_deadline = clock.pending_waiter_count
    clock.advance_ns(10)
    with pytest.raises(DeadlineExceeded):
        await task

    assert pending_before_deadline == 1
    assert operation_cancelled.is_set()
    assert clock.pending_waiter_count == 0


@pytest.mark.asyncio
async def test_completed_operation_removes_deadline_waiter() -> None:
    clock = ManualClock()
    result: asyncio.Future[str] = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(
        run_with_deadline(
            result,
            clock=clock,
            deadline=Deadline.after(clock, 10),
        )
    )
    await asyncio.sleep(0)
    await asyncio.sleep(0)

    result.set_result("done")
    completed_result = await task

    assert completed_result == "done"
    assert clock.pending_waiter_count == 0


def test_manual_clock_cannot_move_backwards() -> None:
    clock = ManualClock(initial_ns=10)

    with pytest.raises(ValueError):
        clock.advance_to_ns(9)
