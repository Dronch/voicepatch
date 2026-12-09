import asyncio
import contextlib
import time
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Any, Self

from voicepatch.ports import Clock


class SystemClock:
    def monotonic_ns(self) -> int:
        return time.monotonic_ns()

    async def sleep_until_ns(self, deadline_ns: int) -> None:
        remaining_ns = deadline_ns - self.monotonic_ns()
        if remaining_ns > 0:
            await asyncio.sleep(remaining_ns / 1_000_000_000)


@dataclass(frozen=True, slots=True)
class Deadline:
    expires_at_ns: int

    def __post_init__(self) -> None:
        if self.expires_at_ns < 0:
            raise ValueError("expires_at_ns must be non-negative")

    @classmethod
    def after(cls, clock: Clock, timeout_ns: int) -> Self:
        if timeout_ns < 0:
            raise ValueError("timeout_ns must be non-negative")
        return cls(clock.monotonic_ns() + timeout_ns)

    def expired(self, clock: Clock) -> bool:
        return clock.monotonic_ns() >= self.expires_at_ns

    def remaining_ns(self, clock: Clock) -> int:
        return max(0, self.expires_at_ns - clock.monotonic_ns())


class DeadlineExceeded(TimeoutError):
    def __init__(self, deadline: Deadline) -> None:
        super().__init__(f"deadline {deadline.expires_at_ns}ns exceeded")
        self.deadline = deadline


async def run_with_deadline[T](
    operation: Awaitable[T],
    *,
    clock: Clock,
    deadline: Deadline,
) -> T:
    operation_task = asyncio.ensure_future(operation)
    if deadline.expired(clock):
        await _cancel_and_wait(operation_task)
        raise DeadlineExceeded(deadline)

    deadline_task = asyncio.create_task(clock.sleep_until_ns(deadline.expires_at_ns))
    try:
        done, _ = await asyncio.wait(
            (operation_task, deadline_task),
            return_when=asyncio.FIRST_COMPLETED,
        )
        if operation_task in done:
            return await operation_task

        await deadline_task
        if operation_task.done():
            return await operation_task

        await _cancel_and_wait(operation_task)
        raise DeadlineExceeded(deadline)
    except BaseException:
        await _cancel_and_wait(operation_task)
        raise
    finally:
        await _cancel_and_wait(deadline_task)


async def _cancel_and_wait(task: asyncio.Future[Any]) -> None:
    if not task.done():
        task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


__all__ = (
    "Deadline",
    "DeadlineExceeded",
    "SystemClock",
    "run_with_deadline",
)
