import asyncio
import heapq
import itertools
from dataclasses import dataclass, field


@dataclass(order=True, slots=True)
class _Waiter:
    deadline_ns: int
    order: int
    future: asyncio.Future[None] = field(compare=False)


class ManualClock:
    def __init__(self, initial_ns: int = 0) -> None:
        if initial_ns < 0:
            raise ValueError("initial_ns must be non-negative")
        self._now_ns = initial_ns
        self._orders = itertools.count()
        self._waiters: list[_Waiter] = []

    def monotonic_ns(self) -> int:
        return self._now_ns

    @property
    def pending_waiter_count(self) -> int:
        return len(self._waiters)

    async def sleep_until_ns(self, deadline_ns: int) -> None:
        if deadline_ns <= self._now_ns:
            return

        future = asyncio.get_running_loop().create_future()
        waiter = _Waiter(deadline_ns, next(self._orders), future)
        heapq.heappush(self._waiters, waiter)
        try:
            await future
        finally:
            self._remove_waiter(waiter)

    def advance_ns(self, duration_ns: int) -> None:
        if duration_ns < 0:
            raise ValueError("duration_ns must be non-negative")
        self.advance_to_ns(self._now_ns + duration_ns)

    def advance_to_ns(self, timestamp_ns: int) -> None:
        if timestamp_ns < self._now_ns:
            raise ValueError("manual time cannot move backwards")

        self._now_ns = timestamp_ns
        while self._waiters and self._waiters[0].deadline_ns <= timestamp_ns:
            waiter = heapq.heappop(self._waiters)
            if not waiter.future.done():
                waiter.future.set_result(None)

    def _remove_waiter(self, waiter: _Waiter) -> None:
        try:
            self._waiters.remove(waiter)
        except ValueError:
            return
        heapq.heapify(self._waiters)


__all__ = ("ManualClock",)
