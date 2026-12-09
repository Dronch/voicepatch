import asyncio
from collections.abc import AsyncGenerator, Iterable
from dataclasses import dataclass


class AsyncGate:
    def __init__(self) -> None:
        self._entered = asyncio.Event()
        self._released = asyncio.Event()

    async def wait(self) -> None:
        self._entered.set()
        await self._released.wait()

    async def wait_until_entered(self) -> None:
        await self._entered.wait()

    def release(self) -> None:
        self._released.set()


@dataclass(frozen=True, slots=True)
class AsyncOperationScenario:
    gate: AsyncGate | None = None
    error: Exception | None = None

    async def run(self) -> None:
        if self.gate is not None:
            await self.gate.wait()
        if self.error is not None:
            raise self.error


class AsyncStreamScenario[T]:
    def __init__(
        self,
        items: Iterable[T] = (),
        *,
        start: AsyncOperationScenario | None = None,
        end: AsyncOperationScenario | None = None,
    ) -> None:
        self._items = tuple(items)
        self._start = start
        self._end = end

    async def iterate(self) -> AsyncGenerator[T, None]:
        if self._start is not None:
            await self._start.run()
        for item in self._items:
            yield item
        if self._end is not None:
            await self._end.run()


async def run_scenario(scenario: AsyncOperationScenario | None) -> None:
    if scenario is not None:
        await scenario.run()


def ensure_open(closed: bool, resource: str) -> None:
    if closed:
        raise RuntimeError(f"{resource} is closed")


__all__ = (
    "AsyncGate",
    "AsyncOperationScenario",
    "AsyncStreamScenario",
)
