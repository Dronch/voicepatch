import asyncio
from collections import deque


class ControlQueueClosed(RuntimeError):
    pass


class ControlQueueFull(RuntimeError):
    pass


class ControlQueueEmpty(RuntimeError):
    pass


class BoundedControlQueue[T]:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self._items: deque[T] = deque()
        self._getters: deque[asyncio.Future[None]] = deque()
        self._putters: deque[asyncio.Future[None]] = deque()
        self._closed = False

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def closed(self) -> bool:
        return self._closed

    def qsize(self) -> int:
        return len(self._items)

    async def put(self, item: T) -> None:
        while len(self._items) >= self._capacity:
            if self._closed:
                raise ControlQueueClosed
            waiter = asyncio.get_running_loop().create_future()
            self._putters.append(waiter)
            try:
                await waiter
            finally:
                _remove_waiter(self._putters, waiter)
                if len(self._items) < self._capacity:
                    _wake_next(self._putters)

        if self._closed:
            raise ControlQueueClosed
        self._items.append(item)
        _wake_next(self._getters)

    def put_nowait(self, item: T) -> None:
        if self._closed:
            raise ControlQueueClosed
        if len(self._items) >= self._capacity:
            raise ControlQueueFull
        self._items.append(item)
        _wake_next(self._getters)

    async def get(self) -> T:
        while not self._items:
            if self._closed:
                raise ControlQueueClosed
            waiter = asyncio.get_running_loop().create_future()
            self._getters.append(waiter)
            try:
                await waiter
            finally:
                _remove_waiter(self._getters, waiter)
                if self._items:
                    _wake_next(self._getters)

        item = self._items.popleft()
        _wake_next(self._putters)
        return item

    def get_nowait(self) -> T:
        if self._items:
            item = self._items.popleft()
            _wake_next(self._putters)
            return item
        if self._closed:
            raise ControlQueueClosed
        raise ControlQueueEmpty

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _wake_all(self._getters)
        _wake_all(self._putters)


def _remove_waiter(
    waiters: deque[asyncio.Future[None]],
    waiter: asyncio.Future[None],
) -> None:
    try:
        waiters.remove(waiter)
    except ValueError:
        return


def _wake_next(waiters: deque[asyncio.Future[None]]) -> None:
    while waiters:
        waiter = waiters.popleft()
        if not waiter.done():
            waiter.set_result(None)
            return


def _wake_all(waiters: deque[asyncio.Future[None]]) -> None:
    while waiters:
        waiter = waiters.popleft()
        if not waiter.done():
            waiter.set_result(None)


__all__ = (
    "BoundedControlQueue",
    "ControlQueueClosed",
    "ControlQueueEmpty",
    "ControlQueueFull",
)
