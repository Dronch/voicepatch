from typing import Protocol


class Clock(Protocol):
    def monotonic_ns(self) -> int: ...

    async def sleep_until_ns(self, deadline_ns: int) -> None: ...


__all__ = ("Clock",)
