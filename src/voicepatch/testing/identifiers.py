from uuid import UUID


class DeterministicIdentifierSource:
    def __init__(self, start: int = 1) -> None:
        if not 0 <= start < 1 << 128:
            raise ValueError("start must fit in a UUID")
        self._next_value = start

    def next_uuid(self) -> UUID:
        if self._next_value >= 1 << 128:
            raise OverflowError("deterministic UUID sequence is exhausted")
        value = UUID(int=self._next_value)
        self._next_value += 1
        return value


__all__ = ("DeterministicIdentifierSource",)
