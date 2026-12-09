from typing import Protocol
from uuid import UUID


class IdentifierSource(Protocol):
    def next_uuid(self) -> UUID: ...


__all__ = ("IdentifierSource",)
