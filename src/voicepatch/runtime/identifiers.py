from uuid import UUID, uuid4


class RandomIdentifierSource:
    def next_uuid(self) -> UUID:
        return uuid4()


__all__ = ("RandomIdentifierSource",)
