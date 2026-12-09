from uuid import UUID

import pytest

from voicepatch.ports import IdentifierSource
from voicepatch.testing import DeterministicIdentifierSource


def _next_uuid(source: IdentifierSource) -> UUID:
    return source.next_uuid()


def test_deterministic_identifier_source_is_repeatable() -> None:
    first = DeterministicIdentifierSource(start=42)
    second = DeterministicIdentifierSource(start=42)

    first_values = [_next_uuid(first), _next_uuid(first)]
    second_values = [
        _next_uuid(second),
        _next_uuid(second),
    ]
    next_value = first.next_uuid()

    assert first_values == second_values
    assert next_value.int == 44


@pytest.mark.parametrize("start", [-1, 1 << 128])
def test_deterministic_identifier_source_rejects_invalid_start(start: int) -> None:
    with pytest.raises(ValueError):
        DeterministicIdentifierSource(start=start)
