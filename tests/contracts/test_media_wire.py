import json
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import TypeAdapter, ValidationError

from voicepatch.contracts import MediaHandshakeRequest, MediaHandshakeResponse

FIXTURES = Path(__file__).parent / "fixtures" / "protocol_v1" / "media"


def _load_fixture(name: str) -> dict[str, Any]:
    value = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


HANDSHAKE_REQUEST_ADAPTER = TypeAdapter[MediaHandshakeRequest](cast(Any, MediaHandshakeRequest))
HANDSHAKE_RESPONSE_ADAPTER = TypeAdapter[MediaHandshakeResponse](cast(Any, MediaHandshakeResponse))


@pytest.mark.parametrize(
    ("name", "adapter"),
    [
        ("media-connect.json", HANDSHAKE_REQUEST_ADAPTER),
        ("media-accepted.json", HANDSHAKE_RESPONSE_ADAPTER),
    ],
)
def test_media_fixture_matches_directional_contract(
    name: str,
    adapter: TypeAdapter[Any],
) -> None:
    fixture = _load_fixture(name)

    parsed = adapter.validate_python(fixture)

    assert parsed is not None


def test_media_resume_is_rejected() -> None:
    fixture = _load_fixture("media-resume.json")

    with pytest.raises(ValidationError):
        HANDSHAKE_REQUEST_ADAPTER.validate_python(fixture)
