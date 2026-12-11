import json
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import TypeAdapter, ValidationError

from voicepatch.contracts import (
    MediaClientControl,
    MediaHandshakeRequest,
    MediaHandshakeResponse,
    MediaServerControl,
    PlaybackBreakControl,
    PlaybackProgressControl,
)

FIXTURES = Path(__file__).parent / "fixtures" / "protocol_v1" / "media"


def _load_fixture(name: str) -> dict[str, Any]:
    value = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


HANDSHAKE_REQUEST_ADAPTER = TypeAdapter[MediaHandshakeRequest](cast(Any, MediaHandshakeRequest))
HANDSHAKE_RESPONSE_ADAPTER = TypeAdapter[MediaHandshakeResponse](cast(Any, MediaHandshakeResponse))
CLIENT_CONTROL_ADAPTER = TypeAdapter[MediaClientControl](cast(Any, MediaClientControl))
SERVER_CONTROL_ADAPTER = TypeAdapter[MediaServerControl](cast(Any, MediaServerControl))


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


def test_media_control_contracts_are_directional() -> None:
    progress = {
        "protocol_version": 1,
        "type": "playback.progress",
        "played_sample_count": 480,
        "buffered_sample_count": 240,
        "underrun_count": 1,
    }
    playback_break = {
        "protocol_version": 1,
        "type": "playback.break",
        "sequence": 1,
        "future_hint": True,
    }

    parsed_progress = CLIENT_CONTROL_ADAPTER.validate_python(progress)
    parsed_break = SERVER_CONTROL_ADAPTER.validate_python(playback_break)

    assert isinstance(parsed_progress, PlaybackProgressControl)
    assert isinstance(parsed_break, PlaybackBreakControl)


def test_client_media_control_rejects_unknown_fields() -> None:
    control = {
        "protocol_version": 1,
        "type": "media.start",
        "unexpected": True,
    }

    with pytest.raises(ValidationError):
        CLIENT_CONTROL_ADAPTER.validate_python(control)
