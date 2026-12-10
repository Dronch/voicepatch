import json
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import TypeAdapter, ValidationError

from voicepatch.contracts import (
    BackendClientEnvelope,
    BackendHandshakeRequest,
    BackendHandshakeResponse,
    BackendServerCommandResultEnvelope,
    BackendServerEnvelope,
    BackendServerEventEnvelope,
    MediaHandshakeRequest,
    MediaHandshakeResponse,
    UserSpeechStartedEvent,
)

FIXTURES = Path(__file__).parent / "fixtures" / "protocol_v1"


def _load_fixture(name: str) -> dict[str, Any]:
    value = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def test_fixture_manifest_covers_every_protocol_example() -> None:
    manifest = _load_fixture("manifest.json")
    managed_names = {entry["file"] for entry in manifest["fixtures"]}
    fixture_names = {path.name for path in FIXTURES.glob("*.json")} - {"manifest.json"}

    assert managed_names == fixture_names


BACKEND_HANDSHAKE_REQUEST_ADAPTER = TypeAdapter[BackendHandshakeRequest](
    cast(Any, BackendHandshakeRequest)
)
BACKEND_HANDSHAKE_RESPONSE_ADAPTER = TypeAdapter[BackendHandshakeResponse](
    cast(Any, BackendHandshakeResponse)
)
MEDIA_HANDSHAKE_REQUEST_ADAPTER = TypeAdapter[MediaHandshakeRequest](
    cast(Any, MediaHandshakeRequest)
)
MEDIA_HANDSHAKE_RESPONSE_ADAPTER = TypeAdapter[MediaHandshakeResponse](
    cast(Any, MediaHandshakeResponse)
)
BACKEND_CLIENT_ENVELOPE_ADAPTER = TypeAdapter[BackendClientEnvelope](
    cast(Any, BackendClientEnvelope)
)
BACKEND_SERVER_ENVELOPE_ADAPTER = TypeAdapter[BackendServerEnvelope](
    cast(Any, BackendServerEnvelope)
)


@pytest.mark.parametrize(
    ("name", "adapter"),
    [
        ("backend-connect.json", BACKEND_HANDSHAKE_REQUEST_ADAPTER),
        ("backend-resume.json", BACKEND_HANDSHAKE_REQUEST_ADAPTER),
        ("media-connect.json", MEDIA_HANDSHAKE_REQUEST_ADAPTER),
        ("backend-waiting.json", BACKEND_HANDSHAKE_RESPONSE_ADAPTER),
        ("connection-rejected.json", BACKEND_HANDSHAKE_RESPONSE_ADAPTER),
        ("media-accepted.json", MEDIA_HANDSHAKE_RESPONSE_ADAPTER),
        ("session-assigned.json", BACKEND_HANDSHAKE_RESPONSE_ADAPTER),
        ("session-resumed.json", BACKEND_HANDSHAKE_RESPONSE_ADAPTER),
        ("gateway-ack-envelope.json", BACKEND_CLIENT_ENVELOPE_ADAPTER),
        ("generation-start-command-envelope.json", BACKEND_CLIENT_ENVELOPE_ADAPTER),
        ("command-result-envelope.json", BACKEND_SERVER_ENVELOPE_ADAPTER),
        ("session-started-envelope.json", BACKEND_SERVER_ENVELOPE_ADAPTER),
    ],
)
def test_protocol_fixture_matches_directional_contract(
    name: str,
    adapter: TypeAdapter[Any],
) -> None:
    fixture = _load_fixture(name)

    parsed = adapter.validate_python(fixture)

    assert parsed is not None


def test_gateway_event_decoder_ignores_additive_fields() -> None:
    fixture = _load_fixture("additive-event-envelope.json")

    parsed = BACKEND_SERVER_ENVELOPE_ADAPTER.validate_python(fixture)

    assert isinstance(parsed, BackendServerEventEnvelope)
    assert isinstance(parsed.payload, UserSpeechStartedEvent)
    assert str(parsed.payload.utterance_id) == fixture["payload"]["utterance_id"]


def test_gateway_result_decoder_ignores_additive_payload_fields() -> None:
    fixture = _load_fixture("command-result-envelope.json")
    fixture["payload"]["future_result_hint"] = True

    parsed = BACKEND_SERVER_ENVELOPE_ADAPTER.validate_python(fixture)

    assert isinstance(parsed, BackendServerCommandResultEnvelope)
    assert parsed.payload.status == "accepted"


def test_handshake_response_decoder_ignores_additive_nested_fields() -> None:
    fixture = _load_fixture("session-assigned.json")
    fixture["context"]["future_routing_hint"] = "ignored"

    parsed = BACKEND_HANDSHAKE_RESPONSE_ADAPTER.validate_python(fixture)

    assert parsed.type == "session.assigned"


@pytest.mark.parametrize(
    ("name", "adapter"),
    [
        ("media-resume.json", MEDIA_HANDSHAKE_REQUEST_ADAPTER),
        ("unknown-command-envelope.json", BACKEND_CLIENT_ENVELOPE_ADAPTER),
    ],
)
def test_unsupported_client_message_is_rejected(
    name: str,
    adapter: TypeAdapter[Any],
) -> None:
    fixture = _load_fixture(name)

    with pytest.raises(ValidationError):
        adapter.validate_python(fixture)


def test_strict_client_request_rejects_unknown_field() -> None:
    fixture = _load_fixture("backend-connect.json")
    fixture["unexpected"] = True

    with pytest.raises(ValidationError):
        BACKEND_HANDSHAKE_REQUEST_ADAPTER.validate_python(fixture)


def test_conflicting_sequence_fixture_contains_two_valid_messages() -> None:
    fixture = _load_fixture("sequence-conflict.json")
    frames = fixture["frames"]

    parsed = [BACKEND_CLIENT_ENVELOPE_ADAPTER.validate_python(frame) for frame in frames]

    assert parsed[0].sequence == parsed[1].sequence
    assert parsed[0].id != parsed[1].id
