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
    UserSpeechStartedEvent,
)

FIXTURES = Path(__file__).parent / "fixtures" / "protocol_v1" / "backend"


def _load_fixture(name: str) -> dict[str, Any]:
    value = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


HANDSHAKE_REQUEST_ADAPTER = TypeAdapter[BackendHandshakeRequest](cast(Any, BackendHandshakeRequest))
HANDSHAKE_RESPONSE_ADAPTER = TypeAdapter[BackendHandshakeResponse](
    cast(Any, BackendHandshakeResponse)
)
CLIENT_ENVELOPE_ADAPTER = TypeAdapter[BackendClientEnvelope](cast(Any, BackendClientEnvelope))
SERVER_ENVELOPE_ADAPTER = TypeAdapter[BackendServerEnvelope](cast(Any, BackendServerEnvelope))


@pytest.mark.parametrize(
    ("name", "adapter"),
    [
        ("backend-connect.json", HANDSHAKE_REQUEST_ADAPTER),
        ("backend-resume.json", HANDSHAKE_REQUEST_ADAPTER),
        ("backend-waiting.json", HANDSHAKE_RESPONSE_ADAPTER),
        ("connection-rejected.json", HANDSHAKE_RESPONSE_ADAPTER),
        ("session-assigned.json", HANDSHAKE_RESPONSE_ADAPTER),
        ("session-resumed.json", HANDSHAKE_RESPONSE_ADAPTER),
        ("gateway-ack-envelope.json", CLIENT_ENVELOPE_ADAPTER),
        ("generation-start-command-envelope.json", CLIENT_ENVELOPE_ADAPTER),
        ("command-result-envelope.json", SERVER_ENVELOPE_ADAPTER),
        ("session-started-envelope.json", SERVER_ENVELOPE_ADAPTER),
    ],
)
def test_backend_fixture_matches_directional_contract(
    name: str,
    adapter: TypeAdapter[Any],
) -> None:
    fixture = _load_fixture(name)

    parsed = adapter.validate_python(fixture)

    assert parsed is not None


def test_server_event_decoder_ignores_additive_fields() -> None:
    fixture = _load_fixture("additive-event-envelope.json")

    parsed = SERVER_ENVELOPE_ADAPTER.validate_python(fixture)

    assert isinstance(parsed, BackendServerEventEnvelope)
    assert isinstance(parsed.payload, UserSpeechStartedEvent)
    assert str(parsed.payload.utterance_id) == fixture["payload"]["utterance_id"]


def test_server_result_decoder_ignores_additive_payload_fields() -> None:
    fixture = _load_fixture("command-result-envelope.json")
    fixture["payload"]["future_result_hint"] = True

    parsed = SERVER_ENVELOPE_ADAPTER.validate_python(fixture)

    assert isinstance(parsed, BackendServerCommandResultEnvelope)
    assert parsed.payload.status == "accepted"


def test_handshake_response_decoder_ignores_additive_nested_fields() -> None:
    fixture = _load_fixture("session-assigned.json")
    fixture["context"]["future_routing_hint"] = "ignored"

    parsed = HANDSHAKE_RESPONSE_ADAPTER.validate_python(fixture)

    assert parsed.type == "session.assigned"


def test_unknown_backend_command_is_rejected() -> None:
    fixture = _load_fixture("unknown-command-envelope.json")

    with pytest.raises(ValidationError):
        CLIENT_ENVELOPE_ADAPTER.validate_python(fixture)


def test_strict_backend_request_rejects_unknown_field() -> None:
    fixture = _load_fixture("backend-connect.json")
    fixture["unexpected"] = True

    with pytest.raises(ValidationError):
        HANDSHAKE_REQUEST_ADAPTER.validate_python(fixture)


def test_tracestate_without_traceparent_is_rejected() -> None:
    fixture = _load_fixture("generation-start-command-envelope.json")
    fixture["traceparent"] = None
    fixture["tracestate"] = "vendor=value"

    with pytest.raises(ValidationError):
        CLIENT_ENVELOPE_ADAPTER.validate_python(fixture)


def test_backend_request_rejects_mandatory_event_subscription() -> None:
    fixture = _load_fixture("backend-connect.json")
    fixture["subscriptions"].append("session.started")

    with pytest.raises(ValidationError):
        HANDSHAKE_REQUEST_ADAPTER.validate_python(fixture)


def test_conflicting_sequence_fixture_contains_two_valid_messages() -> None:
    fixture = _load_fixture("sequence-conflict.json")
    frames = fixture["frames"]

    parsed = [CLIENT_ENVELOPE_ADAPTER.validate_python(frame) for frame in frames]

    assert parsed[0].sequence == parsed[1].sequence
    assert parsed[0].id != parsed[1].id
