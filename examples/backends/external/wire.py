import json
from dataclasses import dataclass
from typing import Any, cast
from uuid import uuid4

type JsonObject = dict[str, Any]


class BackendProtocolError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class AcceptedEnvelope:
    envelope: JsonObject
    payload: JsonObject
    acknowledgement: JsonObject


class BackendWireState:
    def __init__(self, subscriptions: tuple[str, ...] = ()) -> None:
        self._subscriptions = subscriptions
        self.session_id: str | None = None
        self.resume_token: str | None = None
        self.next_backend_sequence = 1
        self.last_gateway_sequence = 0

    def handshake_request(self) -> JsonObject:
        if self.session_id is None:
            return {
                "protocol_version": 1,
                "type": "backend.connect",
                "capabilities": {
                    "required": {"output.content.plain_text": True},
                    "preferred": {},
                },
                "subscriptions": list(self._subscriptions),
            }
        if self.resume_token is None:
            raise BackendProtocolError("assigned session has no resume token")
        return {
            "protocol_version": 1,
            "type": "backend.resume",
            "session_id": self.session_id,
            "resume_token": self.resume_token,
            "last_gateway_sequence": self.last_gateway_sequence,
        }

    def accept_handshake(self, message: JsonObject) -> None:
        message_type = message.get("type")
        if message_type == "backend.waiting":
            return
        if message_type == "connection.rejected":
            error = message.get("error")
            detail = error.get("message") if isinstance(error, dict) else None
            raise BackendProtocolError(str(detail or "backend connection rejected"))
        if message_type == "session.assigned":
            context = object_value(message.get("context"), "assigned session context")
            self.session_id = string_value(context.get("session_id"), "session ID")
            self.resume_token = string_value(message.get("resume_token"), "resume token")
            self.next_backend_sequence = positive_int(
                message.get("next_backend_sequence"),
                "next backend sequence",
            )
            next_gateway_sequence = positive_int(
                message.get("next_gateway_sequence"),
                "next gateway sequence",
            )
            self.last_gateway_sequence = next_gateway_sequence - 1
            return
        if message_type == "session.resumed":
            resumed_session_id = string_value(message.get("session_id"), "session ID")
            if resumed_session_id != self.session_id:
                raise BackendProtocolError("resumed session ID does not match")
            self.resume_token = string_value(message.get("resume_token"), "resume token")
            self.next_backend_sequence = positive_int(
                message.get("next_backend_sequence"),
                "next backend sequence",
            )
            return
        raise BackendProtocolError(f"unsupported handshake response: {message_type!r}")

    def accept_envelope(self, envelope: JsonObject) -> AcceptedEnvelope:
        if envelope.get("envelope_version") != 1:
            raise BackendProtocolError("unsupported envelope version")
        session_id = string_value(envelope.get("session_id"), "envelope session ID")
        if session_id != self.session_id:
            raise BackendProtocolError("gateway envelope belongs to another session")
        sequence = positive_int(envelope.get("sequence"), "gateway sequence")
        if sequence != self.last_gateway_sequence + 1:
            raise BackendProtocolError("gateway sequence is not contiguous")
        self.last_gateway_sequence = sequence
        payload = object_value(envelope.get("payload"), "gateway payload")
        acknowledgement = self._envelope(
            kind="control",
            message_id=str(uuid4()),
            causation_id=None,
            traceparent=envelope.get("traceparent"),
            tracestate=envelope.get("tracestate"),
            payload={
                "schema_version": 1,
                "type": "gateway.ack",
                "acknowledged_sequence": sequence,
            },
        )
        return AcceptedEnvelope(
            envelope=envelope,
            payload=payload,
            acknowledgement=acknowledgement,
        )

    def command(self, payload: JsonObject, cause: JsonObject) -> JsonObject:
        if self.session_id is None:
            raise BackendProtocolError("cannot send a command before assignment")
        message_id = str(uuid4())
        command_payload = dict(payload)
        command_payload["message_id"] = message_id
        command_payload["session_id"] = self.session_id
        return self._envelope(
            kind="command",
            message_id=message_id,
            causation_id=string_value(cause.get("id"), "causation ID"),
            traceparent=cause.get("traceparent"),
            tracestate=cause.get("tracestate"),
            payload=command_payload,
        )

    def _envelope(
        self,
        *,
        kind: str,
        message_id: str,
        causation_id: str | None,
        traceparent: object,
        tracestate: object,
        payload: JsonObject,
    ) -> JsonObject:
        if self.session_id is None:
            raise BackendProtocolError("cannot send an envelope before assignment")
        envelope = {
            "envelope_version": 1,
            "kind": kind,
            "id": message_id,
            "session_id": self.session_id,
            "sequence": self.next_backend_sequence,
            "causation_id": causation_id,
            "traceparent": traceparent,
            "tracestate": tracestate,
            "payload": payload,
        }
        self.next_backend_sequence += 1
        return envelope


def decode_message(raw_message: str | bytes) -> JsonObject:
    if not isinstance(raw_message, str):
        raise BackendProtocolError("backend protocol messages must be text")
    decoded: object = json.loads(raw_message)
    return object_value(decoded, "backend protocol message")


def object_value(value: object, name: str) -> JsonObject:
    if not isinstance(value, dict):
        raise BackendProtocolError(f"{name} must be an object")
    return cast(JsonObject, value)


def string_value(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise BackendProtocolError(f"{name} must be a non-empty string")
    return value


def positive_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise BackendProtocolError(f"{name} must be a positive integer")
    return value


__all__ = (
    "AcceptedEnvelope",
    "BackendProtocolError",
    "BackendWireState",
    "JsonObject",
    "decode_message",
    "object_value",
    "positive_int",
    "string_value",
)
