import argparse
import asyncio
import json
import os
from collections.abc import Mapping, Sequence
from typing import Any, cast
from uuid import uuid4

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

type JsonObject = dict[str, Any]


class BackendProtocolError(RuntimeError):
    pass


class EchoBackendClient:
    def __init__(
        self,
        endpoint: str,
        response_text: str | None = None,
        *,
        headers: Mapping[str, str] | None = None,
        reconnect_attempts: int = 3,
        reconnect_delay_seconds: float = 0.1,
        resume_smoke: bool = False,
    ) -> None:
        if not endpoint.strip():
            raise ValueError("endpoint cannot be blank")
        if response_text is not None and not response_text.strip():
            raise ValueError("response_text cannot be blank")
        if reconnect_attempts < 0:
            raise ValueError("reconnect_attempts cannot be negative")
        if reconnect_delay_seconds < 0:
            raise ValueError("reconnect_delay_seconds cannot be negative")
        self._endpoint = endpoint
        self._response_text = response_text
        self._headers = dict(headers or {})
        self._reconnect_attempts = reconnect_attempts
        self._reconnect_delay_seconds = reconnect_delay_seconds
        self._resume_smoke = resume_smoke
        self._resume_smoke_exercised = False
        self.session_id: str | None = None
        self.resume_token: str | None = None
        self.next_backend_sequence = 1
        self.last_gateway_sequence = 0
        self.finished = False
        self.received_event_types: list[str] = []
        self.rejected_command_count = 0

    async def run(self) -> None:
        reconnects = 0
        while True:
            if self.finished:
                return
            try:
                async with connect(
                    self._endpoint,
                    additional_headers=self._headers or None,
                ) as websocket:
                    completed = await self._run_connection(websocket)
            except (ConnectionClosed, OSError):
                if self.session_id is None or reconnects >= self._reconnect_attempts:
                    raise
                completed = False
            if completed:
                return
            if self.session_id is None or reconnects >= self._reconnect_attempts:
                raise BackendProtocolError("backend connection ended before session completion")
            reconnects += 1
            await asyncio.sleep(self._reconnect_delay_seconds)

    def handshake_request(self) -> JsonObject:
        if self.session_id is None:
            return {
                "protocol_version": 1,
                "type": "backend.connect",
                "capabilities": {
                    "required": {"output.content.plain_text": True},
                    "preferred": {},
                },
                "subscriptions": [],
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
            context = _object(message.get("context"), "assigned session context")
            self.session_id = _string(context.get("session_id"), "session ID")
            self.resume_token = _string(message.get("resume_token"), "resume token")
            self.next_backend_sequence = _positive_int(
                message.get("next_backend_sequence"),
                "next backend sequence",
            )
            next_gateway_sequence = _positive_int(
                message.get("next_gateway_sequence"),
                "next gateway sequence",
            )
            self.last_gateway_sequence = next_gateway_sequence - 1
            return
        if message_type == "session.resumed":
            resumed_session_id = _string(message.get("session_id"), "session ID")
            if resumed_session_id != self.session_id:
                raise BackendProtocolError("resumed session ID does not match")
            self.resume_token = _string(message.get("resume_token"), "resume token")
            self.next_backend_sequence = _positive_int(
                message.get("next_backend_sequence"),
                "next backend sequence",
            )
            return
        raise BackendProtocolError(f"unsupported handshake response: {message_type!r}")

    def handle_envelope(self, envelope: JsonObject) -> tuple[JsonObject, ...]:
        if envelope.get("envelope_version") != 1:
            raise BackendProtocolError("unsupported envelope version")
        session_id = _string(envelope.get("session_id"), "envelope session ID")
        if session_id != self.session_id:
            raise BackendProtocolError("gateway envelope belongs to another session")
        sequence = _positive_int(envelope.get("sequence"), "gateway sequence")
        if sequence != self.last_gateway_sequence + 1:
            raise BackendProtocolError("gateway sequence is not contiguous")
        self.last_gateway_sequence = sequence
        outgoing = [self._acknowledge(sequence, envelope)]
        payload = _object(envelope.get("payload"), "gateway payload")
        payload_type = _string(payload.get("type"), "gateway payload type")
        kind = envelope.get("kind")
        if kind == "command_result":
            if payload_type != "command.result":
                raise BackendProtocolError("unexpected command result payload")
            if payload.get("status") == "rejected":
                self.rejected_command_count += 1
            return tuple(outgoing)
        if kind != "event":
            raise BackendProtocolError(f"unsupported gateway envelope kind: {kind!r}")
        self.received_event_types.append(payload_type)
        if payload_type == "session.closed":
            self.finished = True
        elif payload_type == "user.utterance.committed":
            outgoing.extend(self._generation_commands(envelope))
        return tuple(outgoing)

    async def _run_connection(self, websocket: ClientConnection) -> bool:
        await websocket.send(json.dumps(self.handshake_request()))
        async for raw_message in websocket:
            message = _decode_message(raw_message)
            if "protocol_version" in message:
                self.accept_handshake(message)
                continue
            for outgoing in self.handle_envelope(message):
                await websocket.send(json.dumps(outgoing))
            if (
                self._resume_smoke
                and not self._resume_smoke_exercised
                and message.get("payload", {}).get("type") == "session.started"
            ):
                self._resume_smoke_exercised = True
                await websocket.close(1012, "resume smoke")
                return False
            if self.finished:
                return True
        return False

    def _acknowledge(self, sequence: int, envelope: JsonObject) -> JsonObject:
        return self._envelope(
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

    def _generation_commands(self, cause: JsonObject) -> tuple[JsonObject, ...]:
        if self.session_id is None:
            raise BackendProtocolError("cannot generate before assignment")
        cause_payload = _object(cause.get("payload"), "committed utterance payload")
        response_text = self._response_text or _string(
            cause_payload.get("text"),
            "committed utterance text",
        )
        turn_id = str(uuid4())
        generation_id = str(uuid4())
        command_payloads: tuple[JsonObject, ...] = (
            {
                "schema_version": 1,
                "type": "generation.start",
                "turn_id": turn_id,
                "generation_id": generation_id,
                "replaces_generation_id": None,
            },
            {
                "schema_version": 1,
                "type": "generation.segment",
                "turn_id": turn_id,
                "generation_id": generation_id,
                "segment": {
                    "segment_id": str(uuid4()),
                    "index": 0,
                    "content": response_text,
                    "format": "plain_text",
                    "purpose": "response",
                    "language": None,
                    "voice_id": None,
                    "interruptible": True,
                },
            },
            {
                "schema_version": 1,
                "type": "generation.finish",
                "turn_id": turn_id,
                "generation_id": generation_id,
            },
        )
        commands: list[JsonObject] = []
        for payload in command_payloads:
            message_id = str(uuid4())
            payload["message_id"] = message_id
            payload["session_id"] = self.session_id
            commands.append(
                self._envelope(
                    kind="command",
                    message_id=message_id,
                    causation_id=_string(cause.get("id"), "causation ID"),
                    traceparent=cause.get("traceparent"),
                    tracestate=cause.get("tracestate"),
                    payload=payload,
                )
            )
        return tuple(commands)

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


def _decode_message(raw_message: str | bytes) -> JsonObject:
    if not isinstance(raw_message, str):
        raise BackendProtocolError("backend protocol messages must be text")
    decoded: object = json.loads(raw_message)
    return _object(decoded, "backend protocol message")


def _object(value: object, name: str) -> JsonObject:
    if not isinstance(value, dict):
        raise BackendProtocolError(f"{name} must be an object")
    return cast(JsonObject, value)


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise BackendProtocolError(f"{name} must be a non-empty string")
    return value


def _positive_int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise BackendProtocolError(f"{name} must be a positive integer")
    return value


def _arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the VoicePatch external echo backend")
    parser.add_argument("endpoint", help="Backend WebSocket endpoint")
    parser.add_argument(
        "--response",
        help="Override the default echo of each committed utterance",
    )
    parser.add_argument(
        "--forever",
        action="store_true",
        help="Wait for another session after the current session closes",
    )
    parser.add_argument(
        "--resume-smoke",
        action="store_true",
        help="Reconnect once after assignment to exercise backend resume",
    )
    return parser.parse_args(argv)


async def _run_clients(
    endpoint: str,
    response: str | None,
    headers: Mapping[str, str] | None,
    *,
    forever: bool,
    resume_smoke: bool,
) -> None:
    while True:
        try:
            await EchoBackendClient(
                endpoint,
                response,
                headers=headers,
                resume_smoke=resume_smoke,
            ).run()
        except (ConnectionClosed, OSError):
            if not forever:
                raise
            await asyncio.sleep(0.5)
        if not forever:
            return


def main(argv: Sequence[str] | None = None) -> None:
    arguments = _arguments(argv)
    authorization = os.environ.get("VOICEPATCH_BACKEND_AUTHORIZATION")
    headers = {"authorization": authorization} if authorization else None
    asyncio.run(
        _run_clients(
            arguments.endpoint,
            arguments.response,
            headers,
            forever=arguments.forever,
            resume_smoke=arguments.resume_smoke,
        )
    )


if __name__ == "__main__":
    main()
