import asyncio
import contextlib
import secrets
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, Protocol, cast

from pydantic import BaseModel, TypeAdapter, ValidationError
from starlette import status
from starlette.applications import Starlette
from starlette.responses import Response
from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

from voicepatch import AdmissionRejected, BackendAdmission, SessionAssignment
from voicepatch.contracts import (
    BackendAuthentication,
    BackendClientCommandEnvelope,
    BackendClientControlEnvelope,
    BackendClientEnvelope,
    BackendCommand,
    BackendConnectRequest,
    BackendEvent,
    BackendHandshakeRequest,
    BackendResumeRequest,
    BackendServerCommandResultEnvelope,
    BackendServerEventEnvelope,
    BackendWaitingResponse,
    CapabilityMap,
    CommandResult,
    CommandStatus,
    ConnectionRejectedResponse,
    ErrorCode,
    ErrorId,
    ErrorInfo,
    ErrorScope,
    GenerationCancelCommand,
    GenerationFinishCommand,
    GenerationId,
    GenerationOutcome,
    GenerationOutcomeEvent,
    GenerationStartCommand,
    NegotiatedCapabilities,
    PlaybackOutcomeEvent,
    RoutingScopeId,
    SessionAssignedResponse,
    SessionContext,
    WireMessageId,
)
from voicepatch.observability import NO_OP_TELEMETRY, SafeTelemetry
from voicepatch.ports import (
    AuthenticationRejected,
    BackendAuthenticator,
    BackendSession,
    IdentifierSource,
    MetricKind,
    MetricRecord,
    Telemetry,
    TraceRecord,
)

HANDSHAKE_ADAPTER = TypeAdapter[BackendHandshakeRequest](cast(Any, BackendHandshakeRequest))
CLIENT_ENVELOPE_ADAPTER = TypeAdapter[BackendClientEnvelope](cast(Any, BackendClientEnvelope))


class BackendAdmissionService(Protocol):
    async def admit_backend(self, admission: BackendAdmission) -> SessionAssignment: ...


@dataclass(frozen=True, slots=True)
class WebSocketCredentials:
    peer_host: str
    headers: tuple[tuple[str, str], ...]


type RoutingScopeSelector = Callable[[BackendAuthentication, WebSocketCredentials], RoutingScopeId]


@dataclass(frozen=True, slots=True)
class BackendWebSocketConfig:
    max_text_message_bytes: int = 64 * 1024
    inbound_message_capacity: int = 64
    authentication_timeout_ms: int = 5_000
    handshake_timeout_ms: int = 5_000
    inbound_sequence_capacity: int = 128

    def __post_init__(self) -> None:
        if self.max_text_message_bytes <= 0:
            raise ValueError("max_text_message_bytes must be positive")
        if self.inbound_message_capacity <= 0:
            raise ValueError("inbound_message_capacity must be positive")
        if self.authentication_timeout_ms <= 0:
            raise ValueError("authentication_timeout_ms must be positive")
        if self.handshake_timeout_ms <= 0:
            raise ValueError("handshake_timeout_ms must be positive")
        if self.inbound_sequence_capacity <= 0:
            raise ValueError("inbound_sequence_capacity must be positive")


class BackendWebSocketError(RuntimeError):
    pass


class BackendWebSocketDisconnected(BackendWebSocketError):
    pass


class BackendWebSocketProtocolError(BackendWebSocketError):
    def __init__(
        self,
        message: str,
        *,
        code: ErrorCode = ErrorCode.PROTOCOL_ERROR,
        close_code: int = status.WS_1002_PROTOCOL_ERROR,
    ) -> None:
        self.code = code
        self.close_code = close_code
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class _ReaderFinished:
    error: BackendWebSocketError | None


@dataclass(eq=False, slots=True)
class _InboundRecord:
    envelope: BackendClientCommandEnvelope | BackendClientControlEnvelope
    result: asyncio.Future[CommandResult] | None


@dataclass(frozen=True, slots=True)
class _InboundDelivery:
    record: _InboundRecord
    duplicate: bool


@dataclass(frozen=True, slots=True)
class _OutcomeCause:
    message_id: WireMessageId
    outcome: GenerationOutcome
    traceparent: str | None
    tracestate: str | None


class _InboundSequenceViolation(BackendWebSocketProtocolError):
    def __init__(
        self,
        message: str,
        reason: str,
        *,
        code: ErrorCode = ErrorCode.PROTOCOL_ERROR,
        close_code: int = status.WS_1002_PROTOCOL_ERROR,
    ) -> None:
        self.reason = reason
        super().__init__(message, code=code, close_code=close_code)


class _InboundSequencer:
    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._next_sequence = 1
        self._by_sequence: OrderedDict[int, _InboundRecord] = OrderedDict()
        self._by_id: dict[WireMessageId, _InboundRecord] = {}

    @property
    def next_sequence(self) -> int:
        return self._next_sequence

    def accept(
        self,
        envelope: BackendClientCommandEnvelope | BackendClientControlEnvelope,
    ) -> _InboundDelivery:
        if envelope.sequence > self._next_sequence:
            raise _InboundSequenceViolation("backend sequence gap", "gap")
        if envelope.sequence < self._next_sequence:
            return self._accept_duplicate(envelope)
        if envelope.id in self._by_id:
            raise _InboundSequenceViolation("backend message ID conflict", "id_conflict")

        self._make_room()
        result = (
            asyncio.get_running_loop().create_future()
            if isinstance(envelope, BackendClientCommandEnvelope)
            else None
        )
        record = _InboundRecord(envelope, result)
        self._by_sequence[envelope.sequence] = record
        self._by_id[envelope.id] = record
        self._next_sequence += 1
        return _InboundDelivery(record, duplicate=False)

    def command_record(self, message_id: WireMessageId) -> _InboundRecord | None:
        record = self._by_id.get(message_id)
        if record is None or not isinstance(record.envelope, BackendClientCommandEnvelope):
            return None
        return record

    def _accept_duplicate(
        self,
        envelope: BackendClientCommandEnvelope | BackendClientControlEnvelope,
    ) -> _InboundDelivery:
        record = self._by_sequence.get(envelope.sequence)
        if record is None:
            raise _InboundSequenceViolation(
                "backend duplicate is outside the retained window",
                "expired_duplicate",
                code=ErrorCode.FAILED_PRECONDITION,
                close_code=status.WS_1008_POLICY_VIOLATION,
            )
        if record.envelope != envelope:
            raise _InboundSequenceViolation(
                "backend sequence conflicts with an accepted message",
                "sequence_conflict",
                code=ErrorCode.CONFLICT,
            )
        return _InboundDelivery(record, duplicate=True)

    def _make_room(self) -> None:
        if len(self._by_sequence) < self._capacity:
            return
        sequence, record = next(iter(self._by_sequence.items()))
        if record.result is not None and not record.result.done():
            raise _InboundSequenceViolation(
                "backend idempotency window is full",
                "window_full",
                code=ErrorCode.RESOURCE_EXHAUSTED,
                close_code=status.WS_1009_MESSAGE_TOO_BIG,
            )
        del self._by_sequence[sequence]
        del self._by_id[record.envelope.id]


type _InboundMessage = _InboundDelivery | _ReaderFinished


class WebSocketBackendSession:
    def __init__(
        self,
        connection: "WebSocketBackendConnection",
        context: SessionContext,
    ) -> None:
        self._connection = connection
        self._context = context
        self._closed = False

    async def send_event(self, event: BackendEvent) -> None:
        if event.session_id != self._context.session_id:
            raise BackendWebSocketProtocolError("event belongs to another session")
        await self._connection.send_event(event)

    async def send_result(self, result: CommandResult) -> None:
        if result.session_id != self._context.session_id:
            raise BackendWebSocketProtocolError("result belongs to another session")
        await self._connection.send_result(result)

    def commands(self) -> AsyncIterator[BackendCommand]:
        return self._commands()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._connection.aclose()

    async def _commands(self) -> AsyncIterator[BackendCommand]:
        while True:
            message = await self._connection.next_message()
            if isinstance(message, _ReaderFinished):
                if message.error is not None:
                    raise message.error
                return
            envelope = message.record.envelope
            if envelope.session_id != self._context.session_id:
                await self._connection.close(
                    status.WS_1002_PROTOCOL_ERROR,
                    "session mismatch",
                )
                raise BackendWebSocketProtocolError("message belongs to another session")
            if isinstance(envelope, BackendClientControlEnvelope):
                if not message.duplicate:
                    await self._connection.accept_ack(envelope)
                continue
            if message.duplicate:
                await self._connection.resend_result(message.record)
                continue
            yield envelope.payload


class WebSocketBackendConnection:
    def __init__(
        self,
        websocket: WebSocket,
        capabilities: CapabilityMap,
        identifiers: IdentifierSource,
        config: BackendWebSocketConfig,
        telemetry: Telemetry = NO_OP_TELEMETRY,
    ) -> None:
        self._websocket = websocket
        self._capabilities: CapabilityMap = dict(capabilities)
        self._identifiers = identifiers
        self._config = config
        self._telemetry = SafeTelemetry(telemetry)
        self._sequencer = _InboundSequencer(config.inbound_sequence_capacity)
        self._incoming: asyncio.Queue[_InboundMessage] = asyncio.Queue(
            config.inbound_message_capacity
        )
        self._send_lock = asyncio.Lock()
        self._closed = asyncio.Event()
        self._assignment_ready = asyncio.Event()
        self._reader_task: asyncio.Task[None] | None = None
        self._session: WebSocketBackendSession | None = None
        self._assigned_context: SessionContext | None = None
        self._gateway_sequence = 1
        self._acknowledged_gateway_sequence = 0
        self._outcome_causes: dict[GenerationId, _OutcomeCause] = {}
        self._close_code = status.WS_1013_TRY_AGAIN_LATER

    @property
    def capabilities(self) -> CapabilityMap:
        return self._capabilities

    def start(self) -> None:
        if self._reader_task is not None:
            raise RuntimeError("backend WebSocket reader is already started")
        self._reader_task = asyncio.create_task(
            self._read_messages(),
            name="voicepatch:websocket-backend-reader",
        )

    async def open_session(
        self,
        context: SessionContext,
        capabilities: NegotiatedCapabilities,
    ) -> BackendSession:
        if self._session is not None:
            raise RuntimeError("backend WebSocket supports one session")
        session = WebSocketBackendSession(self, context)
        self._session = session
        await self._assignment_ready.wait()
        if self._closed.is_set():
            raise BackendWebSocketDisconnected("backend WebSocket closed before assignment")
        if self._assigned_context != context:
            raise BackendWebSocketProtocolError("assigned context does not match runtime context")
        return session

    async def announce_assignment(self, assignment: SessionAssignment) -> None:
        self._assigned_context = assignment.context
        await self._send_model(
            SessionAssignedResponse(
                protocol_version=1,
                type="session.assigned",
                context=assignment.context,
                capabilities=assignment.backend_capabilities,
                subscriptions=tuple(sorted(assignment.subscriptions, key=str)),
                resume_token=secrets.token_urlsafe(32),
                next_backend_sequence=self._sequencer.next_sequence,
                next_gateway_sequence=self._gateway_sequence,
            )
        )
        self._close_code = status.WS_1000_NORMAL_CLOSURE
        self._assignment_ready.set()

    async def send_event(self, event: BackendEvent) -> None:
        cause = self._event_cause(event)
        envelope = BackendServerEventEnvelope(
            envelope_version=1,
            kind="event",
            id=WireMessageId(event.event_id),
            session_id=event.session_id,
            sequence=self._next_gateway_sequence(),
            causation_id=cause.message_id if cause is not None else None,
            traceparent=cause.traceparent if cause is not None else None,
            tracestate=cause.tracestate if cause is not None else None,
            payload=event,
        )
        await self._send_model(envelope)

    async def send_result(self, result: CommandResult) -> None:
        record = self._sequencer.command_record(WireMessageId(result.message_id))
        if record is None or record.result is None:
            raise BackendWebSocketProtocolError("command result has no accepted command")
        if record.result.done():
            if record.result.result() != result:
                raise BackendWebSocketProtocolError("command result conflicts with cached result")
        else:
            record.result.set_result(result)
        self._remember_outcome_cause(record, result)
        await self._send_result(result, record)

    async def resend_result(self, record: _InboundRecord) -> None:
        if record.result is None:
            raise BackendWebSocketProtocolError("duplicate command has no result tracker")
        result = await record.result
        await self._send_result(result, record)

    async def accept_ack(self, envelope: BackendClientControlEnvelope) -> None:
        acknowledged = envelope.payload.acknowledged_sequence
        if acknowledged < self._acknowledged_gateway_sequence:
            await self.close(status.WS_1002_PROTOCOL_ERROR, "acknowledgement moved backwards")
            raise BackendWebSocketProtocolError("gateway acknowledgement moved backwards")
        if acknowledged >= self._gateway_sequence:
            await self.close(status.WS_1002_PROTOCOL_ERROR, "acknowledgement exceeds sent sequence")
            raise BackendWebSocketProtocolError("gateway acknowledgement exceeds sent sequence")
        self._acknowledged_gateway_sequence = acknowledged

    async def _send_result(self, result: CommandResult, record: _InboundRecord) -> None:
        command = record.envelope
        if not isinstance(command, BackendClientCommandEnvelope):
            raise BackendWebSocketProtocolError("result tracker does not belong to a command")
        envelope = BackendServerCommandResultEnvelope(
            envelope_version=1,
            kind="command_result",
            id=WireMessageId(self._identifiers.next_uuid()),
            session_id=result.session_id,
            sequence=self._next_gateway_sequence(),
            causation_id=WireMessageId(result.message_id),
            traceparent=command.traceparent,
            tracestate=command.tracestate,
            payload=result,
        )
        await self._send_model(envelope)

    async def next_message(self) -> _InboundMessage:
        return await self._incoming.get()

    async def wait_closed(self) -> None:
        await self._closed.wait()

    async def close(self, code: int, reason: str) -> None:
        if self._closed.is_set():
            return
        if self._websocket.application_state is WebSocketState.CONNECTED:
            with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                await self._websocket.close(code, reason)
        self._closed.set()
        self._assignment_ready.set()

    async def aclose(self) -> None:
        await self.close(self._close_code, "connection closed")
        reader = self._reader_task
        if reader is not None and reader is not asyncio.current_task():
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)

    async def _read_messages(self) -> None:
        error: BackendWebSocketError | None = None
        try:
            while True:
                message = await self._websocket.receive()
                if message["type"] == "websocket.disconnect":
                    error = BackendWebSocketDisconnected("backend WebSocket disconnected")
                    return
                text = message.get("text")
                if text is None:
                    error = BackendWebSocketProtocolError("backend messages must be text")
                    await self.close(status.WS_1003_UNSUPPORTED_DATA, "text messages required")
                    return
                if len(text.encode("utf-8")) > self._config.max_text_message_bytes:
                    error = BackendWebSocketProtocolError(
                        "backend message exceeds configured limit"
                    )
                    await self.close(status.WS_1009_MESSAGE_TOO_BIG, "message too big")
                    return
                try:
                    envelope = CLIENT_ENVELOPE_ADAPTER.validate_json(text)
                except (ValidationError, ValueError):
                    error = BackendWebSocketProtocolError("malformed backend envelope")
                    await self.close(status.WS_1002_PROTOCOL_ERROR, "malformed envelope")
                    return
                try:
                    delivery = self._sequencer.accept(envelope)
                except _InboundSequenceViolation as violation:
                    error = violation
                    self._record_sequence_rejection(violation.reason)
                    await self.close(violation.close_code, str(violation))
                    return
                self._record_delivery(delivery)
                try:
                    self._incoming.put_nowait(delivery)
                except asyncio.QueueFull:
                    error = BackendWebSocketProtocolError("backend input queue is full")
                    await self.close(status.WS_1009_MESSAGE_TOO_BIG, "input queue full")
                    return
        except WebSocketDisconnect:
            error = BackendWebSocketDisconnected("backend WebSocket disconnected")
        except asyncio.CancelledError:
            raise
        except Exception:
            error = BackendWebSocketError("backend WebSocket reader failed")
            await self.close(status.WS_1011_INTERNAL_ERROR, "internal error")
        finally:
            self._closed.set()
            self._finish_reader(error)

    async def _send_model(self, model: BaseModel) -> None:
        if self._closed.is_set():
            raise BackendWebSocketDisconnected("backend WebSocket is closed")
        async with self._send_lock:
            try:
                await self._websocket.send_json(model.model_dump(mode="json"))
            except (WebSocketDisconnect, RuntimeError) as error:
                self._closed.set()
                raise BackendWebSocketDisconnected("backend WebSocket send failed") from error

    def _finish_reader(self, error: BackendWebSocketError | None) -> None:
        while self._incoming.full():
            self._incoming.get_nowait()
        self._incoming.put_nowait(_ReaderFinished(error))

    def _next_gateway_sequence(self) -> int:
        sequence = self._gateway_sequence
        self._gateway_sequence += 1
        return sequence

    def _remember_outcome_cause(
        self,
        record: _InboundRecord,
        result: CommandResult,
    ) -> None:
        if result.status is not CommandStatus.ACCEPTED:
            return
        envelope = record.envelope
        if not isinstance(envelope, BackendClientCommandEnvelope):
            return
        command = envelope.payload
        generation_id: GenerationId | None = None
        outcome: GenerationOutcome | None = None
        if isinstance(command, GenerationFinishCommand):
            generation_id = command.generation_id
            outcome = GenerationOutcome.COMPLETED
        elif isinstance(command, GenerationCancelCommand):
            generation_id = command.generation_id
            outcome = GenerationOutcome.CANCELLED
        elif (
            isinstance(command, GenerationStartCommand)
            and command.replaces_generation_id is not None
        ):
            generation_id = command.replaces_generation_id
            outcome = GenerationOutcome.REPLACED
        if generation_id is not None and outcome is not None:
            self._outcome_causes[generation_id] = _OutcomeCause(
                message_id=envelope.id,
                outcome=outcome,
                traceparent=envelope.traceparent,
                tracestate=envelope.tracestate,
            )

    def _event_cause(self, event: BackendEvent) -> _OutcomeCause | None:
        if isinstance(event, GenerationOutcomeEvent):
            cause = self._outcome_causes.pop(event.generation_id, None)
            if cause is not None and cause.outcome is event.outcome:
                return cause
            return None
        if isinstance(event, PlaybackOutcomeEvent):
            cause = self._outcome_causes.get(event.generation_id)
            if cause is not None and cause.outcome is GenerationOutcome.CANCELLED:
                return cause
        return None

    def _record_delivery(self, delivery: _InboundDelivery) -> None:
        envelope = delivery.record.envelope
        if delivery.duplicate:
            self._telemetry.record_metric(
                MetricRecord(
                    "voicepatch_backend_duplicates_total",
                    MetricKind.COUNTER,
                    1,
                    attributes=(("kind", envelope.kind),),
                )
            )
            return
        if isinstance(envelope, BackendClientCommandEnvelope):
            timestamp_ns = time.monotonic_ns()
            self._telemetry.record_trace(
                TraceRecord(
                    "voicepatch.backend.command",
                    timestamp_ns,
                    timestamp_ns,
                    attributes=(("command", envelope.payload.type),),
                    traceparent=envelope.traceparent,
                    tracestate=envelope.tracestate,
                )
            )

    def _record_sequence_rejection(self, reason: str) -> None:
        self._telemetry.record_metric(
            MetricRecord(
                "voicepatch_backend_sequence_rejections_total",
                MetricKind.COUNTER,
                1,
                attributes=(("reason", reason),),
            )
        )


class BackendWebSocketEndpoint:
    def __init__(
        self,
        admission: BackendAdmissionService,
        authenticator: BackendAuthenticator[WebSocketCredentials],
        capabilities: CapabilityMap,
        identifiers: IdentifierSource,
        *,
        config: BackendWebSocketConfig | None = None,
        routing_scope_selector: RoutingScopeSelector | None = None,
        telemetry: Telemetry = NO_OP_TELEMETRY,
    ) -> None:
        self._admission = admission
        self._authenticator = authenticator
        self._capabilities = dict(capabilities)
        self._identifiers = identifiers
        self._config = config or BackendWebSocketConfig()
        self._select_routing_scope = routing_scope_selector or _single_routing_scope
        self._telemetry = telemetry

    async def handle(self, websocket: WebSocket) -> None:
        credentials = _credentials(websocket)
        try:
            async with asyncio.timeout(self._config.authentication_timeout_ms / 1_000):
                authentication = await self._authenticator.authenticate_backend(credentials)
        except AuthenticationRejected as error:
            status_code = (
                status.HTTP_401_UNAUTHORIZED
                if error.code is ErrorCode.UNAUTHENTICATED
                else status.HTTP_403_FORBIDDEN
            )
            await websocket.send_denial_response(Response(status_code=status_code))
            return
        except TimeoutError:
            await websocket.send_denial_response(
                Response(status_code=status.HTTP_503_SERVICE_UNAVAILABLE)
            )
            return

        await websocket.accept()
        try:
            request = await self._receive_handshake(websocket)
            if isinstance(request, BackendResumeRequest):
                await self._reject(
                    websocket,
                    ErrorCode.FAILED_PRECONDITION,
                    "backend resume is not available",
                    status.WS_1008_POLICY_VIOLATION,
                )
                return
            routing_scope = self._select_routing_scope(authentication, credentials)
        except BackendWebSocketProtocolError as error:
            await self._reject(websocket, error.code, str(error), error.close_code)
            return
        except AuthenticationRejected as error:
            await self._reject(
                websocket,
                error.code,
                error.message,
                status.WS_1008_POLICY_VIOLATION,
            )
            return

        connection = WebSocketBackendConnection(
            websocket,
            self._capabilities,
            self._identifiers,
            self._config,
            self._telemetry,
        )
        await websocket.send_json(
            BackendWaitingResponse(protocol_version=1, type="backend.waiting").model_dump(
                mode="json"
            )
        )
        connection.start()
        admission_task = asyncio.create_task(
            self._admission.admit_backend(
                BackendAdmission(
                    authentication=authentication,
                    routing_scope=routing_scope,
                    connection=connection,
                    capabilities=request.capabilities,
                    subscriptions=request.subscriptions,
                )
            )
        )
        closed_task = asyncio.create_task(connection.wait_closed())
        try:
            done, _ = await asyncio.wait(
                (admission_task, closed_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if admission_task not in done:
                admission_task.cancel()
                await asyncio.gather(admission_task, return_exceptions=True)
                await closed_task
                return
            assignment = await admission_task
            await connection.announce_assignment(assignment)
            await closed_task
        except AdmissionRejected:
            pass
        except Exception:
            await connection.close(status.WS_1011_INTERNAL_ERROR, "internal error")
        finally:
            for task in (admission_task, closed_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(admission_task, closed_task, return_exceptions=True)
            await connection.aclose()

    async def _receive_handshake(
        self, websocket: WebSocket
    ) -> BackendConnectRequest | BackendResumeRequest:
        try:
            async with asyncio.timeout(self._config.handshake_timeout_ms / 1_000):
                message = await websocket.receive()
        except TimeoutError as error:
            raise BackendWebSocketProtocolError(
                "backend handshake deadline exceeded",
                code=ErrorCode.DEADLINE_EXCEEDED,
                close_code=status.WS_1008_POLICY_VIOLATION,
            ) from error
        except WebSocketDisconnect as error:
            raise BackendWebSocketProtocolError("backend disconnected during handshake") from error
        text = message.get("text")
        if text is None:
            raise BackendWebSocketProtocolError(
                "backend handshake must be text",
                code=ErrorCode.INVALID_ARGUMENT,
                close_code=status.WS_1003_UNSUPPORTED_DATA,
            )
        if len(text.encode("utf-8")) > self._config.max_text_message_bytes:
            raise BackendWebSocketProtocolError(
                "backend handshake exceeds configured limit",
                code=ErrorCode.RESOURCE_EXHAUSTED,
                close_code=status.WS_1009_MESSAGE_TOO_BIG,
            )
        try:
            return HANDSHAKE_ADAPTER.validate_json(text)
        except (ValidationError, ValueError) as error:
            raise BackendWebSocketProtocolError("malformed backend handshake") from error

    async def _reject(
        self,
        websocket: WebSocket,
        code: ErrorCode,
        message: str,
        close_code: int,
    ) -> None:
        error = ErrorInfo(
            error_id=ErrorId(self._identifiers.next_uuid()),
            code=code,
            message=message,
            scope=ErrorScope.CONNECTION,
            retryable=code
            in {
                ErrorCode.RESOURCE_EXHAUSTED,
                ErrorCode.DEADLINE_EXCEEDED,
                ErrorCode.UNAVAILABLE,
            },
        )
        with contextlib.suppress(WebSocketDisconnect, RuntimeError):
            await websocket.send_json(
                ConnectionRejectedResponse(
                    protocol_version=1,
                    type="connection.rejected",
                    error=error,
                ).model_dump(mode="json")
            )
            await websocket.close(close_code, message)


def create_backend_app(endpoint: BackendWebSocketEndpoint) -> Starlette:
    return Starlette(routes=[WebSocketRoute("/v1/sessions", endpoint.handle)])


def _credentials(websocket: WebSocket) -> WebSocketCredentials:
    client = websocket.client
    return WebSocketCredentials(
        peer_host=client.host if client is not None else "",
        headers=tuple(
            (name.decode("latin-1"), value.decode("latin-1"))
            for name, value in websocket.headers.raw
        ),
    )


def _single_routing_scope(
    authentication: BackendAuthentication,
    credentials: WebSocketCredentials,
) -> RoutingScopeId:
    del credentials
    if len(authentication.routing_scopes) != 1:
        raise AuthenticationRejected(
            ErrorCode.PERMISSION_DENIED,
            "backend connection requires one selected routing scope",
        )
    return next(iter(authentication.routing_scopes))


__all__ = (
    "BackendAdmissionService",
    "BackendWebSocketConfig",
    "BackendWebSocketEndpoint",
    "RoutingScopeSelector",
    "WebSocketCredentials",
    "create_backend_app",
)
