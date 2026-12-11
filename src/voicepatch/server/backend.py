import asyncio
import contextlib
import secrets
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
    ConnectionRejectedResponse,
    ErrorCode,
    ErrorId,
    ErrorInfo,
    ErrorScope,
    NegotiatedCapabilities,
    RoutingScopeId,
    SessionAssignedResponse,
    SessionContext,
    WireMessageId,
)
from voicepatch.ports import (
    AuthenticationRejected,
    BackendAuthenticator,
    BackendSession,
    IdentifierSource,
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

    def __post_init__(self) -> None:
        if self.max_text_message_bytes <= 0:
            raise ValueError("max_text_message_bytes must be positive")
        if self.inbound_message_capacity <= 0:
            raise ValueError("inbound_message_capacity must be positive")
        if self.authentication_timeout_ms <= 0:
            raise ValueError("authentication_timeout_ms must be positive")
        if self.handshake_timeout_ms <= 0:
            raise ValueError("handshake_timeout_ms must be positive")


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


type _InboundMessage = BackendClientCommandEnvelope | BackendClientControlEnvelope | _ReaderFinished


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
            if isinstance(message, BackendClientControlEnvelope):
                continue
            if message.session_id != self._context.session_id:
                await self._connection.close(
                    status.WS_1002_PROTOCOL_ERROR,
                    "session mismatch",
                )
                raise BackendWebSocketProtocolError("command belongs to another session")
            yield message.payload


class WebSocketBackendConnection:
    def __init__(
        self,
        websocket: WebSocket,
        capabilities: CapabilityMap,
        identifiers: IdentifierSource,
        config: BackendWebSocketConfig,
    ) -> None:
        self._websocket = websocket
        self._capabilities: CapabilityMap = dict(capabilities)
        self._identifiers = identifiers
        self._config = config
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
                next_backend_sequence=1,
                next_gateway_sequence=self._gateway_sequence,
            )
        )
        self._close_code = status.WS_1000_NORMAL_CLOSURE
        self._assignment_ready.set()

    async def send_event(self, event: BackendEvent) -> None:
        envelope = BackendServerEventEnvelope(
            envelope_version=1,
            kind="event",
            id=WireMessageId(event.event_id),
            session_id=event.session_id,
            sequence=self._next_gateway_sequence(),
            payload=event,
        )
        await self._send_model(envelope)

    async def send_result(self, result: CommandResult) -> None:
        envelope = BackendServerCommandResultEnvelope(
            envelope_version=1,
            kind="command_result",
            id=WireMessageId(self._identifiers.next_uuid()),
            session_id=result.session_id,
            sequence=self._next_gateway_sequence(),
            causation_id=WireMessageId(result.message_id),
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
                    self._incoming.put_nowait(envelope)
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
    ) -> None:
        self._admission = admission
        self._authenticator = authenticator
        self._capabilities = dict(capabilities)
        self._identifiers = identifiers
        self._config = config or BackendWebSocketConfig()
        self._select_routing_scope = routing_scope_selector or _single_routing_scope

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
