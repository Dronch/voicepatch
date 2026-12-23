import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any, Protocol, cast

from pydantic import TypeAdapter, ValidationError
from starlette import status
from starlette.applications import Starlette
from starlette.responses import Response
from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

from voicepatch import (
    AdmissionRejected,
    MediaAdmission,
    SessionAssignment,
    SessionRuntimeConfig,
)
from voicepatch.contracts import (
    AudioFormat,
    AudioFrame,
    CapabilityMap,
    ConnectionRejectedResponse,
    ErrorCode,
    ErrorId,
    ErrorInfo,
    ErrorScope,
    MediaAcceptedResponse,
    MediaClientControl,
    MediaConnectRequest,
    MediaStartControl,
    MediaStopControl,
    MediaWaitingResponse,
    PlaybackBreakControl,
    PlaybackProgressControl,
    SampleFormat,
    SessionId,
    SessionOutcome,
    WireAudioFormat,
)
from voicepatch.observability import NO_OP_TELEMETRY, TelemetryEmitter
from voicepatch.ports import (
    AuthenticationRejected,
    Clock,
    IdentifierSource,
    LogLevel,
    MetricKind,
    MetricRecord,
    SessionAuthenticator,
    Telemetry,
)
from voicepatch.runtime.timing import SystemClock

MEDIA_HANDSHAKE_ADAPTER = TypeAdapter[MediaConnectRequest](MediaConnectRequest)
MEDIA_CONTROL_ADAPTER = TypeAdapter[MediaClientControl](cast(Any, MediaClientControl))

MEDIA_CAPABILITIES: CapabilityMap = {
    "media.playback.break": True,
    "media.playback.progress.diagnostic": True,
}


class MediaAdmissionService(Protocol):
    async def admit_media(self, admission: MediaAdmission) -> SessionAssignment: ...


type MediaRuntimeConfigFactory = Callable[[MediaConnectRequest], SessionRuntimeConfig]


@dataclass(frozen=True, slots=True)
class MediaWebSocketCredentials:
    peer_host: str
    headers: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class MediaWebSocketConfig:
    max_text_message_bytes: int = 64 * 1024
    max_binary_frame_bytes: int = 64 * 1024
    inbound_audio_capacity: int = 16
    outbound_audio_capacity: int = 16
    authentication_timeout_ms: int = 5_000
    handshake_timeout_ms: int = 5_000

    def __post_init__(self) -> None:
        for name, value in (
            ("max_text_message_bytes", self.max_text_message_bytes),
            ("max_binary_frame_bytes", self.max_binary_frame_bytes),
            ("inbound_audio_capacity", self.inbound_audio_capacity),
            ("outbound_audio_capacity", self.outbound_audio_capacity),
            ("authentication_timeout_ms", self.authentication_timeout_ms),
            ("handshake_timeout_ms", self.handshake_timeout_ms),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")


class MediaWebSocketError(RuntimeError):
    pass


class MediaWebSocketDisconnected(MediaWebSocketError):
    pass


class MediaWebSocketProtocolError(MediaWebSocketError):
    def __init__(self, message: str, code: ErrorCode, close_code: int) -> None:
        self.code = code
        self.close_code = close_code
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class _InputFinished:
    error: MediaWebSocketError | None


@dataclass(frozen=True, slots=True)
class _OutboundAudio:
    frame: AudioFrame
    epoch: int
    sent: asyncio.Future[None]


type _InputItem = AudioFrame | _InputFinished


class _WebSocketMediaTransport:
    def __init__(
        self,
        websocket: WebSocket,
        input_format: AudioFormat,
        output_format: AudioFormat,
        config: MediaWebSocketConfig,
        clock: Clock,
        telemetry: Telemetry = NO_OP_TELEMETRY,
    ) -> None:
        self._websocket = websocket
        self._input_format = input_format
        self._output_format = output_format
        self._config = config
        self._clock = clock
        self._telemetry = TelemetryEmitter(telemetry, clock)
        self._session_id: SessionId | None = None
        self._last_underrun_count = 0
        self._incoming: asyncio.Queue[_InputItem] = asyncio.Queue(config.inbound_audio_capacity + 1)
        self._outgoing: asyncio.Queue[_OutboundAudio] = asyncio.Queue(
            config.outbound_audio_capacity
        )
        self._send_lock = asyncio.Lock()
        self._termination_lock = asyncio.Lock()
        self._accepted = asyncio.Event()
        self._disconnected = asyncio.Event()
        self._reader_task: asyncio.Task[None] | None = None
        self._writer_task: asyncio.Task[None] | None = None
        self._active_output: _OutboundAudio | None = None
        self._closed = False
        self._started = False
        self._incoming_claimed = False
        self._input_sequence = 0
        self._input_sample_count = 0
        self._playback_epoch = 0
        self._break_sequence = 1
        self._pacing_epoch = -1
        self._pacing_deadline_ns = 0
        self._pacing_last_sequence: int | None = None
        self._pacing_sleep: asyncio.Task[None] | None = None
        self._termination_reason = "open"
        self._failure_code: ErrorCode | None = None

    @property
    def capabilities(self) -> CapabilityMap:
        return dict(MEDIA_CAPABILITIES)

    @property
    def termination_reason(self) -> str:
        return self._termination_reason

    @property
    def failure_code(self) -> ErrorCode | None:
        return self._failure_code

    def start(self) -> None:
        if self._reader_task is not None or self._writer_task is not None:
            raise RuntimeError("media WebSocket transport is already started")
        self._reader_task = asyncio.create_task(
            self._read_messages(),
            name="voicepatch:websocket-media-reader",
        )
        self._writer_task = asyncio.create_task(
            self._write_audio(),
            name="voicepatch:websocket-media-writer",
        )

    async def accept(self, assignment: SessionAssignment) -> None:
        try:
            async with self._send_lock:
                if self._closed:
                    raise MediaWebSocketDisconnected("media WebSocket closed before assignment")
                await self._websocket.send_json(
                    MediaAcceptedResponse(
                        protocol_version=1,
                        type="media.accepted",
                        session_id=assignment.context.session_id,
                        connection_id=assignment.context.connection_id,
                        input_audio_format=_wire_format(self._input_format),
                        output_audio_format=_wire_format(self._output_format),
                        capabilities=assignment.media_capabilities,
                    ).model_dump(mode="json")
                )
                self._session_id = assignment.context.session_id
                self._accepted.set()
        except (WebSocketDisconnect, RuntimeError) as error:
            await self._terminate("disconnected", ErrorCode.UNAVAILABLE, None)
            raise MediaWebSocketDisconnected("media assignment send failed") from error

    def incoming_audio(self) -> AsyncIterator[AudioFrame]:
        if self._incoming_claimed:
            raise RuntimeError("media incoming audio can only be consumed once")
        self._incoming_claimed = True
        return self._iterate_incoming()

    async def send_audio(self, frame: AudioFrame) -> None:
        await self._accepted.wait()
        self._ensure_open()
        if not _matches_format(frame, self._output_format):
            raise ValueError("outbound audio does not match the negotiated format")
        if len(frame.data) > self._config.max_binary_frame_bytes:
            raise ValueError("outbound audio frame exceeds configured limit")
        sent = asyncio.get_running_loop().create_future()
        item = _OutboundAudio(frame, self._playback_epoch, sent)
        await self._outgoing.put(item)
        self._record_queue_depth("outbound", self._outgoing.qsize())
        await sent

    async def break_playback(self) -> None:
        await self._accepted.wait()
        self._ensure_open()
        self._playback_epoch += 1
        active = self._active_output
        if active is not None and not active.sent.done():
            active.sent.set_result(None)
        if self._pacing_sleep is not None and not self._pacing_sleep.done():
            self._pacing_sleep.cancel()
        while True:
            try:
                item = self._outgoing.get_nowait()
            except asyncio.QueueEmpty:
                break
            if not item.sent.done():
                item.sent.set_result(None)
        self._record_queue_depth("outbound", 0)
        try:
            async with self._send_lock:
                self._ensure_open()
                await self._websocket.send_json(
                    PlaybackBreakControl(
                        protocol_version=1,
                        type="playback.break",
                        sequence=self._break_sequence,
                    ).model_dump(mode="json")
                )
                self._break_sequence += 1
        except (WebSocketDisconnect, RuntimeError) as error:
            await self._terminate("disconnected", ErrorCode.UNAVAILABLE, None)
            raise MediaWebSocketDisconnected("playback break send failed") from error

    async def wait_disconnected(self) -> None:
        await self._disconnected.wait()

    async def aclose(self) -> None:
        await self._terminate("runtime_closed", None, status.WS_1000_NORMAL_CLOSURE)

    async def _fail_internal(self) -> None:
        await self._terminate(
            "failed",
            ErrorCode.INTERNAL,
            status.WS_1011_INTERNAL_ERROR,
            "internal error",
        )

    async def _iterate_incoming(self) -> AsyncIterator[AudioFrame]:
        while True:
            item = await self._incoming.get()
            self._record_queue_depth("inbound", self._incoming.qsize())
            if isinstance(item, AudioFrame):
                yield item
                continue
            if item.error is not None:
                raise item.error
            return

    async def _read_messages(self) -> None:
        try:
            while True:
                message = await self._websocket.receive()
                if message["type"] == "websocket.disconnect":
                    await self._terminate("disconnected", ErrorCode.UNAVAILABLE, None)
                    return
                data = message.get("bytes")
                if data is not None:
                    if not await self._accept_audio(data):
                        return
                    continue
                text = message.get("text")
                if text is None:
                    await self._fail(
                        ErrorCode.INVALID_ARGUMENT,
                        status.WS_1003_UNSUPPORTED_DATA,
                        "media messages must be binary PCM or JSON control",
                    )
                    return
                if not await self._accept_control(text):
                    return
        except WebSocketDisconnect:
            await self._terminate("disconnected", ErrorCode.UNAVAILABLE, None)
        except asyncio.CancelledError:
            raise
        except Exception:
            await self._fail(
                ErrorCode.INTERNAL,
                status.WS_1011_INTERNAL_ERROR,
                "media WebSocket reader failed",
            )

    async def _accept_audio(self, data: bytes) -> bool:
        if not self._accepted.is_set() or not self._started:
            await self._fail(
                ErrorCode.FAILED_PRECONDITION,
                status.WS_1008_POLICY_VIOLATION,
                "media stream is not started",
            )
            return False
        if not data:
            await self._fail(
                ErrorCode.INVALID_ARGUMENT,
                status.WS_1002_PROTOCOL_ERROR,
                "media PCM frame is empty",
            )
            return False
        if len(data) > self._config.max_binary_frame_bytes:
            await self._fail(
                ErrorCode.RESOURCE_EXHAUSTED,
                status.WS_1009_MESSAGE_TOO_BIG,
                "media PCM frame exceeds configured limit",
            )
            return False
        if len(data) % self._input_format.frame_width_bytes:
            await self._fail(
                ErrorCode.INVALID_ARGUMENT,
                status.WS_1002_PROTOCOL_ERROR,
                "media PCM frame is misaligned",
            )
            return False
        frame = AudioFrame(
            data=data,
            sample_rate_hz=self._input_format.sample_rate_hz,
            channels=self._input_format.channels,
            sample_format=self._input_format.sample_format,
            timestamp_ns=self._input_sample_count
            * 1_000_000_000
            // self._input_format.sample_rate_hz,
            sequence=self._input_sequence,
        )
        if self._incoming.qsize() >= self._config.inbound_audio_capacity:
            await self._fail(
                ErrorCode.RESOURCE_EXHAUSTED,
                status.WS_1009_MESSAGE_TOO_BIG,
                "media input queue is full",
            )
            return False
        self._incoming.put_nowait(frame)
        self._input_sequence += 1
        self._input_sample_count += frame.sample_count
        self._record_queue_depth("inbound", self._incoming.qsize())
        return True

    async def _accept_control(self, text: str) -> bool:
        if len(text.encode("utf-8")) > self._config.max_text_message_bytes:
            await self._fail(
                ErrorCode.RESOURCE_EXHAUSTED,
                status.WS_1009_MESSAGE_TOO_BIG,
                "media control exceeds configured limit",
            )
            return False
        try:
            control = MEDIA_CONTROL_ADAPTER.validate_json(text)
        except (ValidationError, ValueError):
            await self._fail(
                ErrorCode.PROTOCOL_ERROR,
                status.WS_1002_PROTOCOL_ERROR,
                "malformed media control",
            )
            return False
        if not self._accepted.is_set():
            await self._fail(
                ErrorCode.FAILED_PRECONDITION,
                status.WS_1008_POLICY_VIOLATION,
                "media control received before assignment",
            )
            return False
        if isinstance(control, MediaStartControl):
            if self._started:
                await self._fail(
                    ErrorCode.CONFLICT,
                    status.WS_1002_PROTOCOL_ERROR,
                    "media stream is already started",
                )
                return False
            self._started = True
            return True
        if isinstance(control, MediaStopControl):
            if not self._started:
                await self._fail(
                    ErrorCode.FAILED_PRECONDITION,
                    status.WS_1002_PROTOCOL_ERROR,
                    "media stream is not started",
                )
                return False
            await self._terminate("stopped", None, status.WS_1000_NORMAL_CLOSURE)
            return False
        if not self._started:
            await self._fail(
                ErrorCode.FAILED_PRECONDITION,
                status.WS_1002_PROTOCOL_ERROR,
                "playback progress requires a started media stream",
            )
            return False
        self._record_progress(control)
        return True

    async def _write_audio(self) -> None:
        item: _OutboundAudio | None = None
        try:
            while True:
                item = await self._outgoing.get()
                self._active_output = item
                self._record_queue_depth("outbound", self._outgoing.qsize())
                if item.sent.done() or item.epoch != self._playback_epoch:
                    if not item.sent.done():
                        item.sent.set_result(None)
                    self._active_output = None
                    continue
                if not await self._pace(item):
                    self._active_output = None
                    continue
                async with self._send_lock:
                    self._ensure_open()
                    if item.epoch == self._playback_epoch:
                        await self._websocket.send_bytes(item.frame.data)
                if not item.sent.done():
                    item.sent.set_result(None)
                self._active_output = None
        except asyncio.CancelledError:
            if item is not None and not item.sent.done():
                item.sent.set_exception(MediaWebSocketDisconnected("media connection closed"))
            raise
        except Exception:
            if item is not None and not item.sent.done():
                item.sent.set_exception(MediaWebSocketDisconnected("media send failed"))
            await self._terminate("disconnected", ErrorCode.UNAVAILABLE, None)

    async def _pace(self, item: _OutboundAudio) -> bool:
        frame = item.frame
        if (
            item.epoch != self._pacing_epoch
            or frame.discontinuity
            or (
                self._pacing_last_sequence is not None
                and frame.sequence <= self._pacing_last_sequence
            )
        ):
            self._pacing_epoch = item.epoch
            self._pacing_deadline_ns = self._clock.monotonic_ns()
        sleep = asyncio.create_task(self._clock.sleep_until_ns(self._pacing_deadline_ns))
        self._pacing_sleep = sleep
        try:
            await sleep
        except asyncio.CancelledError:
            if item.epoch != self._playback_epoch:
                return False
            raise
        finally:
            if self._pacing_sleep is sleep:
                self._pacing_sleep = None
        if item.epoch != self._playback_epoch:
            return False
        lag_ms = max(0, self._clock.monotonic_ns() - self._pacing_deadline_ns) / 1_000_000
        self._telemetry.record_metric(
            MetricRecord(
                "voicepatch_media_pacing_lag_ms",
                MetricKind.HISTOGRAM,
                lag_ms,
                unit="ms",
            )
        )
        self._pacing_deadline_ns += frame.sample_count * 1_000_000_000 // frame.sample_rate_hz
        self._pacing_last_sequence = frame.sequence
        return True

    async def _fail(self, code: ErrorCode, close_code: int, reason: str) -> None:
        await self._terminate("failed", code, close_code, reason)

    async def _terminate(
        self,
        reason: str,
        failure_code: ErrorCode | None,
        close_code: int | None,
        close_reason: str = "media connection closed",
    ) -> None:
        async with self._termination_lock:
            if self._closed:
                return
            self._closed = True
            self._termination_reason = reason
            self._failure_code = failure_code
            self._accepted.set()
            self._signal_input(
                MediaWebSocketError(close_reason) if failure_code is not None else None
            )
            self._fail_pending_output()
            if (
                close_code is not None
                and self._websocket.application_state is WebSocketState.CONNECTED
            ):
                with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                    await self._websocket.close(close_code, close_reason)
            tasks = tuple(
                task
                for task in (self._reader_task, self._writer_task)
                if task is not None and task is not asyncio.current_task()
            )
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._disconnected.set()

    def _signal_input(self, error: MediaWebSocketError | None) -> None:
        if error is not None:
            while not self._incoming.empty():
                self._incoming.get_nowait()
        self._incoming.put_nowait(_InputFinished(error))

    def _fail_pending_output(self) -> None:
        while True:
            try:
                item = self._outgoing.get_nowait()
            except asyncio.QueueEmpty:
                return
            if not item.sent.done():
                item.sent.set_exception(MediaWebSocketDisconnected("media connection closed"))

    def _record_progress(self, progress: PlaybackProgressControl) -> None:
        for metric, value, unit in (
            ("voicepatch_media_played_samples", progress.played_sample_count, "samples"),
            ("voicepatch_media_buffered_samples", progress.buffered_sample_count, "samples"),
            ("voicepatch_media_underruns", progress.underrun_count, "events"),
        ):
            self._telemetry.record_metric(
                MetricRecord(metric, MetricKind.HISTOGRAM, value, unit=unit)
            )
        new_underruns = progress.underrun_count - self._last_underrun_count
        self._last_underrun_count = progress.underrun_count
        if new_underruns > 0:
            self._telemetry.metric(
                "voicepatch_media_underruns_total", MetricKind.COUNTER, new_underruns
            )
            self._telemetry.log(
                "playback.buffer_underrun",
                LogLevel.INFO,
                (("session_id", str(self._session_id)), ("count", new_underruns)),
            )

    def _record_queue_depth(self, direction: str, depth: int) -> None:
        self._telemetry.record_metric(
            MetricRecord(
                "voicepatch_media_websocket_queue_depth",
                MetricKind.HISTOGRAM,
                depth,
                unit="frames",
                attributes=(("direction", direction),),
            )
        )

    def _ensure_open(self) -> None:
        if self._closed:
            raise MediaWebSocketDisconnected("media WebSocket is closed")


class MediaWebSocketEndpoint:
    def __init__(
        self,
        admission: MediaAdmissionService,
        authenticator: SessionAuthenticator[MediaWebSocketCredentials],
        runtime_config_factory: MediaRuntimeConfigFactory,
        identifiers: IdentifierSource,
        *,
        config: MediaWebSocketConfig | None = None,
        clock: Clock | None = None,
        telemetry: Telemetry = NO_OP_TELEMETRY,
    ) -> None:
        self._admission = admission
        self._authenticator = authenticator
        self._runtime_config_factory = runtime_config_factory
        self._identifiers = identifiers
        self._config = config or MediaWebSocketConfig()
        self._clock = clock or SystemClock()
        self._telemetry = telemetry

    async def handle(self, websocket: WebSocket) -> None:
        credentials = _credentials(websocket)
        try:
            async with asyncio.timeout(self._config.authentication_timeout_ms / 1_000):
                authentication = await self._authenticator.authenticate_session(credentials)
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
            runtime_config = self._runtime_config_factory(request)
            input_format = _audio_format(request.input_audio_format)
            output_format = _audio_format(request.output_audio_format)
            if runtime_config.input_audio_format != input_format:
                raise MediaWebSocketError("runtime input format does not match media handshake")
            if runtime_config.output_audio_format != output_format:
                raise MediaWebSocketError("runtime output format does not match media handshake")
        except MediaWebSocketProtocolError as error:
            await self._reject(websocket, error.code, str(error), error.close_code)
            return
        except (MediaWebSocketError, ValidationError, ValueError) as error:
            await self._reject(
                websocket,
                ErrorCode.INVALID_ARGUMENT,
                str(error),
                status.WS_1008_POLICY_VIOLATION,
            )
            return

        transport = _WebSocketMediaTransport(
            websocket,
            input_format,
            output_format,
            self._config,
            self._clock,
            self._telemetry,
        )
        await websocket.send_json(
            MediaWaitingResponse(protocol_version=1, type="media.waiting").model_dump(mode="json")
        )
        transport.start()
        admission_task = asyncio.create_task(
            self._admission.admit_media(
                MediaAdmission(
                    authentication=authentication,
                    transport=transport,
                    config=runtime_config,
                    capabilities=request.capabilities,
                    conversation_id=request.conversation_id,
                    external_call_id=request.external_call_id,
                    transport_metadata=request.transport_metadata,
                )
            )
        )
        disconnected_task = asyncio.create_task(transport.wait_disconnected())
        retained = False
        try:
            done, _ = await asyncio.wait(
                (admission_task, disconnected_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if admission_task not in done:
                admission_task.cancel()
                await asyncio.gather(admission_task, return_exceptions=True)
                return
            assignment = await admission_task
            await transport.accept(assignment)
            retained = True
            await disconnected_task
            await self._request_drain(assignment, transport)
        except AdmissionRejected as error:
            await self._reject(
                websocket,
                error.code,
                error.message,
                status.WS_1008_POLICY_VIOLATION,
            )
        except Exception:
            await transport._fail_internal()
        finally:
            for task in (admission_task, disconnected_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(admission_task, disconnected_task, return_exceptions=True)
            if not retained:
                await transport.aclose()

    async def _request_drain(
        self,
        assignment: SessionAssignment,
        transport: _WebSocketMediaTransport,
    ) -> None:
        if transport.termination_reason == "runtime_closed" or not assignment.runtime.running:
            return
        try:
            if transport.termination_reason == "stopped":
                await assignment.runtime.request_shutdown(SessionOutcome.COMPLETED)
                return
            code = transport.failure_code or ErrorCode.UNAVAILABLE
            await assignment.runtime.request_shutdown(
                SessionOutcome.FAILED,
                ErrorInfo(
                    error_id=ErrorId(self._identifiers.next_uuid()),
                    code=code,
                    message="media connection terminated",
                    scope=ErrorScope.SESSION,
                    retryable=code is ErrorCode.UNAVAILABLE,
                ),
            )
        except RuntimeError:
            return

    async def _receive_handshake(self, websocket: WebSocket) -> MediaConnectRequest:
        try:
            async with asyncio.timeout(self._config.handshake_timeout_ms / 1_000):
                message = await websocket.receive()
        except TimeoutError as error:
            raise MediaWebSocketProtocolError(
                "media handshake deadline exceeded",
                ErrorCode.DEADLINE_EXCEEDED,
                status.WS_1008_POLICY_VIOLATION,
            ) from error
        except WebSocketDisconnect as error:
            raise MediaWebSocketProtocolError(
                "media disconnected during handshake",
                ErrorCode.UNAVAILABLE,
                status.WS_1013_TRY_AGAIN_LATER,
            ) from error
        text = message.get("text")
        if text is None:
            raise MediaWebSocketProtocolError(
                "media handshake must be text",
                ErrorCode.INVALID_ARGUMENT,
                status.WS_1003_UNSUPPORTED_DATA,
            )
        if len(text.encode("utf-8")) > self._config.max_text_message_bytes:
            raise MediaWebSocketProtocolError(
                "media handshake exceeds configured limit",
                ErrorCode.RESOURCE_EXHAUSTED,
                status.WS_1009_MESSAGE_TOO_BIG,
            )
        try:
            return MEDIA_HANDSHAKE_ADAPTER.validate_json(text)
        except (ValidationError, ValueError) as error:
            raise MediaWebSocketProtocolError(
                "malformed media handshake",
                ErrorCode.PROTOCOL_ERROR,
                status.WS_1002_PROTOCOL_ERROR,
            ) from error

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


def create_media_app(endpoint: MediaWebSocketEndpoint) -> Starlette:
    return Starlette(routes=[WebSocketRoute("/v1/media", endpoint.handle)])


def _audio_format(value: Any) -> AudioFormat:
    return AudioFormat(
        sample_rate_hz=value.sample_rate_hz,
        channels=value.channels,
        sample_format=SampleFormat.PCM_S16LE,
    )


def _wire_format(value: AudioFormat) -> WireAudioFormat:
    return WireAudioFormat(
        sample_rate_hz=value.sample_rate_hz,
        channels=1,
        sample_format=SampleFormat.PCM_S16LE,
    )


def _matches_format(frame: AudioFrame, expected: AudioFormat) -> bool:
    return (
        frame.sample_rate_hz == expected.sample_rate_hz
        and frame.channels == expected.channels
        and frame.sample_format is expected.sample_format
    )


def _credentials(websocket: WebSocket) -> MediaWebSocketCredentials:
    client = websocket.client
    return MediaWebSocketCredentials(
        peer_host=client.host if client is not None else "",
        headers=tuple(
            (name.decode("latin-1"), value.decode("latin-1"))
            for name, value in websocket.headers.raw
        ),
    )


__all__ = (
    "MediaAdmissionService",
    "MediaRuntimeConfigFactory",
    "MediaWebSocketConfig",
    "MediaWebSocketCredentials",
    "MediaWebSocketEndpoint",
    "create_media_app",
)
