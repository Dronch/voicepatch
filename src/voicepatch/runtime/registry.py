import asyncio
from collections import defaultdict, deque
from collections.abc import Collection, Coroutine, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from voicepatch.contracts import (
    BackendAttachmentRequest,
    BackendAuthentication,
    BackendSubscription,
    CapabilityRequest,
    ConnectionId,
    ConversationId,
    ErrorCode,
    ExternalCallId,
    NegotiatedCapabilities,
    RoutingScopeId,
    SessionAuthentication,
    SessionContext,
    SessionId,
    SessionOutcome,
)
from voicepatch.observability import NO_OP_TELEMETRY, TelemetryEmitter
from voicepatch.ports import (
    AuthenticationRejected,
    BackendAttachmentAuthorizer,
    BackendConnection,
    Clock,
    EventJournal,
    IdentifierSource,
    LedgerStore,
    LogLevel,
    MediaTransport,
    MetricKind,
    PersistenceAdmission,
    PersistenceLease,
    PersistenceUnavailable,
    STTProvider,
    Telemetry,
    TTSProvider,
    VADProvider,
)

from .capabilities import (
    CapabilityNegotiationError,
    negotiate_capabilities,
    negotiate_subscriptions,
)
from .config import SessionRuntimeConfig
from .session import SessionRuntime, SessionRuntimeDependencies
from .timing import Deadline, DeadlineExceeded, run_with_deadline


class SessionRegistryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    pending_media_capacity: int = Field(gt=0)
    pending_backend_capacity: int = Field(gt=0)
    active_session_capacity: int = Field(gt=0)
    admission_timeout_ms: int = Field(gt=0)


class AdmissionRejected(Exception):
    def __init__(self, code: ErrorCode, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class MediaAdmission:
    authentication: SessionAuthentication
    transport: MediaTransport
    config: SessionRuntimeConfig
    capabilities: CapabilityRequest = field(default_factory=CapabilityRequest)
    conversation_id: ConversationId | None = None
    external_call_id: ExternalCallId | None = None
    transport_metadata: Mapping[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BackendAdmission:
    authentication: BackendAuthentication
    routing_scope: RoutingScopeId
    connection: BackendConnection
    capabilities: CapabilityRequest = field(default_factory=CapabilityRequest)
    subscriptions: Collection[BackendSubscription] = ()


@dataclass(frozen=True, slots=True)
class SessionAssignment:
    context: SessionContext
    backend_capabilities: NegotiatedCapabilities
    media_capabilities: NegotiatedCapabilities
    subscriptions: frozenset[BackendSubscription]
    runtime: SessionRuntime


@dataclass(frozen=True, slots=True)
class SessionRegistryDependencies:
    vad_provider: VADProvider
    stt_provider: STTProvider
    tts_provider: TTSProvider
    ledger_store: LedgerStore
    event_journal: EventJournal
    clock: Clock
    identifiers: IdentifierSource
    attachment_authorizer: BackendAttachmentAuthorizer
    telemetry: Telemetry = NO_OP_TELEMETRY
    persistence_admission: PersistenceAdmission | None = None


type _State = Literal["queued", "matching", "assigned", "withdrawn", "rejected"]


@dataclass(eq=False, slots=True)
class _PendingMedia:
    value: MediaAdmission
    capabilities: NegotiatedCapabilities
    result: asyncio.Future[SessionAssignment]
    state: _State = "queued"


@dataclass(eq=False, slots=True)
class _PendingBackend:
    value: BackendAdmission
    capabilities: NegotiatedCapabilities
    subscriptions: frozenset[BackendSubscription]
    result: asyncio.Future[SessionAssignment]
    state: _State = "queued"


@dataclass(slots=True)
class _ScopeQueue:
    media: deque[_PendingMedia] = field(default_factory=deque)
    backends: deque[_PendingBackend] = field(default_factory=deque)


@dataclass(eq=False, slots=True)
class _Match:
    media: _PendingMedia
    backend: _PendingBackend
    task: asyncio.Task[None] | None = None
    finalized: bool = False


class SessionRegistry:
    def __init__(
        self,
        config: SessionRegistryConfig,
        dependencies: SessionRegistryDependencies,
    ) -> None:
        self._config = config
        self._dependencies = dependencies
        self._telemetry = TelemetryEmitter(dependencies.telemetry, dependencies.clock)
        self._lock = asyncio.Lock()
        self._scopes: dict[RoutingScopeId, _ScopeQueue] = defaultdict(_ScopeQueue)
        self._pending_media_count = 0
        self._pending_backend_count = 0
        self._reserved_count = 0
        self._matches: set[_Match] = set()
        self._active: dict[SessionId, asyncio.Task[None]] = {}
        self._active_runtimes: dict[SessionId, SessionRuntime] = {}
        self._idle = asyncio.Event()
        self._idle.set()
        self._task_group: asyncio.TaskGroup | None = None
        self._closed = False
        self._disposed = False

    @property
    def pending_media_count(self) -> int:
        return self._pending_media_count

    @property
    def pending_backend_count(self) -> int:
        return self._pending_backend_count

    @property
    def active_session_count(self) -> int:
        return len(self._active)

    def bind_task_group(self, task_group: asyncio.TaskGroup) -> None:
        if self._task_group is not None:
            raise RuntimeError("session registry task group is already bound")
        if self._matches or self._active:
            raise RuntimeError("session registry task group must be bound before admission")
        self._task_group = task_group

    async def admit_media(self, admission: MediaAdmission) -> SessionAssignment:
        try:
            capabilities = negotiate_capabilities(
                admission.capabilities, admission.transport.capabilities
            )
        except CapabilityNegotiationError as error:
            await admission.transport.aclose()
            raise AdmissionRejected(ErrorCode.UNSUPPORTED_CAPABILITY, str(error)) from error
        record = _PendingMedia(admission, capabilities, asyncio.get_running_loop().create_future())
        try:
            await self._enqueue_media(record)
        except asyncio.CancelledError:
            record.state = "withdrawn"
            await admission.transport.aclose()
            raise
        except AdmissionRejected:
            if record.state == "queued":
                record.state = "rejected"
                await admission.transport.aclose()
            raise
        return await self._wait(record, "media")

    async def admit_backend(self, admission: BackendAdmission) -> SessionAssignment:
        if admission.routing_scope not in admission.authentication.routing_scopes:
            await admission.connection.aclose()
            raise AdmissionRejected(
                ErrorCode.PERMISSION_DENIED,
                "backend is not authorized for the selected routing scope",
            )
        try:
            capabilities = negotiate_capabilities(
                admission.capabilities, admission.connection.capabilities
            )
        except CapabilityNegotiationError as error:
            await admission.connection.aclose()
            raise AdmissionRejected(ErrorCode.UNSUPPORTED_CAPABILITY, str(error)) from error
        record = _PendingBackend(
            admission,
            capabilities,
            negotiate_subscriptions(admission.subscriptions, capabilities),
            asyncio.get_running_loop().create_future(),
        )
        try:
            await self._enqueue_backend(record)
        except asyncio.CancelledError:
            record.state = "withdrawn"
            await admission.connection.aclose()
            raise
        except AdmissionRejected:
            if record.state == "queued":
                record.state = "rejected"
                await admission.connection.aclose()
            raise
        return await self._wait(record, "backend")

    async def aclose(self) -> None:
        await self.begin_draining()
        async with self._lock:
            if self._disposed:
                return
            self._disposed = True
            matches = [match.task for match in self._matches if match.task is not None]
            active = list(self._active.values())
        for task in (*matches, *active):
            task.cancel()
        await asyncio.gather(*matches, *active, return_exceptions=True)

    async def begin_draining(self) -> None:
        async with self._lock:
            if self._closed:
                return
            self._closed = True
            media = [record for scope in self._scopes.values() for record in scope.media]
            backends = [record for scope in self._scopes.values() for record in scope.backends]
            for media_record in media:
                self._reject_record(media_record, ErrorCode.CANCELLED, "session registry draining")
            for backend_record in backends:
                self._reject_record(
                    backend_record, ErrorCode.CANCELLED, "session registry draining"
                )
            self._set_pending("media", 0)
            self._set_pending("backend", 0)
            self._scopes.clear()
            runtimes = tuple(self._active_runtimes.values())
        await asyncio.gather(
            *(record.value.transport.aclose() for record in media),
            *(record.value.connection.aclose() for record in backends),
            return_exceptions=True,
        )
        await asyncio.gather(
            *(self._request_runtime_drain(runtime) for runtime in runtimes),
            return_exceptions=True,
        )

    async def wait_drained(self) -> None:
        await self._idle.wait()

    async def _enqueue_media(self, record: _PendingMedia) -> None:
        async with self._lock:
            self._ensure_open()
            if self._pending_media_count >= self._config.pending_media_capacity:
                rejected = True
                self._record_rejection("media", ErrorCode.RESOURCE_EXHAUSTED)
            else:
                scope = record.value.authentication.routing_scope
                self._scopes[scope].media.append(record)
                self._change_pending("media", 1)
                self._schedule_locked()
                rejected = False
        if rejected:
            record.state = "rejected"
            await record.value.transport.aclose()
            raise AdmissionRejected(ErrorCode.RESOURCE_EXHAUSTED, "media admission queue is full")

    async def _enqueue_backend(self, record: _PendingBackend) -> None:
        async with self._lock:
            self._ensure_open()
            if self._pending_backend_count >= self._config.pending_backend_capacity:
                rejected = True
                self._record_rejection("backend", ErrorCode.RESOURCE_EXHAUSTED)
            else:
                self._scopes[record.value.routing_scope].backends.append(record)
                self._change_pending("backend", 1)
                self._schedule_locked()
                rejected = False
        if rejected:
            record.state = "rejected"
            await record.value.connection.aclose()
            raise AdmissionRejected(ErrorCode.RESOURCE_EXHAUSTED, "backend admission queue is full")

    async def _wait(
        self,
        record: _PendingMedia | _PendingBackend,
        side: Literal["media", "backend"],
    ) -> SessionAssignment:
        try:
            return await run_with_deadline(
                asyncio.shield(record.result),
                clock=self._dependencies.clock,
                deadline=Deadline.after(
                    self._dependencies.clock,
                    self._config.admission_timeout_ms * 1_000_000,
                ),
            )
        except DeadlineExceeded as error:
            if record.result.done() and not record.result.cancelled():
                return record.result.result()
            self._record_rejection(side, ErrorCode.DEADLINE_EXCEEDED)
            await self._withdraw(record)
            raise AdmissionRejected(
                ErrorCode.DEADLINE_EXCEEDED, f"{side} admission deadline exceeded"
            ) from error
        except asyncio.CancelledError:
            await self._withdraw(record)
            raise

    async def _withdraw(self, record: _PendingMedia | _PendingBackend) -> None:
        resource: MediaTransport | BackendConnection | None = None
        match_task: asyncio.Task[None] | None = None
        async with self._lock:
            if record.state == "queued":
                if isinstance(record, _PendingMedia):
                    scope_id = record.value.authentication.routing_scope
                    self._scopes[scope_id].media.remove(record)
                    self._change_pending("media", -1)
                    resource = record.value.transport
                else:
                    scope_id = record.value.routing_scope
                    self._scopes[scope_id].backends.remove(record)
                    self._change_pending("backend", -1)
                    resource = record.value.connection
                record.state = "withdrawn"
                self._remove_empty_scope(scope_id)
            elif record.state == "matching":
                record.state = "withdrawn"
                match_task = next(
                    match.task
                    for match in self._matches
                    if record is match.media or record is match.backend
                )
        if resource is not None:
            await resource.aclose()
        if match_task is not None:
            match_task.cancel()
            await asyncio.gather(match_task, return_exceptions=True)

    def _schedule_locked(self) -> None:
        if self._closed:
            return
        for scope_id in tuple(self._scopes):
            queue = self._scopes[scope_id]
            while (
                queue.media
                and queue.backends
                and len(self._active) + self._reserved_count < self._config.active_session_capacity
            ):
                media = queue.media.popleft()
                backend = queue.backends.popleft()
                self._change_pending("media", -1)
                self._change_pending("backend", -1)
                media.state = backend.state = "matching"
                match = _Match(media, backend)
                self._reserved_count += 1
                self._matches.add(match)
                match.task = self._create_task(
                    self._complete_match(match),
                    "voicepatch:admission-match",
                )
            self._remove_empty_scope(scope_id)

    async def _complete_match(self, match: _Match) -> None:
        persistence: PersistenceLease | None = None
        try:
            await asyncio.sleep(0)
            if match.media.state == "withdrawn" or match.backend.state == "withdrawn":
                await self._reject_match(match, ErrorCode.CANCELLED, "admission was cancelled")
                return
            context = self._create_context(match.media.value)
            await self._dependencies.attachment_authorizer.authorize_attachment(
                match.backend.value.authentication,
                BackendAttachmentRequest(
                    session_id=context.session_id,
                    routing_scope=match.media.value.authentication.routing_scope,
                    session_principal=context.principal,
                ),
            )
            if self._dependencies.persistence_admission is not None:
                persistence = await self._dependencies.persistence_admission.reserve(
                    context.session_id
                )
            runtime = SessionRuntime(
                context,
                match.backend.capabilities,
                match.media.value.config,
                SessionRuntimeDependencies(
                    transport=match.media.value.transport,
                    backend_provider=match.backend.value.connection,
                    vad_provider=self._dependencies.vad_provider,
                    stt_provider=self._dependencies.stt_provider,
                    tts_provider=self._dependencies.tts_provider,
                    ledger_store=self._dependencies.ledger_store,
                    event_journal=self._dependencies.event_journal,
                    clock=self._dependencies.clock,
                    identifiers=self._dependencies.identifiers,
                    telemetry=self._dependencies.telemetry,
                    persistence=persistence,
                ),
                subscriptions=match.backend.subscriptions,
            )
            assignment = SessionAssignment(
                context,
                match.backend.capabilities,
                match.media.capabilities,
                match.backend.subscriptions,
                runtime,
            )
            async with self._lock:
                if self._closed or "withdrawn" in (match.media.state, match.backend.state):
                    reject = True
                else:
                    reject = False
                    self._finalize_match_locked(match)
                    match.media.state = match.backend.state = "assigned"
                    task = self._create_task(
                        self._run_active(
                            context.session_id,
                            runtime,
                            match.backend.value.connection,
                        ),
                        f"voicepatch:session:{context.session_id}",
                    )
                    if persistence is not None:
                        reservation = persistence

                        def release_reservation(_: asyncio.Task[None]) -> None:
                            reservation.release()

                        task.add_done_callback(release_reservation)
                    self._active[context.session_id] = task
                    self._active_runtimes[context.session_id] = runtime
                    self._idle.clear()
                    self._telemetry.metric(
                        "voicepatch_registry_sessions_active", MetricKind.UP_DOWN_COUNTER, 1
                    )
                    match.media.result.set_result(assignment)
                    match.backend.result.set_result(assignment)
            if reject:
                await self._reject_match(match, ErrorCode.CANCELLED, "admission was cancelled")
        except AuthenticationRejected as error:
            await self._reject_match(match, error.code, error.message)
        except PersistenceUnavailable:
            await self._reject_match(
                match, ErrorCode.UNAVAILABLE, "required persistence is unavailable"
            )
        except asyncio.CancelledError:
            await asyncio.shield(
                self._reject_match(match, ErrorCode.CANCELLED, "session registry closed")
            )
            raise
        except Exception:
            await self._reject_match(match, ErrorCode.INTERNAL, "session admission failed")
        finally:
            if persistence is not None and match.media.state != "assigned":
                persistence.release()

    async def _reject_match(self, match: _Match, code: ErrorCode, message: str) -> None:
        async with self._lock:
            if match.media.state == "assigned":
                return
            if not match.finalized:
                self._finalize_match_locked(match)
                self._reject_record(match.media, code, message)
                self._reject_record(match.backend, code, message)
                self._schedule_locked()
        await asyncio.gather(
            match.media.value.transport.aclose(),
            match.backend.value.connection.aclose(),
            return_exceptions=True,
        )

    def _finalize_match_locked(self, match: _Match) -> None:
        match.finalized = True
        self._matches.discard(match)
        self._reserved_count -= 1

    async def _run_active(
        self,
        session_id: SessionId,
        runtime: SessionRuntime,
        connection: BackendConnection,
    ) -> None:
        try:
            await runtime.run()
        except asyncio.CancelledError:
            raise
        except Exception:
            self._telemetry.log("session.runtime_failed", LogLevel.ERROR)
        finally:
            await connection.aclose()
            async with self._lock:
                if self._active.pop(session_id, None) is not None:
                    self._active_runtimes.pop(session_id, None)
                    self._telemetry.metric(
                        "voicepatch_registry_sessions_active", MetricKind.UP_DOWN_COUNTER, -1
                    )
                if not self._active:
                    self._idle.set()
                self._schedule_locked()

    async def _request_runtime_drain(self, runtime: SessionRuntime) -> None:
        if not runtime.running:
            try:
                await runtime.wait_started()
            except Exception:
                return
        if not runtime.running:
            return
        try:
            await runtime.request_shutdown(SessionOutcome.CANCELLED)
        except RuntimeError:
            return

    def _create_task(
        self,
        operation: Coroutine[Any, Any, None],
        name: str,
    ) -> asyncio.Task[None]:
        if self._task_group is not None:
            return self._task_group.create_task(operation, name=name)
        return asyncio.create_task(operation, name=name)

    def _create_context(self, admission: MediaAdmission) -> SessionContext:
        identifiers = self._dependencies.identifiers
        return SessionContext(
            session_id=SessionId(identifiers.next_uuid()),
            conversation_id=admission.conversation_id or ConversationId(identifiers.next_uuid()),
            connection_id=ConnectionId(identifiers.next_uuid()),
            external_call_id=admission.external_call_id,
            principal=admission.authentication.principal,
            transport_metadata=dict(admission.transport_metadata),
        )

    def _reject_record(
        self,
        record: _PendingMedia | _PendingBackend,
        code: ErrorCode,
        message: str,
    ) -> None:
        if record.state != "withdrawn":
            record.state = "rejected"
        if record.state != "withdrawn" and not record.result.done():
            record.result.set_exception(AdmissionRejected(code, message))

    def _ensure_open(self) -> None:
        if self._closed:
            raise AdmissionRejected(ErrorCode.UNAVAILABLE, "session registry is closed")

    def _remove_empty_scope(self, scope_id: RoutingScopeId) -> None:
        queue = self._scopes.get(scope_id)
        if queue is not None and not queue.media and not queue.backends:
            del self._scopes[scope_id]

    def _change_pending(self, side: Literal["media", "backend"], delta: int) -> None:
        if side == "media":
            self._pending_media_count += delta
        else:
            self._pending_backend_count += delta
        self._telemetry.metric(
            "voicepatch_admissions_pending",
            MetricKind.UP_DOWN_COUNTER,
            delta,
            attributes=(("side", side),),
        )

    def _set_pending(self, side: Literal["media", "backend"], value: int) -> None:
        current = self._pending_media_count if side == "media" else self._pending_backend_count
        if current != value:
            self._change_pending(side, value - current)

    def _record_rejection(self, side: str, code: ErrorCode) -> None:
        self._telemetry.metric(
            "voicepatch_admission_rejections_total",
            MetricKind.COUNTER,
            1,
            attributes=(("side", side), ("reason", code.value)),
        )


__all__ = (
    "AdmissionRejected",
    "BackendAdmission",
    "MediaAdmission",
    "SessionAssignment",
    "SessionRegistry",
    "SessionRegistryConfig",
    "SessionRegistryDependencies",
)
