from collections.abc import Sequence
from dataclasses import dataclass

from starlette.applications import Starlette

from voicepatch import SessionRegistry, SessionRegistryDependencies
from voicepatch.contracts import CapabilityMap, ErrorCode, RoutingScopeId
from voicepatch.observability import NO_OP_TELEMETRY
from voicepatch.ports import (
    AuthenticationRejected,
    BackendAttachmentAuthorizer,
    BackendAuthenticator,
    Clock,
    EventJournal,
    IdentifierSource,
    LedgerStore,
    PersistenceAdmission,
    SessionAuthenticator,
    STTProvider,
    Telemetry,
    TTSProvider,
    VADProvider,
)

from .app import create_websocket_app
from .backend import BackendWebSocketEndpoint, WebSocketCredentials
from .config import StandaloneConfig
from .lifecycle import ProcessLifecycle
from .media import MediaWebSocketCredentials, MediaWebSocketEndpoint
from .operations import MetricsExporter, OperationalHttpAdapter
from .supervisor import ProcessInitializer, ProcessResource, StandaloneSupervisor
from .uvicorn import UvicornListener


@dataclass(frozen=True, slots=True)
class StandaloneDependencies:
    vad_provider: VADProvider
    stt_provider: STTProvider
    tts_provider: TTSProvider
    ledger_store: LedgerStore
    event_journal: EventJournal
    clock: Clock
    identifiers: IdentifierSource
    attachment_authorizer: BackendAttachmentAuthorizer
    media_authenticator: SessionAuthenticator[MediaWebSocketCredentials]
    backend_authenticator: BackendAuthenticator[WebSocketCredentials]
    backend_capabilities: CapabilityMap
    telemetry: Telemetry
    persistence_admission: PersistenceAdmission | None = None


@dataclass(frozen=True, slots=True)
class StandaloneProcess:
    app: Starlette
    lifecycle: ProcessLifecycle
    registry: SessionRegistry
    supervisor: StandaloneSupervisor

    async def run(self) -> None:
        await self.supervisor.run_with_signals()


def create_standalone_process(
    config: StandaloneConfig,
    dependencies: StandaloneDependencies,
    *,
    operational_http: bool = False,
    metrics_exporter: MetricsExporter | None = None,
    resources: Sequence[ProcessResource] = (),
) -> StandaloneProcess:
    runtime_config = config.runtime_config()
    lifecycle = ProcessLifecycle(dependencies.telemetry)
    registry = SessionRegistry(
        config.registry_config(),
        SessionRegistryDependencies(
            vad_provider=dependencies.vad_provider,
            stt_provider=dependencies.stt_provider,
            tts_provider=dependencies.tts_provider,
            ledger_store=dependencies.ledger_store,
            event_journal=dependencies.event_journal,
            clock=dependencies.clock,
            identifiers=dependencies.identifiers,
            attachment_authorizer=dependencies.attachment_authorizer,
            telemetry=dependencies.telemetry,
            persistence_admission=dependencies.persistence_admission,
        ),
    )
    backend = BackendWebSocketEndpoint(
        registry,
        dependencies.backend_authenticator,
        dependencies.backend_capabilities,
        dependencies.identifiers,
        config=config.backend_websocket_config(),
        routing_scope_selector=lambda authentication, credentials: _select_routing_scope(
            authentication.routing_scopes,
            config.routing_scope,
        ),
        telemetry=dependencies.telemetry,
    )
    media = MediaWebSocketEndpoint(
        registry,
        dependencies.media_authenticator,
        lambda request: runtime_config,
        dependencies.identifiers,
        config=config.media_websocket_config(),
        clock=dependencies.clock,
        telemetry=dependencies.telemetry,
    )
    operational = (
        OperationalHttpAdapter(lifecycle, metrics_exporter)
        if operational_http or metrics_exporter is not None
        else None
    )
    app = create_websocket_app(
        backend=backend,
        media=media,
        operational=operational,
        accepting_sessions=lambda: lifecycle.is_ready,
    )
    listener = UvicornListener(
        app,
        config.listener_host,
        config.listener_port,
        max(
            config.backend_max_text_message_bytes,
            config.media_max_text_message_bytes,
            config.media_max_binary_frame_bytes,
        ),
    )
    supervisor = StandaloneSupervisor(
        lifecycle,
        registry,
        (listener,),
        dependencies.clock,
        config.process_shutdown_timeout_ms,
        dependencies.telemetry,
        initializers=tuple(
            provider
            for provider in (
                dependencies.vad_provider,
                dependencies.stt_provider,
                dependencies.tts_provider,
            )
            if isinstance(provider, ProcessInitializer)
        )
        + tuple(resources),
        event_loop_interval_ms=None if dependencies.telemetry is NO_OP_TELEMETRY else 1_000,
    )
    return StandaloneProcess(app, lifecycle, registry, supervisor)


def _select_routing_scope(
    authorized: frozenset[RoutingScopeId],
    configured: RoutingScopeId,
) -> RoutingScopeId:
    if configured not in authorized:
        raise AuthenticationRejected(
            ErrorCode.PERMISSION_DENIED,
            "backend is not authorized for the configured routing scope",
        )
    return configured


__all__ = (
    "StandaloneDependencies",
    "StandaloneProcess",
    "create_standalone_process",
)
