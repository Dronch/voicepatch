import asyncio
import logging
import os
import time
from uuid import UUID, uuid4

from examples.local.speech import create_speech_providers

from voicepatch.adapters.auth import RoutingScopeAuthorizer
from voicepatch.adapters.persistence.postgres import (
    PersistenceMode,
    PostgresPersistence,
    PostgresPersistenceConfig,
)
from voicepatch.contracts import (
    BackendAuthentication,
    BackendPrincipal,
    RoutingScopeId,
    SessionAuthentication,
    SessionPrincipal,
)
from voicepatch.observability import NO_OP_TELEMETRY, NoOpTelemetry
from voicepatch.ports import StructuredLogRecord
from voicepatch.server import (
    StandaloneConfig,
    StandaloneDependencies,
    create_standalone_process,
)
from voicepatch.testing import InMemoryLedgerStore, NoOpEventJournal


class LocalClock:
    def monotonic_ns(self) -> int:
        return time.monotonic_ns()

    async def sleep_until_ns(self, deadline_ns: int) -> None:
        remaining_ns = deadline_ns - self.monotonic_ns()
        if remaining_ns > 0:
            await asyncio.sleep(remaining_ns / 1_000_000_000)


class LocalIdentifiers:
    def next_uuid(self) -> UUID:
        return uuid4()


class ComposeSessionAuthenticator:
    def __init__(self, routing_scope: RoutingScopeId) -> None:
        self._routing_scope = routing_scope

    async def authenticate_session(self, credentials: object) -> SessionAuthentication:
        del credentials
        return SessionAuthentication(
            principal=SessionPrincipal(),
            routing_scope=self._routing_scope,
        )


class ComposeBackendAuthenticator:
    def __init__(self, routing_scope: RoutingScopeId) -> None:
        self._routing_scope = routing_scope

    async def authenticate_backend(self, credentials: object) -> BackendAuthentication:
        del credentials
        return BackendAuthentication(
            principal=BackendPrincipal(),
            routing_scopes=frozenset({self._routing_scope}),
        )


class PersistenceLogTelemetry(NoOpTelemetry):
    def record_log(self, record: StructuredLogRecord) -> None:
        logging.getLogger(__name__).log(
            logging.getLevelNamesMapping()[record.level.value.upper()],
            "%s %s",
            record.event,
            dict(record.attributes),
        )


async def run() -> None:
    config = StandaloneConfig.from_env()
    routing_scope = config.routing_scope
    speech = create_speech_providers(os.environ)
    clock = LocalClock()
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    otlp = None
    if endpoint:
        from voicepatch.adapters.observability.otlp import OtlpTelemetry  # noqa: PLC0415

        otlp = OtlpTelemetry(endpoint, service_name=os.getenv("OTEL_SERVICE_NAME", "voicepatch"))
    dsn = os.getenv("VOICEPATCH_POSTGRES_DSN", "")
    default_mode = PersistenceMode.BEST_EFFORT if dsn else PersistenceMode.OFF
    mode = PersistenceMode(os.getenv("VOICEPATCH_PERSISTENCE_MODE", default_mode))
    persistence = (
        None
        if mode is PersistenceMode.OFF
        else PostgresPersistence(
            dsn,
            mode,
            clock,
            config=PostgresPersistenceConfig.from_env(os.environ),
            telemetry=otlp or PersistenceLogTelemetry(),
        )
    )
    process = create_standalone_process(
        config,
        StandaloneDependencies(
            vad_provider=speech.vad,
            stt_provider=speech.stt,
            tts_provider=speech.tts,
            ledger_store=persistence if persistence is not None else InMemoryLedgerStore(),
            event_journal=persistence if persistence is not None else NoOpEventJournal(),
            clock=clock,
            identifiers=LocalIdentifiers(),
            attachment_authorizer=RoutingScopeAuthorizer(),
            media_authenticator=ComposeSessionAuthenticator(routing_scope),
            backend_authenticator=ComposeBackendAuthenticator(routing_scope),
            backend_capabilities={"output.content.plain_text": True},
            telemetry=otlp or NO_OP_TELEMETRY,
            persistence_admission=persistence if mode is PersistenceMode.REQUIRED else None,
        ),
        operational_http=True,
        resources=tuple(resource for resource in (otlp, persistence) if resource is not None),
    )
    await process.run()


if __name__ == "__main__":
    asyncio.run(run())
