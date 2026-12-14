import asyncio
import os
import time
from uuid import UUID, uuid4

from providers import EnergyVADProvider, ScriptedSTTProvider, ToneTTSProvider

from voicepatch.adapters.auth import RoutingScopeAuthorizer
from voicepatch.contracts import (
    BackendAuthentication,
    BackendPrincipal,
    RoutingScopeId,
    SessionAuthentication,
    SessionPrincipal,
)
from voicepatch.observability import NO_OP_TELEMETRY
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


def _positive_int(name: str, default: int) -> int:
    value = int(os.environ.get(name, default))
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


async def run() -> None:
    config = StandaloneConfig.from_env()
    routing_scope = config.routing_scope
    amplitude_threshold = _positive_int("VOICEPATCH_LOCAL_VAD_AMPLITUDE", 350)
    process = create_standalone_process(
        config,
        StandaloneDependencies(
            vad_provider=EnergyVADProvider(amplitude_threshold),
            stt_provider=ScriptedSTTProvider(
                os.environ.get("VOICEPATCH_LOCAL_TRANSCRIPT", "Hello from local speech"),
                amplitude_threshold,
                _positive_int("VOICEPATCH_LOCAL_STT_SILENCE_MS", 300),
            ),
            tts_provider=ToneTTSProvider(_positive_int("VOICEPATCH_LOCAL_TONE_DURATION_MS", 1_800)),
            ledger_store=InMemoryLedgerStore(),
            event_journal=NoOpEventJournal(),
            clock=LocalClock(),
            identifiers=LocalIdentifiers(),
            attachment_authorizer=RoutingScopeAuthorizer(),
            media_authenticator=ComposeSessionAuthenticator(routing_scope),
            backend_authenticator=ComposeBackendAuthenticator(routing_scope),
            backend_capabilities={"output.content.plain_text": True},
            telemetry=NO_OP_TELEMETRY,
        ),
        operational_http=True,
    )
    await process.run()


if __name__ == "__main__":
    asyncio.run(run())
