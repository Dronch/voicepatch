from collections.abc import AsyncIterator

from voicepatch.contracts import (
    BackendCommand,
    BackendEvent,
    CapabilityMap,
    CommandResult,
    NegotiatedCapabilities,
    SessionContext,
)

from .scenarios import AsyncOperationScenario, AsyncStreamScenario, ensure_open, run_scenario


class FakeBackendSession:
    def __init__(
        self,
        commands: AsyncStreamScenario[BackendCommand],
        *,
        send: AsyncOperationScenario | None = None,
        close: AsyncOperationScenario | None = None,
    ) -> None:
        self._commands = commands
        self._send_scenario = send
        self._close_scenario = close
        self.sent_events: list[BackendEvent] = []
        self.sent_results: list[CommandResult] = []
        self.close_count = 0
        self.closed = False

    async def send_event(self, event: BackendEvent) -> None:
        ensure_open(self.closed, "backend session")
        await run_scenario(self._send_scenario)
        self.sent_events.append(event)

    async def send_result(self, result: CommandResult) -> None:
        ensure_open(self.closed, "backend session")
        await run_scenario(self._send_scenario)
        self.sent_results.append(result)

    def commands(self) -> AsyncIterator[BackendCommand]:
        return self._iterate_commands()

    async def aclose(self) -> None:
        self.close_count += 1
        if self.closed:
            return
        await run_scenario(self._close_scenario)
        self.closed = True

    async def _iterate_commands(self) -> AsyncIterator[BackendCommand]:
        ensure_open(self.closed, "backend session")
        async for command in self._commands.iterate():
            ensure_open(self.closed, "backend session")
            yield command


class FakeBackendProvider:
    def __init__(
        self,
        commands: AsyncStreamScenario[BackendCommand] | None = None,
        *,
        capabilities: CapabilityMap | None = None,
        open_session: AsyncOperationScenario | None = None,
        send: AsyncOperationScenario | None = None,
        close_session: AsyncOperationScenario | None = None,
    ) -> None:
        self._commands = commands or AsyncStreamScenario()
        self._capabilities: CapabilityMap = dict(capabilities or {})
        self._open_scenario = open_session
        self._send_scenario = send
        self._close_scenario = close_session
        self.open_requests: list[tuple[SessionContext, NegotiatedCapabilities]] = []
        self.sessions: list[FakeBackendSession] = []
        self.close_count = 0
        self.closed = False

    @property
    def capabilities(self) -> CapabilityMap:
        return self._capabilities

    async def open_session(
        self,
        context: SessionContext,
        capabilities: NegotiatedCapabilities,
    ) -> FakeBackendSession:
        ensure_open(self.closed, "backend provider")
        self.open_requests.append((context, capabilities))
        await run_scenario(self._open_scenario)
        session = FakeBackendSession(
            self._commands,
            send=self._send_scenario,
            close=self._close_scenario,
        )
        self.sessions.append(session)
        return session

    async def aclose(self) -> None:
        self.close_count += 1
        self.closed = True


__all__ = ("FakeBackendProvider", "FakeBackendSession")
