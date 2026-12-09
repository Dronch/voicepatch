from collections import OrderedDict
from dataclasses import dataclass

from voicepatch.contracts import (
    BackendCommand,
    CommandResult,
    CommandStatus,
    ErrorCode,
    ErrorId,
    ErrorInfo,
    ErrorScope,
    MessageId,
)
from voicepatch.ports import Clock, IdentifierSource

from .reducer import ReducerEffect, reduce_session
from .state import SessionState


@dataclass(frozen=True, slots=True)
class CommandResolution:
    state: SessionState
    result: CommandResult
    effects: tuple[ReducerEffect, ...] = ()
    duplicate: bool = False


@dataclass(frozen=True, slots=True)
class _CachedCommand:
    command: BackendCommand
    result: CommandResult


class CommandProcessor:
    def __init__(
        self,
        capacity: int,
        clock: Clock,
        identifiers: IdentifierSource,
    ) -> None:
        if capacity <= 0:
            raise ValueError("command result cache capacity must be positive")
        self._capacity = capacity
        self._clock = clock
        self._identifiers = identifiers
        self._cache: OrderedDict[MessageId, _CachedCommand] = OrderedDict()

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    def process(self, state: SessionState, command: BackendCommand) -> CommandResolution:
        cached = self._cache.get(command.message_id)
        if cached is not None:
            if cached.command == command:
                return CommandResolution(state, cached.result, duplicate=True)
            return CommandResolution(
                state,
                self._rejected_result(
                    command,
                    ErrorCode.CONFLICT,
                    ErrorScope.MESSAGE,
                    "message ID was already used by another command",
                ),
            )

        reduced = reduce_session(state, command)
        if reduced.rejection is None:
            result = CommandResult(
                message_id=command.message_id,
                session_id=command.session_id,
                resolved_at_ns=self._clock.monotonic_ns(),
                status=CommandStatus.ACCEPTED,
            )
            resolution = CommandResolution(reduced.state, result, reduced.effects)
        else:
            result = self._rejected_result(
                command,
                reduced.rejection.code,
                reduced.rejection.scope,
                reduced.rejection.message,
            )
            resolution = CommandResolution(state, result)
        self._remember(command, result)
        return resolution

    def _rejected_result(
        self,
        command: BackendCommand,
        code: ErrorCode,
        scope: ErrorScope,
        message: str,
    ) -> CommandResult:
        return CommandResult(
            message_id=command.message_id,
            session_id=command.session_id,
            resolved_at_ns=self._clock.monotonic_ns(),
            status=CommandStatus.REJECTED,
            error=ErrorInfo(
                error_id=ErrorId(self._identifiers.next_uuid()),
                code=code,
                message=message,
                scope=scope,
                retryable=code is ErrorCode.UNAVAILABLE,
            ),
        )

    def _remember(self, command: BackendCommand, result: CommandResult) -> None:
        self._cache[command.message_id] = _CachedCommand(command, result)
        if len(self._cache) > self._capacity:
            self._cache.popitem(last=False)


__all__ = ("CommandProcessor", "CommandResolution")
