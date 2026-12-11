import base64
import hashlib
import hmac
import secrets
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any


class ReplayError(RuntimeError):
    pass


class ReplayOverflow(ReplayError):
    pass


class ReplaySequenceUnavailable(ReplayError):
    pass


class GatewayReplayBuffer:
    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._messages: OrderedDict[int, Mapping[str, Any]] = OrderedDict()
        self._last_sent_sequence = 0
        self._acknowledged_sequence = 0

    def __len__(self) -> int:
        return len(self._messages)

    def append(self, sequence: int, message: Mapping[str, Any]) -> None:
        if sequence != self._last_sent_sequence + 1:
            raise ValueError("gateway replay sequence must be contiguous")
        if len(self._messages) >= self._capacity:
            raise ReplayOverflow("gateway replay window is full")
        self._messages[sequence] = message
        self._last_sent_sequence = sequence

    def acknowledge(self, sequence: int) -> int:
        if sequence < self._acknowledged_sequence:
            raise ReplaySequenceUnavailable("gateway acknowledgement moved backwards")
        if sequence > self._last_sent_sequence:
            raise ReplaySequenceUnavailable("gateway acknowledgement exceeds sent sequence")
        self._acknowledged_sequence = sequence
        removed = 0
        while self._messages and next(iter(self._messages)) <= sequence:
            self._messages.popitem(last=False)
            removed += 1
        return removed

    def messages_after(self, sequence: int) -> tuple[Mapping[str, Any], ...]:
        if sequence < self._acknowledged_sequence:
            raise ReplaySequenceUnavailable("gateway sequence predates acknowledged messages")
        if sequence > self._last_sent_sequence:
            raise ReplaySequenceUnavailable("gateway sequence exceeds sent messages")
        if self._messages and sequence < next(iter(self._messages)) - 1:
            raise ReplaySequenceUnavailable("gateway sequence is outside the replay window")
        return tuple(message for item, message in self._messages.items() if item > sequence)


class ResumeTokenManager:
    def __init__(self, signing_key: bytes | None = None) -> None:
        self._signing_key = signing_key or secrets.token_bytes(32)

    def issue(self) -> str:
        nonce = secrets.token_bytes(32)
        signature = hmac.digest(self._signing_key, nonce, hashlib.sha256)
        return base64.urlsafe_b64encode(nonce + signature).rstrip(b"=").decode("ascii")

    def verify(self, token: str) -> bool:
        try:
            encoded = token.encode("ascii")
            raw = base64.urlsafe_b64decode(encoded + b"=" * (-len(encoded) % 4))
        except (UnicodeEncodeError, ValueError):
            return False
        if len(raw) != 64:
            return False
        nonce, signature = raw[:32], raw[32:]
        expected = hmac.digest(self._signing_key, nonce, hashlib.sha256)
        return hmac.compare_digest(signature, expected)


__all__ = (
    "GatewayReplayBuffer",
    "ReplayOverflow",
    "ReplaySequenceUnavailable",
    "ResumeTokenManager",
)
