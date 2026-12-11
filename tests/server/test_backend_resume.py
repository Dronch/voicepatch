import pytest

from voicepatch.server.backend_resume import (
    GatewayReplayBuffer,
    ReplayOverflow,
    ReplaySequenceUnavailable,
    ResumeTokenManager,
)


def test_replay_buffer_retains_only_unacknowledged_messages() -> None:
    replay = GatewayReplayBuffer(2)
    first = {"sequence": 1}
    second = {"sequence": 2}
    replay.append(1, first)
    replay.append(2, second)

    replay.acknowledge(1)

    assert replay.messages_after(1) == (second,)
    with pytest.raises(ReplaySequenceUnavailable):
        replay.messages_after(0)


def test_replay_buffer_rejects_unacknowledged_overflow() -> None:
    replay = GatewayReplayBuffer(1)
    replay.append(1, {"sequence": 1})

    with pytest.raises(ReplayOverflow):
        replay.append(2, {"sequence": 2})


def test_resume_token_rejects_tampering() -> None:
    tokens = ResumeTokenManager(b"s" * 32)
    token = tokens.issue()
    index = len(token) // 2
    replacement = "A" if token[index] != "A" else "B"

    valid = tokens.verify(token)
    tampered = tokens.verify(token[:index] + replacement + token[index + 1 :])

    assert valid
    assert not tampered
