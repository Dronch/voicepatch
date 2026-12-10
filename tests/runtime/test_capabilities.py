import pytest

from voicepatch import (
    PARTIAL_TRANSCRIPT_CAPABILITY,
    CapabilityNegotiationError,
    negotiate_capabilities,
    negotiate_subscriptions,
)
from voicepatch.contracts import BackendSubscription, CapabilityRequest, NegotiatedCapabilities
from voicepatch.runtime.capabilities import should_emit_backend_event


def test_required_capabilities_use_exact_json_equality() -> None:
    request = CapabilityRequest(
        required={
            "output.content.plain_text": True,
            "output.profile": {"formats": ["plain_text"]},
        }
    )

    negotiated = negotiate_capabilities(
        request,
        {
            "output.content.plain_text": True,
            "output.profile": {"formats": ["plain_text"]},
        },
    )

    assert negotiated.effective == request.required
    assert negotiated.unavailable_preferred == frozenset()


def test_missing_or_mismatched_required_capability_is_rejected() -> None:
    request = CapabilityRequest(
        required={
            "missing": True,
            "type_mismatch": True,
            "value_mismatch": "plain_text",
        }
    )

    with pytest.raises(CapabilityNegotiationError) as raised:
        negotiate_capabilities(
            request,
            {
                "type_mismatch": 1,
                "value_mismatch": "ssml",
            },
        )

    assert raised.value.unsupported == ("missing", "type_mismatch", "value_mismatch")


def test_preferred_capabilities_report_downgrade() -> None:
    request = CapabilityRequest(
        preferred={
            PARTIAL_TRANSCRIPT_CAPABILITY: True,
            "output.content.ssml": True,
        }
    )

    negotiated = negotiate_capabilities(
        request,
        {
            PARTIAL_TRANSCRIPT_CAPABILITY: True,
            "output.content.ssml": False,
        },
    )

    assert negotiated.effective == {PARTIAL_TRANSCRIPT_CAPABILITY: True}
    assert negotiated.unavailable_preferred == frozenset({"output.content.ssml"})


def test_partial_subscription_requires_negotiated_capability() -> None:
    requested = {
        BackendSubscription.USER_SPEECH_STARTED,
        BackendSubscription.USER_TRANSCRIPT_PARTIAL,
    }

    without_partial = negotiate_subscriptions(requested, NegotiatedCapabilities())
    with_partial = negotiate_subscriptions(
        requested,
        NegotiatedCapabilities(effective={PARTIAL_TRANSCRIPT_CAPABILITY: True}),
    )

    assert without_partial == frozenset({BackendSubscription.USER_SPEECH_STARTED})
    assert with_partial == frozenset(requested)


@pytest.mark.parametrize(
    "event_type",
    [
        "session.started",
        "session.closed",
        "user.utterance.committed",
        "generation.outcome",
        "playback.outcome",
    ],
)
def test_mandatory_event_cannot_be_disabled(event_type: str) -> None:
    assert should_emit_backend_event(event_type, ())


@pytest.mark.parametrize("subscription", list(BackendSubscription))
def test_optional_event_requires_subscription(subscription: BackendSubscription) -> None:
    without_subscription = should_emit_backend_event(subscription, ())
    with_subscription = should_emit_backend_event(subscription, (subscription,))

    assert not without_subscription
    assert with_subscription
