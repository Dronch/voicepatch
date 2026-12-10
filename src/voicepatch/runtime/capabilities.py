import json
from collections.abc import Collection, Mapping

from voicepatch.contracts import (
    MANDATORY_BACKEND_EVENT_TYPES,
    BackendSubscription,
    CapabilityMap,
    CapabilityRequest,
    CapabilityValue,
    NegotiatedCapabilities,
)

PARTIAL_TRANSCRIPT_CAPABILITY = "events.user.transcript.partial"


class CapabilityNegotiationError(ValueError):
    def __init__(self, unsupported: Collection[str]) -> None:
        self.unsupported = tuple(sorted(unsupported))
        super().__init__(f"unsupported required capabilities: {', '.join(self.unsupported)}")


def negotiate_capabilities(
    request: CapabilityRequest,
    offered: CapabilityMap,
) -> NegotiatedCapabilities:
    unsupported = {
        name
        for name, requested_value in request.required.items()
        if name not in offered or not _json_values_equal(requested_value, offered[name])
    }
    if unsupported:
        raise CapabilityNegotiationError(unsupported)

    effective: dict[str, CapabilityValue] = {name: offered[name] for name in request.required}
    unavailable_preferred: set[str] = set()
    for name, requested_value in request.preferred.items():
        if name in offered and _json_values_equal(requested_value, offered[name]):
            effective[name] = offered[name]
        else:
            unavailable_preferred.add(name)
    return NegotiatedCapabilities(
        effective=effective,
        unavailable_preferred=frozenset(unavailable_preferred),
    )


def negotiate_subscriptions(
    requested: Collection[BackendSubscription],
    capabilities: NegotiatedCapabilities,
) -> frozenset[BackendSubscription]:
    accepted = set(requested)
    if not _capability_enabled(capabilities.effective, PARTIAL_TRANSCRIPT_CAPABILITY):
        accepted.discard(BackendSubscription.USER_TRANSCRIPT_PARTIAL)
    return frozenset(accepted)


def should_emit_backend_event(
    event_type: str,
    subscriptions: Collection[BackendSubscription],
) -> bool:
    if event_type in MANDATORY_BACKEND_EVENT_TYPES:
        return True
    try:
        subscription = BackendSubscription(event_type)
    except ValueError:
        return False
    return subscription in subscriptions


def _capability_enabled(capabilities: Mapping[str, CapabilityValue], name: str) -> bool:
    return name in capabilities and _json_values_equal(capabilities[name], True)


def _json_values_equal(left: CapabilityValue, right: CapabilityValue) -> bool:
    return _canonical_json(left) == _canonical_json(right)


def _canonical_json(value: CapabilityValue) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


__all__ = (
    "PARTIAL_TRANSCRIPT_CAPABILITY",
    "CapabilityNegotiationError",
    "negotiate_capabilities",
    "negotiate_subscriptions",
    "should_emit_backend_event",
)
