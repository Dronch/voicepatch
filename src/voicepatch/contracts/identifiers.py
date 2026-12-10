from typing import NewType
from uuid import UUID

SessionId = NewType("SessionId", UUID)
ConversationId = NewType("ConversationId", UUID)
ConnectionId = NewType("ConnectionId", UUID)
UtteranceId = NewType("UtteranceId", UUID)
TurnId = NewType("TurnId", UUID)
GenerationId = NewType("GenerationId", UUID)
SegmentId = NewType("SegmentId", UUID)
EventId = NewType("EventId", UUID)
MessageId = NewType("MessageId", UUID)
WireMessageId = NewType("WireMessageId", UUID)
ErrorId = NewType("ErrorId", UUID)

ExternalCallId = NewType("ExternalCallId", str)
RoutingScopeId = NewType("RoutingScopeId", str)
TenantId = NewType("TenantId", str)
SubjectId = NewType("SubjectId", str)

__all__ = (
    "ConnectionId",
    "ConversationId",
    "ErrorId",
    "EventId",
    "ExternalCallId",
    "GenerationId",
    "MessageId",
    "RoutingScopeId",
    "SegmentId",
    "SessionId",
    "SubjectId",
    "TenantId",
    "TurnId",
    "UtteranceId",
    "WireMessageId",
)
