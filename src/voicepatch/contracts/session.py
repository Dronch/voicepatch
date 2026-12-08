from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from .identifiers import (
    ConnectionId,
    ConversationId,
    ExternalCallId,
    SessionId,
    SubjectId,
    TenantId,
)


class SessionPrincipal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: TenantId | None = None
    subject_id: SubjectId | None = None
    roles: frozenset[str] = Field(default_factory=frozenset)
    scopes: frozenset[str] = Field(default_factory=frozenset)
    authentication_method: str | None = None
    verified: bool = False

    @field_validator("roles", "scopes")
    @classmethod
    def validate_names(cls, value: frozenset[str]) -> frozenset[str]:
        if any(not item.strip() for item in value):
            raise ValueError("roles and scopes cannot contain blank values")
        return value

    @field_validator("authentication_method")
    @classmethod
    def validate_authentication_method(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("authentication_method cannot be blank")
        return value

    @model_validator(mode="after")
    def validate_verified_identity(self) -> Self:
        if self.verified and self.authentication_method is None:
            raise ValueError("verified identity requires an authentication method")
        return self


class SessionContext(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    session_id: SessionId
    conversation_id: ConversationId
    connection_id: ConnectionId
    external_call_id: ExternalCallId | None = None
    principal: SessionPrincipal = Field(default_factory=SessionPrincipal)
    transport_metadata: dict[str, JsonValue] = Field(default_factory=dict)


__all__ = ("SessionContext", "SessionPrincipal")
