from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .identifiers import RoutingScopeId, SessionId, SubjectId, TenantId
from .session import SessionPrincipal


class BackendPrincipal(BaseModel):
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


class SessionAuthentication(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    principal: SessionPrincipal
    routing_scope: RoutingScopeId

    @field_validator("routing_scope")
    @classmethod
    def validate_routing_scope(cls, value: RoutingScopeId) -> RoutingScopeId:
        if not value.strip():
            raise ValueError("routing scope cannot be blank")
        return value


class BackendAuthentication(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    principal: BackendPrincipal
    routing_scopes: frozenset[RoutingScopeId]

    @field_validator("routing_scopes")
    @classmethod
    def validate_routing_scopes(
        cls,
        value: frozenset[RoutingScopeId],
    ) -> frozenset[RoutingScopeId]:
        if not value:
            raise ValueError("backend requires at least one routing scope")
        if any(not scope.strip() for scope in value):
            raise ValueError("routing scopes cannot contain blank values")
        return value


class BackendAttachmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    session_id: SessionId
    routing_scope: RoutingScopeId
    session_principal: SessionPrincipal

    @field_validator("routing_scope")
    @classmethod
    def validate_routing_scope(cls, value: RoutingScopeId) -> RoutingScopeId:
        if not value.strip():
            raise ValueError("routing scope cannot be blank")
        return value


__all__ = (
    "BackendAttachmentRequest",
    "BackendAuthentication",
    "BackendPrincipal",
    "SessionAuthentication",
)
