from collections.abc import Mapping
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

type CapabilityValue = JsonValue
type CapabilityMap = Mapping[str, CapabilityValue]


class CapabilityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    required: CapabilityMap = Field(default_factory=dict)
    preferred: CapabilityMap = Field(default_factory=dict)

    @field_validator("required", "preferred")
    @classmethod
    def validate_names(
        cls,
        value: Mapping[str, JsonValue],
    ) -> Mapping[str, JsonValue]:
        if any(not name.strip() for name in value):
            raise ValueError("capability names cannot be blank")
        return value

    @model_validator(mode="after")
    def validate_disjoint_sets(self) -> Self:
        overlap = self.required.keys() & self.preferred.keys()
        if overlap:
            names = ", ".join(sorted(overlap))
            raise ValueError(
                f"capabilities cannot be both required and preferred: {names}"
            )
        return self


class NegotiatedCapabilities(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    effective: CapabilityMap = Field(default_factory=dict)
    unavailable_preferred: frozenset[str] = Field(default_factory=frozenset)

    @field_validator("effective")
    @classmethod
    def validate_effective_names(
        cls,
        value: Mapping[str, JsonValue],
    ) -> Mapping[str, JsonValue]:
        if any(not name.strip() for name in value):
            raise ValueError("capability names cannot be blank")
        return value

    @field_validator("unavailable_preferred")
    @classmethod
    def validate_unavailable_names(cls, value: frozenset[str]) -> frozenset[str]:
        if any(not name.strip() for name in value):
            raise ValueError("capability names cannot be blank")
        return value


__all__ = (
    "CapabilityMap",
    "CapabilityRequest",
    "CapabilityValue",
    "NegotiatedCapabilities",
)
