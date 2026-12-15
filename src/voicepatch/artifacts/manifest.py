import json
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

MAX_MANIFEST_BYTES = 1_048_576
MUTABLE_REVISIONS = frozenset({"head", "latest", "main", "master", "nightly", "stable"})


class ArtifactKind(StrEnum):
    RUNTIME = "runtime"
    WEIGHTS = "weights"
    VOICE = "voice"
    LEXICON = "lexicon"
    G2P = "g2p"
    FIXTURE = "fixture"


class PermissionStatus(StrEnum):
    ALLOWED = "allowed"
    PROHIBITED = "prohibited"
    UNKNOWN = "unknown"


class ArtifactLicense(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    spdx_expression: Annotated[str, Field(min_length=1, max_length=200)]
    source_url: HttpUrl
    redistribution: PermissionStatus
    commercial_use: PermissionStatus
    notice: Annotated[str | None, Field(max_length=2_000)] = None

    @model_validator(mode="after")
    def validate_source(self) -> Self:
        if self.source_url.scheme != "https":
            raise ValueError("license source_url must use HTTPS")
        if self.source_url.username or self.source_url.password:
            raise ValueError("license source_url must not contain credentials")
        if self.source_url.query or self.source_url.fragment:
            raise ValueError("license source_url must not contain a query or fragment")
        return self


class ArtifactDescriptor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    artifact_id: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$")]
    kind: ArtifactKind
    source_url: HttpUrl
    revision: Annotated[str, Field(min_length=1, max_length=200)]
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    size_bytes: Annotated[int, Field(gt=0)]
    filename: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,254}$")]
    licenses: Annotated[tuple[ArtifactLicense, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_immutable_source(self) -> Self:
        if self.revision.casefold() in MUTABLE_REVISIONS:
            raise ValueError("revision must identify an immutable artifact")
        if self.source_url.scheme != "https":
            raise ValueError("source_url must use HTTPS")
        if self.source_url.username or self.source_url.password:
            raise ValueError("source_url must not contain credentials")
        if self.source_url.query or self.source_url.fragment:
            raise ValueError("source_url must not contain a query or fragment")
        return self


class ProviderArtifactManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1]
    provider: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9._-]{0,127}$")]
    artifacts: Annotated[tuple[ArtifactDescriptor, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_unique_artifacts(self) -> Self:
        artifact_ids = [artifact.artifact_id for artifact in self.artifacts]
        if len(artifact_ids) != len(set(artifact_ids)):
            raise ValueError("artifact_id values must be unique")
        return self


def load_artifact_manifest(path: Path) -> ProviderArtifactManifest:
    manifest_bytes = path.read_bytes()
    if len(manifest_bytes) > MAX_MANIFEST_BYTES:
        raise ValueError(f"artifact manifest exceeds {MAX_MANIFEST_BYTES} bytes")
    manifest_data = json.loads(manifest_bytes)
    return ProviderArtifactManifest.model_validate(manifest_data)


__all__ = (
    "ArtifactDescriptor",
    "ArtifactKind",
    "ArtifactLicense",
    "PermissionStatus",
    "ProviderArtifactManifest",
    "load_artifact_manifest",
)
