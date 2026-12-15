import hashlib
import os
import tempfile
import urllib.request
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, cast

from .manifest import ArtifactDescriptor, ProviderArtifactManifest

DOWNLOAD_CHUNK_BYTES = 1_048_576
DEFAULT_TIMEOUT_SECONDS = 30.0
DownloadOpener = Callable[[str, float], AbstractContextManager[BinaryIO]]


class ArtifactUnavailableError(RuntimeError):
    pass


class ArtifactIntegrityError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ResolvedArtifact:
    descriptor: ArtifactDescriptor
    path: Path


class ArtifactStore:
    def __init__(self, cache_directory: Path) -> None:
        self._cache_directory = cache_directory

    def require(self, manifest: ProviderArtifactManifest) -> tuple[ResolvedArtifact, ...]:
        resolved: list[ResolvedArtifact] = []
        for descriptor in manifest.artifacts:
            path = self._artifact_path(descriptor)
            if not path.is_file():
                raise ArtifactUnavailableError(
                    f"artifact {descriptor.artifact_id!r} is not available in the cache"
                )
            self._verify(path, descriptor)
            resolved.append(ResolvedArtifact(descriptor=descriptor, path=path))
        return tuple(resolved)

    def fetch(
        self,
        manifest: ProviderArtifactManifest,
        *,
        opener: DownloadOpener | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> tuple[ResolvedArtifact, ...]:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        selected_opener = opener or _open_download
        for descriptor in manifest.artifacts:
            path = self._artifact_path(descriptor)
            if path.is_file():
                try:
                    self._verify(path, descriptor)
                    continue
                except ArtifactIntegrityError:
                    pass
            self._download(descriptor, path, selected_opener, timeout_seconds)
        return self.require(manifest)

    def _artifact_path(self, descriptor: ArtifactDescriptor) -> Path:
        return (
            self._cache_directory
            / "sha256"
            / descriptor.sha256[:2]
            / descriptor.sha256
            / descriptor.filename
        )

    def _download(
        self,
        descriptor: ArtifactDescriptor,
        destination: Path,
        opener: DownloadOpener,
        timeout_seconds: float,
    ) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
                temporary_path = Path(temporary.name)
                digest = hashlib.sha256()
                downloaded_bytes = 0
                with opener(str(descriptor.source_url), timeout_seconds) as response:
                    while chunk := response.read(DOWNLOAD_CHUNK_BYTES):
                        downloaded_bytes += len(chunk)
                        if downloaded_bytes > descriptor.size_bytes:
                            raise ArtifactIntegrityError(
                                f"artifact {descriptor.artifact_id!r} exceeds its declared size"
                            )
                        digest.update(chunk)
                        temporary.write(chunk)
                self._validate_integrity(descriptor, downloaded_bytes, digest.hexdigest())
            os.replace(temporary_path, destination)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def _verify(self, path: Path, descriptor: ArtifactDescriptor) -> None:
        digest = hashlib.sha256()
        size_bytes = 0
        with path.open("rb") as artifact_file:
            while chunk := artifact_file.read(DOWNLOAD_CHUNK_BYTES):
                size_bytes += len(chunk)
                if size_bytes > descriptor.size_bytes:
                    raise ArtifactIntegrityError(
                        f"artifact {descriptor.artifact_id!r} exceeds its declared size"
                    )
                digest.update(chunk)
        self._validate_integrity(descriptor, size_bytes, digest.hexdigest())

    @staticmethod
    def _validate_integrity(
        descriptor: ArtifactDescriptor,
        size_bytes: int,
        sha256: str,
    ) -> None:
        if size_bytes != descriptor.size_bytes:
            raise ArtifactIntegrityError(
                f"artifact {descriptor.artifact_id!r} size does not match the manifest"
            )
        if sha256 != descriptor.sha256:
            raise ArtifactIntegrityError(
                f"artifact {descriptor.artifact_id!r} checksum does not match the manifest"
            )


def _open_download(url: str, timeout_seconds: float) -> AbstractContextManager[BinaryIO]:
    request = urllib.request.Request(url, headers={"User-Agent": "voicepatch-artifacts/1"})
    return cast(
        AbstractContextManager[BinaryIO],
        urllib.request.urlopen(request, timeout=timeout_seconds),
    )


__all__ = (
    "ArtifactIntegrityError",
    "ArtifactStore",
    "ArtifactUnavailableError",
    "ResolvedArtifact",
)
