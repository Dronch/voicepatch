import hashlib
from contextlib import AbstractContextManager
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import pytest

from voicepatch.artifacts import (
    ArtifactIntegrityError,
    ArtifactStore,
    ArtifactUnavailableError,
    ProviderArtifactManifest,
)


def _manifest(content: bytes) -> ProviderArtifactManifest:
    return ProviderArtifactManifest.model_validate(
        {
            "schema_version": 1,
            "provider": "test-provider",
            "artifacts": [
                {
                    "artifact_id": "model",
                    "kind": "weights",
                    "source_url": "https://example.invalid/model.onnx",
                    "revision": "7f83b1657ff1fc53b92dc18148a1d65dfa13514e",
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "size_bytes": len(content),
                    "filename": "model.onnx",
                    "licenses": [
                        {
                            "spdx_expression": "Apache-2.0",
                            "source_url": "https://www.apache.org/licenses/LICENSE-2.0",
                            "redistribution": "allowed",
                            "commercial_use": "allowed",
                        }
                    ],
                }
            ],
        }
    )


def test_store_requires_every_manifest_artifact(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)

    with pytest.raises(ArtifactUnavailableError, match="model"):
        store.require(_manifest(b"model"))


def test_store_fetches_and_verifies_content_addressed_artifact(tmp_path: Path) -> None:
    content = b"model"
    manifest = _manifest(content)
    requested: list[tuple[str, float]] = []

    def open_download(url: str, timeout_seconds: float) -> AbstractContextManager[BinaryIO]:
        requested.append((url, timeout_seconds))
        return BytesIO(content)

    resolved = ArtifactStore(tmp_path).fetch(manifest, opener=open_download)

    assert requested == [("https://example.invalid/model.onnx", 30.0)]
    assert resolved[0].path.read_bytes() == content
    assert manifest.artifacts[0].sha256 in resolved[0].path.parts


@pytest.mark.parametrize(
    ("downloaded", "error"),
    [
        (b"wrong", "checksum"),
        (b"model-plus-unexpected-data", "declared size"),
    ],
)
def test_store_rejects_invalid_download(
    tmp_path: Path,
    downloaded: bytes,
    error: str,
) -> None:
    manifest = _manifest(b"model")

    def open_download(_url: str, _timeout_seconds: float) -> AbstractContextManager[BinaryIO]:
        return BytesIO(downloaded)

    with pytest.raises(ArtifactIntegrityError, match=error):
        ArtifactStore(tmp_path).fetch(manifest, opener=open_download)

    assert not list(tmp_path.rglob("model.onnx"))
