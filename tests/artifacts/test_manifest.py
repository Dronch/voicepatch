import hashlib
from pathlib import Path

import pytest
from pydantic import ValidationError

from voicepatch.artifacts import ArtifactKind, ProviderArtifactManifest, load_artifact_manifest

FIXTURE_DIRECTORY = Path(__file__).parents[2] / "benchmarks" / "speech"


def test_fixture_manifest_describes_its_local_artifact() -> None:
    manifest = load_artifact_manifest(FIXTURE_DIRECTORY / "fixture-manifest.json")
    descriptor = manifest.artifacts[0]
    artifact = FIXTURE_DIRECTORY / descriptor.filename

    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()

    assert descriptor.size_bytes == artifact.stat().st_size
    assert descriptor.sha256 == digest


def test_manifest_rejects_missing_license_inventory() -> None:
    manifest = {
        "schema_version": 1,
        "provider": "test-provider",
        "artifacts": [
            {
                "artifact_id": "model",
                "kind": "weights",
                "source_url": "https://example.invalid/model.onnx",
                "revision": "7f83b1657ff1fc53b92dc18148a1d65dfa13514e",
                "sha256": "0" * 64,
                "size_bytes": 1,
                "filename": "model.onnx",
            }
        ],
    }

    with pytest.raises(ValidationError, match="licenses"):
        ProviderArtifactManifest.model_validate(manifest)


def test_stt_comparison_manifests_pin_reviewed_revisions() -> None:
    manifest_directory = FIXTURE_DIRECTORY / "manifests"

    tiny = load_artifact_manifest(manifest_directory / "faster-whisper-tiny.en.json")
    small = load_artifact_manifest(manifest_directory / "faster-whisper-small.en.json")
    fixture = load_artifact_manifest(manifest_directory / "librispeech-1089-134686-0001.json")

    assert {artifact.revision for artifact in tiny.artifacts} == {
        "0d3d19a32d3338f10357c0889762bd8d64bbdeba"
    }
    assert {artifact.revision for artifact in small.artifacts} == {
        "d1d751a5f8271d482d14ca55d9e2deeebbae577f"
    }
    assert fixture.artifacts[0].kind is ArtifactKind.FIXTURE
    assert fixture.artifacts[0].sha256 == (
        "6bc58a4efdf20daac252b6b1502632601a71efe0308f6757dc1eda34891a7e4f"
    )
