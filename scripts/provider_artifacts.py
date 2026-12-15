import argparse
from pathlib import Path

from voicepatch.artifacts import ArtifactStore, load_artifact_manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("manifest", type=Path)

    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("manifest", type=Path)
    verify_parser.add_argument("--cache-dir", required=True, type=Path)

    fetch_parser = subparsers.add_parser("fetch")
    fetch_parser.add_argument("manifest", type=Path)
    fetch_parser.add_argument("--cache-dir", required=True, type=Path)
    fetch_parser.add_argument("--timeout-seconds", type=float, default=30.0)

    arguments = parser.parse_args()
    manifest = load_artifact_manifest(arguments.manifest)

    if arguments.command == "validate":
        print(f"validated {manifest.provider}: {len(manifest.artifacts)} artifact(s)")
        return 0

    store = ArtifactStore(arguments.cache_dir)
    if arguments.command == "verify":
        resolved = store.require(manifest)
    else:
        resolved = store.fetch(manifest, timeout_seconds=arguments.timeout_seconds)

    for artifact in resolved:
        print(f"{artifact.descriptor.artifact_id}: {artifact.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
