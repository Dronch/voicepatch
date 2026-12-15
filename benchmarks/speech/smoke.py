import asyncio
import hashlib
from pathlib import Path

from benchmarks.speech import BenchmarkMode, run_benchmark
from voicepatch.artifacts import load_artifact_manifest


async def _operation() -> None:
    return None


async def main() -> None:
    manifest_path = Path(__file__).with_name("fixture-manifest.json")
    manifest = load_artifact_manifest(manifest_path)
    descriptor = manifest.artifacts[0]
    artifact_path = manifest_path.with_name(descriptor.filename)
    if hashlib.sha256(artifact_path.read_bytes()).hexdigest() != descriptor.sha256:
        raise RuntimeError("benchmark fixture does not match its artifact manifest")
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    reports = (
        await run_benchmark(
            "harness-smoke",
            _operation,
            mode=BenchmarkMode.COLD,
            iterations=1,
            artifact_manifest_sha256=manifest_sha256,
            package_names=("voicepatch",),
        ),
        await run_benchmark(
            "harness-smoke",
            _operation,
            mode=BenchmarkMode.WARM,
            iterations=5,
            warmup_iterations=1,
            artifact_manifest_sha256=manifest_sha256,
            package_names=("voicepatch",),
        ),
    )
    print("[", ",\n".join(report.to_json() for report in reports), "]")


if __name__ == "__main__":
    asyncio.run(main())
