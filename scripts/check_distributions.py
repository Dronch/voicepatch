import argparse
import tarfile
import tomllib
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from email.message import Message
from email.parser import BytesParser
from email.policy import compat32
from pathlib import Path
from typing import cast

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
LICENSE_PATH = REPOSITORY_ROOT / "LICENSE"


@dataclass(frozen=True, slots=True)
class ExpectedMetadata:
    name: str
    version: str
    summary: str
    requires_python: str
    license_expression: str
    classifiers: frozenset[str]
    project_urls: dict[str, str]


@dataclass(frozen=True, slots=True)
class DistributionContents:
    metadata: bytes
    license: bytes
    members: tuple[str, ...]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("distributions", nargs="+", type=Path)
    arguments = parser.parse_args()

    expected = _load_expected_metadata()
    failures: list[str] = []
    distribution_kinds: set[str] = set()

    for path in arguments.distributions:
        try:
            contents, distribution_kind = _read_distribution(path)
            distribution_kinds.add(distribution_kind)
            failures.extend(_validate_distribution(path, contents, expected))
        except (OSError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
            failures.append(f"{path}: {error}")

    for required_kind in ("sdist", "wheel"):
        if required_kind not in distribution_kinds:
            failures.append(f"missing {required_kind} distribution")

    if failures:
        print("Distribution validation failed:")
        for failure in failures:
            print(f"- {failure}")
        return 1
    return 0


def _load_expected_metadata() -> ExpectedMetadata:
    configuration = cast(
        dict[str, object],
        tomllib.loads((REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")),
    )
    project = cast(dict[str, object], configuration["project"])
    return ExpectedMetadata(
        name=_required_string(project, "name"),
        version=_required_string(project, "version"),
        summary=_required_string(project, "description"),
        requires_python=_required_string(project, "requires-python"),
        license_expression=_required_string(project, "license"),
        classifiers=frozenset(_required_string_list(project, "classifiers")),
        project_urls=_required_string_mapping(project, "urls"),
    )


def _required_string(mapping: dict[str, object], key: str) -> str:
    value = mapping[key]
    if not isinstance(value, str):
        raise TypeError(f"project.{key} must be a string")
    return value


def _required_string_list(mapping: dict[str, object], key: str) -> list[str]:
    value = mapping[key]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise TypeError(f"project.{key} must be a list of strings")
    return cast(list[str], value)


def _required_string_mapping(mapping: dict[str, object], key: str) -> dict[str, str]:
    value = mapping[key]
    if not isinstance(value, dict) or not all(
        isinstance(item_key, str) and isinstance(item_value, str)
        for item_key, item_value in value.items()
    ):
        raise TypeError(f"project.{key} must be a string mapping")
    return cast(dict[str, str], value)


def _read_distribution(path: Path) -> tuple[DistributionContents, str]:
    if path.name.endswith(".whl"):
        return _read_wheel(path), "wheel"
    if path.name.endswith(".tar.gz"):
        return _read_sdist(path), "sdist"
    raise ValueError("unsupported distribution format")


def _read_wheel(path: Path) -> DistributionContents:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        metadata_name = _single_name(names, lambda name: name.endswith(".dist-info/METADATA"))
        license_name = _single_name(
            names,
            lambda name: name.endswith(".dist-info/licenses/LICENSE"),
        )
        return DistributionContents(
            metadata=archive.read(metadata_name),
            license=archive.read(license_name),
            members=tuple(names),
        )


def _read_sdist(path: Path) -> DistributionContents:
    with tarfile.open(path, mode="r:gz") as archive:
        files = {member.name: member for member in archive.getmembers() if member.isfile()}
        metadata_name = _single_name(files, lambda name: name.endswith("/PKG-INFO"))
        license_name = _single_name(files, lambda name: name.endswith("/LICENSE"))
        metadata_file = archive.extractfile(files[metadata_name])
        license_file = archive.extractfile(files[license_name])
        if metadata_file is None or license_file is None:
            raise ValueError("could not read metadata or license")
        return DistributionContents(
            metadata=metadata_file.read(),
            license=license_file.read(),
            members=tuple(files),
        )


def _single_name(names: Iterable[str], predicate: Callable[[str], bool]) -> str:
    matches = [name for name in names if predicate(name)]
    if len(matches) != 1:
        raise ValueError(f"expected one matching archive member, found {len(matches)}")
    return matches[0]


def _validate_distribution(
    path: Path,
    contents: DistributionContents,
    expected: ExpectedMetadata,
) -> list[str]:
    metadata = BytesParser(policy=compat32).parsebytes(contents.metadata)
    failures = _validate_metadata(path, metadata, expected)
    if contents.license != LICENSE_PATH.read_bytes():
        failures.append(f"{path}: packaged LICENSE differs from repository LICENSE")
    forbidden_model_suffixes = (
        ".ckpt",
        ".gguf",
        ".onnx",
        ".pt",
        ".pth",
        ".safetensors",
        ".tflite",
    )
    packaged_models = sorted(
        member
        for member in contents.members
        if member.casefold().endswith(forbidden_model_suffixes)
    )
    if packaged_models:
        failures.append(f"{path}: packaged model artifacts: {', '.join(packaged_models)}")
    return failures


def _validate_metadata(
    path: Path,
    metadata: Message,
    expected: ExpectedMetadata,
) -> list[str]:
    failures: list[str] = []
    expected_fields = {
        "Name": expected.name,
        "Version": expected.version,
        "Summary": expected.summary,
        "Requires-Python": expected.requires_python,
        "License-Expression": expected.license_expression,
    }
    for field, expected_value in expected_fields.items():
        if metadata[field] != expected_value:
            failures.append(f"{path}: {field} is {metadata[field]!r}, expected {expected_value!r}")

    if frozenset(metadata.get_all("Classifier", [])) != expected.classifiers:
        failures.append(f"{path}: classifiers do not match pyproject.toml")
    if metadata.get_all("License-File", []) != ["LICENSE"]:
        failures.append(f"{path}: License-File must contain exactly LICENSE")

    actual_urls = dict(
        project_url.split(", ", maxsplit=1) for project_url in metadata.get_all("Project-URL", [])
    )
    if actual_urls != expected.project_urls:
        failures.append(f"{path}: project URLs do not match pyproject.toml")
    return failures


if __name__ == "__main__":
    raise SystemExit(main())
