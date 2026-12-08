import argparse
import tomllib
from pathlib import Path
from typing import cast

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    arguments = parser.parse_args()

    configuration = cast(
        dict[str, object],
        tomllib.loads((REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")),
    )
    project = cast(dict[str, object], configuration["project"])
    version = project["version"]
    if not isinstance(version, str):
        raise TypeError("project.version must be a string")

    expected_tag = f"v{version}"
    if arguments.tag != expected_tag:
        print(f"release tag must be {expected_tag}, got {arguments.tag or '<empty>'}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
