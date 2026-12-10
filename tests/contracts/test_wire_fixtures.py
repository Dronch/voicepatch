import json
from pathlib import Path
from typing import Any

FIXTURES = Path(__file__).parent / "fixtures" / "protocol_v1"


def _load_manifest() -> dict[str, Any]:
    value = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def test_fixture_manifest_covers_every_protocol_example() -> None:
    manifest = _load_manifest()
    managed_names = {entry["file"] for entry in manifest["fixtures"]}
    fixture_names = {path.relative_to(FIXTURES).as_posix() for path in FIXTURES.rglob("*.json")} - {
        "manifest.json"
    }

    assert managed_names == fixture_names
