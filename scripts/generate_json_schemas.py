import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from voicepatch.contracts import (
    BackendCommand,
    BackendEvent,
    CapabilityRequest,
    CommandResult,
    ErrorInfo,
    NegotiatedCapabilities,
    SessionContext,
    SessionPrincipal,
    SpeechSegment,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_DIRECTORY = REPOSITORY_ROOT / "schemas" / "json" / "v1"
SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
SCHEMA_TYPES: dict[str, Any] = {
    "backend-command.schema.json": BackendCommand,
    "backend-event.schema.json": BackendEvent,
    "capability-request.schema.json": CapabilityRequest,
    "command-result.schema.json": CommandResult,
    "error-info.schema.json": ErrorInfo,
    "negotiated-capabilities.schema.json": NegotiatedCapabilities,
    "session-context.schema.json": SessionContext,
    "session-principal.schema.json": SessionPrincipal,
    "speech-segment.schema.json": SpeechSegment,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()

    schemas = {
        filename: _render_schema(schema_type)
        for filename, schema_type in sorted(SCHEMA_TYPES.items())
    }
    if arguments.check:
        return _check_schemas(schemas)

    _write_schemas(schemas)
    return 0


def _render_schema(schema_type: Any) -> str:
    schema = TypeAdapter(schema_type).json_schema(mode="validation")
    schema["$schema"] = SCHEMA_DIALECT
    return f"{json.dumps(schema, indent=2, sort_keys=True)}\n"


def _check_schemas(schemas: dict[str, str]) -> int:
    differences: list[str] = []
    expected_paths = {SCHEMA_DIRECTORY / filename for filename in schemas}
    actual_paths = set(SCHEMA_DIRECTORY.glob("*.schema.json"))

    for path in sorted(expected_paths):
        expected = schemas[path.name]
        if not path.exists():
            differences.append(f"missing: {path.relative_to(REPOSITORY_ROOT)}")
        elif path.read_text(encoding="utf-8") != expected:
            differences.append(f"outdated: {path.relative_to(REPOSITORY_ROOT)}")

    for path in sorted(actual_paths - expected_paths):
        differences.append(f"unexpected: {path.relative_to(REPOSITORY_ROOT)}")

    if differences:
        print("JSON schemas are not up to date:")
        for difference in differences:
            print(f"- {difference}")
        print("Run `make schemas` to regenerate them.")
        return 1
    return 0


def _write_schemas(schemas: dict[str, str]) -> None:
    SCHEMA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    expected_paths = {SCHEMA_DIRECTORY / filename for filename in schemas}

    for path in SCHEMA_DIRECTORY.glob("*.schema.json"):
        if path not in expected_paths:
            path.unlink()

    for filename, schema in schemas.items():
        (SCHEMA_DIRECTORY / filename).write_text(schema, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
