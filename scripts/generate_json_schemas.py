import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from voicepatch.artifacts import ProviderArtifactManifest
from voicepatch.contracts import (
    BackendClientEnvelope,
    BackendCommand,
    BackendEvent,
    BackendHandshakeRequest,
    BackendHandshakeResponse,
    BackendServerEnvelope,
    CapabilityRequest,
    CommandResult,
    ErrorInfo,
    MediaClientControl,
    MediaHandshakeRequest,
    MediaHandshakeResponse,
    MediaServerControl,
    NegotiatedCapabilities,
    SessionContext,
    SessionPrincipal,
    SpeechSegment,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_DIRECTORY = REPOSITORY_ROOT / "schemas" / "json"
SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
WIRE_ENVELOPE_SCHEMAS = {
    "v1/backend/client-envelope.schema.json",
    "v1/backend/server-envelope.schema.json",
}
SCHEMA_TYPES: dict[str, Any] = {
    "provider-artifacts/v1/manifest.schema.json": ProviderArtifactManifest,
    "v1/backend-command.schema.json": BackendCommand,
    "v1/backend-event.schema.json": BackendEvent,
    "v1/backend/client-envelope.schema.json": BackendClientEnvelope,
    "v1/backend/handshake-request.schema.json": BackendHandshakeRequest,
    "v1/backend/handshake-response.schema.json": BackendHandshakeResponse,
    "v1/backend/server-envelope.schema.json": BackendServerEnvelope,
    "v1/capability-request.schema.json": CapabilityRequest,
    "v1/command-result.schema.json": CommandResult,
    "v1/error-info.schema.json": ErrorInfo,
    "v1/media/handshake-request.schema.json": MediaHandshakeRequest,
    "v1/media/handshake-response.schema.json": MediaHandshakeResponse,
    "v1/media/client-control.schema.json": MediaClientControl,
    "v1/media/server-control.schema.json": MediaServerControl,
    "v1/negotiated-capabilities.schema.json": NegotiatedCapabilities,
    "v1/session-context.schema.json": SessionContext,
    "v1/session-principal.schema.json": SessionPrincipal,
    "v1/speech-segment.schema.json": SpeechSegment,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()

    schemas = {
        filename: _render_schema(
            schema_type,
            require_payload_discriminators=filename in WIRE_ENVELOPE_SCHEMAS,
        )
        for filename, schema_type in sorted(SCHEMA_TYPES.items())
    }
    if arguments.check:
        return _check_schemas(schemas)

    _write_schemas(schemas)
    return 0


def _render_schema(
    schema_type: Any,
    *,
    require_payload_discriminators: bool = False,
) -> str:
    schema = TypeAdapter(schema_type).json_schema(mode="validation")
    if require_payload_discriminators:
        _require_wire_payload_discriminators(schema)
    schema["$schema"] = SCHEMA_DIALECT
    return f"{json.dumps(schema, indent=2, sort_keys=True)}\n"


def _require_wire_payload_discriminators(value: Any) -> None:
    if isinstance(value, dict):
        properties = value.get("properties")
        if isinstance(properties, dict) and {"schema_version", "type"} <= properties.keys():
            required = value.setdefault("required", [])
            for name in ("schema_version", "type"):
                if name not in required:
                    required.append(name)
            required.sort()
        for item in value.values():
            _require_wire_payload_discriminators(item)
    elif isinstance(value, list):
        for item in value:
            _require_wire_payload_discriminators(item)


def _check_schemas(schemas: dict[str, str]) -> int:
    differences: list[str] = []
    expected_paths = {SCHEMA_DIRECTORY / filename for filename in schemas}
    actual_paths = set(SCHEMA_DIRECTORY.rglob("*.schema.json"))

    for path in sorted(expected_paths):
        expected = schemas[path.relative_to(SCHEMA_DIRECTORY).as_posix()]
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

    for path in SCHEMA_DIRECTORY.rglob("*.schema.json"):
        if path not in expected_paths:
            path.unlink()

    for filename, schema in schemas.items():
        path = SCHEMA_DIRECTORY / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(schema, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
