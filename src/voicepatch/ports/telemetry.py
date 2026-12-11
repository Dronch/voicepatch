from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

type TelemetryAttribute = str | bool | int | float
type TelemetryAttributes = tuple[tuple[str, TelemetryAttribute], ...]


class MetricKind(StrEnum):
    COUNTER = "counter"
    UP_DOWN_COUNTER = "up_down_counter"
    HISTOGRAM = "histogram"


class LogLevel(StrEnum):
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class TraceStatus(StrEnum):
    OK = "ok"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class TraceRecord:
    name: str
    started_at_ns: int
    ended_at_ns: int
    status: TraceStatus = TraceStatus.OK
    attributes: TelemetryAttributes = ()
    traceparent: str | None = None
    tracestate: str | None = None


@dataclass(frozen=True, slots=True)
class MetricRecord:
    name: str
    kind: MetricKind
    value: int | float
    unit: str = "1"
    attributes: TelemetryAttributes = ()


@dataclass(frozen=True, slots=True)
class StructuredLogRecord:
    event: str
    level: LogLevel
    timestamp_ns: int
    attributes: TelemetryAttributes = ()


class Telemetry(Protocol):
    """A non-blocking sink that performs no inline network I/O."""

    def record_trace(self, record: TraceRecord) -> None: ...

    def record_metric(self, record: MetricRecord) -> None: ...

    def record_log(self, record: StructuredLogRecord) -> None: ...


__all__ = (
    "LogLevel",
    "MetricKind",
    "MetricRecord",
    "StructuredLogRecord",
    "Telemetry",
    "TelemetryAttribute",
    "TelemetryAttributes",
    "TraceRecord",
    "TraceStatus",
)
