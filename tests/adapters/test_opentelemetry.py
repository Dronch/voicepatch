from typing import cast

from opentelemetry.metrics import Meter
from opentelemetry.trace import Status, Tracer

from voicepatch.adapters.observability import OpenTelemetryAdapter
from voicepatch.ports import (
    LogLevel,
    MetricKind,
    MetricRecord,
    StructuredLogRecord,
    TraceRecord,
    TraceStatus,
)


class _FakeSpan:
    def __init__(self) -> None:
        self.statuses: list[Status] = []
        self.ended_at_ns: int | None = None

    def set_status(self, status: Status) -> None:
        self.statuses.append(status)

    def end(self, end_time: int | None = None) -> None:
        self.ended_at_ns = end_time


class _FakeTracer:
    def __init__(self) -> None:
        self.started: list[tuple[str, dict[str, object], _FakeSpan]] = []

    def start_span(self, name: str, **kwargs: object) -> _FakeSpan:
        span = _FakeSpan()
        self.started.append((name, kwargs, span))
        return span


class _FakeInstrument:
    def __init__(self) -> None:
        self.measurements: list[tuple[str, int | float, dict[str, object]]] = []

    def add(self, value: int | float, attributes: dict[str, object]) -> None:
        self.measurements.append(("add", value, attributes))

    def record(self, value: int | float, attributes: dict[str, object]) -> None:
        self.measurements.append(("record", value, attributes))


class _FakeMeter:
    def __init__(self) -> None:
        self.instruments: dict[str, _FakeInstrument] = {}

    def create_counter(self, name: str, **kwargs: object) -> _FakeInstrument:
        return self._create(name)

    def create_up_down_counter(self, name: str, **kwargs: object) -> _FakeInstrument:
        return self._create(name)

    def create_histogram(self, name: str, **kwargs: object) -> _FakeInstrument:
        return self._create(name)

    def _create(self, name: str) -> _FakeInstrument:
        instrument = _FakeInstrument()
        self.instruments[name] = instrument
        return instrument


def test_opentelemetry_adapter_maps_traces_metrics_and_structured_logs() -> None:
    tracer = _FakeTracer()
    meter = _FakeMeter()
    logs: list[StructuredLogRecord] = []
    adapter = OpenTelemetryAdapter(
        cast(Tracer, tracer),
        cast(Meter, meter),
        logs.append,
        epoch_offset_ns=100,
    )
    trace = TraceRecord(
        "voicepatch.session",
        10,
        20,
        status=TraceStatus.ERROR,
        attributes=(("outcome", "failed"),),
        traceparent="00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        tracestate="vendor=value",
    )
    metric = MetricRecord(
        "voicepatch_session_duration_ms",
        MetricKind.HISTOGRAM,
        12.5,
        unit="ms",
        attributes=(("outcome", "completed"),),
    )
    log = StructuredLogRecord("session.finished", LogLevel.INFO, 20)

    adapter.record_trace(trace)
    adapter.record_metric(metric)
    adapter.record_log(log)

    _, trace_arguments, span = tracer.started[0]
    assert trace_arguments["start_time"] == 110
    assert trace_arguments["attributes"] == {"outcome": "failed"}
    assert trace_arguments["context"] is not None
    assert span.statuses
    assert span.ended_at_ns == 120
    assert meter.instruments[metric.name].measurements == [
        ("record", 12.5, {"outcome": "completed"})
    ]
    assert logs == [StructuredLogRecord("session.finished", LogLevel.INFO, 120)]
