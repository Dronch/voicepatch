import time
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from opentelemetry.metrics import Meter
from opentelemetry.propagate import extract
from opentelemetry.trace import Status, StatusCode, Tracer

from voicepatch.ports import (
    MetricKind,
    MetricRecord,
    StructuredLogRecord,
    TraceRecord,
    TraceStatus,
)


class OpenTelemetryAdapter:
    def __init__(
        self,
        tracer: Tracer,
        meter: Meter,
        log_sink: Callable[[StructuredLogRecord], None] | None = None,
        epoch_offset_ns: int | None = None,
    ) -> None:
        self._tracer = tracer
        self._meter = meter
        self._log_sink = log_sink
        self._epoch_offset_ns = (
            time.time_ns() - time.monotonic_ns() if epoch_offset_ns is None else epoch_offset_ns
        )
        self._instruments: dict[tuple[MetricKind, str, str], Any] = {}

    def record_trace(self, record: TraceRecord) -> None:
        carrier = {}
        if record.traceparent is not None:
            carrier["traceparent"] = record.traceparent
        if record.tracestate is not None:
            carrier["tracestate"] = record.tracestate
        span = self._tracer.start_span(
            record.name,
            start_time=record.started_at_ns + self._epoch_offset_ns,
            attributes=dict(record.attributes),
            context=extract(carrier) if carrier else None,
        )
        if record.status is TraceStatus.ERROR:
            span.set_status(Status(StatusCode.ERROR))
        span.end(end_time=record.ended_at_ns + self._epoch_offset_ns)

    def record_metric(self, record: MetricRecord) -> None:
        instrument = self._instrument(record)
        attributes = dict(record.attributes)
        if record.kind is MetricKind.HISTOGRAM:
            instrument.record(record.value, attributes)
        else:
            instrument.add(record.value, attributes)

    def record_log(self, record: StructuredLogRecord) -> None:
        if self._log_sink is not None:
            self._log_sink(
                replace(record, timestamp_ns=record.timestamp_ns + self._epoch_offset_ns)
            )

    def _instrument(self, record: MetricRecord) -> Any:
        key = (record.kind, record.name, record.unit)
        instrument = self._instruments.get(key)
        if instrument is not None:
            return instrument
        if record.kind is MetricKind.COUNTER:
            instrument = self._meter.create_counter(record.name, unit=record.unit)
        elif record.kind is MetricKind.UP_DOWN_COUNTER:
            instrument = self._meter.create_up_down_counter(record.name, unit=record.unit)
        else:
            instrument = self._meter.create_histogram(record.name, unit=record.unit)
        self._instruments[key] = instrument
        return instrument


__all__ = ("OpenTelemetryAdapter",)
