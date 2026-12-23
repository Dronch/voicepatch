import contextlib

from voicepatch.ports import (
    Clock,
    LogLevel,
    MetricKind,
    MetricRecord,
    StructuredLogRecord,
    Telemetry,
    TelemetryAttributes,
    TraceRecord,
    TraceStatus,
)


class NoOpTelemetry:
    def record_trace(self, record: TraceRecord) -> None:
        pass

    def record_metric(self, record: MetricRecord) -> None:
        pass

    def record_log(self, record: StructuredLogRecord) -> None:
        pass


class SafeTelemetry:
    def __init__(self, sink: Telemetry) -> None:
        self._sink = sink

    def record_trace(self, record: TraceRecord) -> None:
        with contextlib.suppress(Exception):
            self._sink.record_trace(record)

    def record_metric(self, record: MetricRecord) -> None:
        with contextlib.suppress(Exception):
            self._sink.record_metric(record)

    def record_log(self, record: StructuredLogRecord) -> None:
        with contextlib.suppress(Exception):
            self._sink.record_log(record)


class TelemetryEmitter(SafeTelemetry):
    def __init__(self, sink: Telemetry, clock: Clock, *, context: TelemetryAttributes = ()) -> None:
        super().__init__(sink)
        self._clock = clock
        self._context = context

    def metric(
        self,
        name: str,
        kind: MetricKind,
        value: int | float,
        *,
        unit: str = "1",
        attributes: TelemetryAttributes = (),
    ) -> None:
        self.record_metric(MetricRecord(name, kind, value, unit=unit, attributes=attributes))

    def trace(
        self,
        name: str,
        started_at_ns: int,
        ended_at_ns: int,
        *,
        status: TraceStatus = TraceStatus.OK,
        attributes: TelemetryAttributes = (),
        traceparent: str | None = None,
        tracestate: str | None = None,
    ) -> None:
        self.record_trace(
            TraceRecord(
                name,
                started_at_ns,
                ended_at_ns,
                status=status,
                attributes=self._context + attributes,
                traceparent=traceparent,
                tracestate=tracestate,
            )
        )

    def trace_event(
        self,
        name: str,
        attributes: TelemetryAttributes = (),
        *,
        traceparent: str | None = None,
        tracestate: str | None = None,
    ) -> None:
        timestamp_ns = self._clock.monotonic_ns()
        self.trace(
            name,
            timestamp_ns,
            timestamp_ns,
            attributes=attributes,
            traceparent=traceparent,
            tracestate=tracestate,
        )

    def log(
        self,
        event: str,
        level: LogLevel,
        attributes: TelemetryAttributes = (),
    ) -> None:
        self.record_log(
            StructuredLogRecord(
                event,
                level,
                self._clock.monotonic_ns(),
                attributes=self._context + attributes,
            )
        )


NO_OP_TELEMETRY = NoOpTelemetry()

__all__ = ("NO_OP_TELEMETRY", "NoOpTelemetry", "SafeTelemetry", "TelemetryEmitter")
