from voicepatch.ports import MetricRecord, StructuredLogRecord, TraceRecord


class TelemetryRecorder:
    def __init__(self) -> None:
        self.traces: list[TraceRecord] = []
        self.metrics: list[MetricRecord] = []
        self.logs: list[StructuredLogRecord] = []

    def record_trace(self, record: TraceRecord) -> None:
        self.traces.append(record)

    def record_metric(self, record: MetricRecord) -> None:
        self.metrics.append(record)

    def record_log(self, record: StructuredLogRecord) -> None:
        self.logs.append(record)


__all__ = ("TelemetryRecorder",)
