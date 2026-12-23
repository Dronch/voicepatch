import asyncio
import contextlib
import logging
import time
from importlib import import_module
from threading import Thread
from typing import Protocol
from urllib.parse import urlsplit

from voicepatch.observability import NO_OP_TELEMETRY
from voicepatch.ports import MetricRecord, StructuredLogRecord, Telemetry, TraceRecord

from .opentelemetry import OpenTelemetryAdapter

_LOGGER = logging.getLogger(__name__)


class _Provider(Protocol):
    def force_flush(self, milliseconds: int, /) -> bool: ...

    def shutdown(self) -> None: ...


class OtlpTelemetry:
    def __init__(
        self, endpoint: str, *, service_name: str = "voicepatch", close_timeout_ms: int = 1_000
    ) -> None:
        url = urlsplit(endpoint)
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("OTLP endpoint must be an HTTP(S) base URL without credentials")
        if not service_name.strip() or close_timeout_ms <= 0:
            raise ValueError("OTLP service name and close timeout must be set")
        self._endpoint = endpoint.rstrip("/")
        self._service_name = service_name
        self._close_timeout_ms = close_timeout_ms
        self._providers: list[_Provider] = []
        self._sink: Telemetry = NO_OP_TELEMETRY
        self._started = False

    async def start(self) -> None:
        if self._started:
            raise RuntimeError("OTLP telemetry can only be started once")
        self._started = True
        try:
            self._sink = self._build_adapter()
        except ModuleNotFoundError:
            raise RuntimeError("OTLP telemetry requires the voicepatch[otlp] extra") from None

    def record_trace(self, record: TraceRecord) -> None:
        self._sink.record_trace(record)

    def record_metric(self, record: MetricRecord) -> None:
        self._sink.record_metric(record)

    def record_log(self, record: StructuredLogRecord) -> None:
        self._sink.record_log(record)

    async def aclose(self) -> None:
        if not self._providers:
            return
        self._sink = NO_OP_TELEMETRY
        providers = tuple(self._providers)
        self._providers.clear()
        timeout = self._close_timeout_ms / 1_000
        deadline = time.monotonic() + timeout
        loop = asyncio.get_running_loop()
        finished = asyncio.Event()

        def finish_export() -> None:
            try:
                for provider in providers:
                    remaining_ms = int((deadline - time.monotonic()) * 1_000)
                    try:
                        if remaining_ms <= 0 or not provider.force_flush(remaining_ms):
                            _LOGGER.warning("telemetry.flush_incomplete")
                    except Exception:
                        _LOGGER.warning("telemetry.flush_failed")
            finally:
                for provider in providers:
                    try:
                        provider.shutdown()
                    except Exception:
                        _LOGGER.warning("telemetry.shutdown_failed")
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(finished.set)

        Thread(target=finish_export, name="voicepatch:otlp-close", daemon=True).start()
        try:
            async with asyncio.timeout(timeout):
                await finished.wait()
        except TimeoutError:
            _LOGGER.warning("telemetry.shutdown_timeout")
        except asyncio.CancelledError:
            _LOGGER.warning("telemetry.shutdown_cancelled")
            raise

    def _build_adapter(self) -> Telemetry:
        sdk_trace = import_module("opentelemetry.sdk.trace")
        sdk_metrics = import_module("opentelemetry.sdk.metrics")
        sdk_logs = import_module("opentelemetry.sdk.logs")
        log_api = import_module("opentelemetry.logs")
        span_batch = import_module("opentelemetry.sdk.trace.export")
        log_batch = import_module("opentelemetry.sdk.logs.export")
        metric_export = import_module("opentelemetry.sdk.metrics.export")
        resources = import_module("opentelemetry.sdk.resources")
        exporters = "opentelemetry.exporter.otlp.proto.http"
        resource = resources.Resource.create({"service.name": self._service_name})
        settings = {"resource": resource, "shutdown_on_exit": False}
        batch_options = {
            "max_queue_size": 1_024,
            "max_export_batch_size": 128,
            "schedule_delay_millis": 250,
        }
        trace_provider = sdk_trace.TracerProvider(**settings)
        self._providers.append(trace_provider)
        trace_provider.add_span_processor(
            span_batch.BatchSpanProcessor(
                import_module(f"{exporters}.trace_exporter").OTLPSpanExporter(
                    endpoint=f"{self._endpoint}/v1/traces", timeout=0.5
                ),
                **batch_options,
            )
        )
        meter_provider = sdk_metrics.MeterProvider(
            **settings,
            metric_readers=[
                metric_export.PeriodicExportingMetricReader(
                    import_module(f"{exporters}.metric_exporter").OTLPMetricExporter(
                        endpoint=f"{self._endpoint}/v1/metrics",
                        timeout=0.5,
                        max_export_batch_size=128,
                    ),
                    export_interval_millis=1_000,
                    export_timeout_millis=500,
                )
            ],
        )
        self._providers.append(meter_provider)
        log_provider = sdk_logs.LoggerProvider(**settings)
        self._providers.append(log_provider)
        log_provider.add_log_record_processor(
            log_batch.BatchLogRecordProcessor(
                import_module(f"{exporters}.log_exporter").OTLPLogExporter(
                    endpoint=f"{self._endpoint}/v1/logs", timeout=0.5
                ),
                **batch_options,
            )
        )
        logger = log_provider.get_logger("voicepatch")

        def record_log(record: StructuredLogRecord) -> None:
            level = record.level.value.upper()
            logger.emit(
                log_api.LogRecord(
                    timestamp=record.timestamp_ns,
                    severity_text=level,
                    severity_number=log_api.SeverityNumber["WARN" if level == "WARNING" else level],
                    body=record.event,
                    attributes=dict(record.attributes),
                )
            )

        return OpenTelemetryAdapter(
            trace_provider.get_tracer("voicepatch"),
            meter_provider.get_meter("voicepatch"),
            record_log,
        )


__all__ = ("OtlpTelemetry",)
