from enum import StrEnum

from voicepatch.observability import NO_OP_TELEMETRY, SafeTelemetry
from voicepatch.ports import MetricKind, MetricRecord, Telemetry


class ProcessPhase(StrEnum):
    STARTING = "starting"
    READY = "ready"
    DRAINING = "draining"
    STOPPED = "stopped"
    FAILED = "failed"


class ProcessLifecycle:
    def __init__(self, telemetry: Telemetry = NO_OP_TELEMETRY) -> None:
        self._phase = ProcessPhase.STARTING
        self._startup_complete = False
        self._telemetry = SafeTelemetry(telemetry)
        self._record_transition(ProcessPhase.STARTING)

    @property
    def phase(self) -> ProcessPhase:
        return self._phase

    @property
    def is_live(self) -> bool:
        return self._phase not in {ProcessPhase.STOPPED, ProcessPhase.FAILED}

    @property
    def is_ready(self) -> bool:
        return self._phase is ProcessPhase.READY

    @property
    def startup_complete(self) -> bool:
        return self._startup_complete

    def mark_ready(self) -> None:
        if self._phase is not ProcessPhase.STARTING:
            raise RuntimeError("process can become ready only while starting")
        self._startup_complete = True
        self._transition(ProcessPhase.READY)

    def mark_draining(self) -> None:
        if self._phase is ProcessPhase.DRAINING:
            return
        if self._phase is not ProcessPhase.READY:
            raise RuntimeError("process can drain only while ready")
        self._transition(ProcessPhase.DRAINING)

    def mark_stopped(self) -> None:
        if self._phase is ProcessPhase.STOPPED:
            return
        if self._phase not in {ProcessPhase.STARTING, ProcessPhase.READY, ProcessPhase.DRAINING}:
            raise RuntimeError("failed process cannot become stopped")
        self._transition(ProcessPhase.STOPPED)

    def mark_failed(self) -> None:
        if self._phase in {ProcessPhase.FAILED, ProcessPhase.STOPPED}:
            return
        self._transition(ProcessPhase.FAILED)

    def _transition(self, phase: ProcessPhase) -> None:
        if self._phase is ProcessPhase.READY:
            self._telemetry.record_metric(
                MetricRecord(
                    "voicepatch_process_ready",
                    MetricKind.UP_DOWN_COUNTER,
                    -1,
                )
            )
        self._phase = phase
        if phase is ProcessPhase.READY:
            self._telemetry.record_metric(
                MetricRecord(
                    "voicepatch_process_ready",
                    MetricKind.UP_DOWN_COUNTER,
                    1,
                )
            )
        self._record_transition(phase)

    def _record_transition(self, phase: ProcessPhase) -> None:
        self._telemetry.record_metric(
            MetricRecord(
                "voicepatch_process_lifecycle_transitions_total",
                MetricKind.COUNTER,
                1,
                attributes=(("phase", phase.value),),
            )
        )


__all__ = ("ProcessLifecycle", "ProcessPhase")
