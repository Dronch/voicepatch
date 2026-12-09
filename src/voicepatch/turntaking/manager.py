from dataclasses import dataclass
from enum import StrEnum

from voicepatch.audio import AudioFrameTooLarge, AudioPreRollBuffer
from voicepatch.contracts import AudioFormat, AudioFrame, SpeechObservation, UtteranceId
from voicepatch.ports import IdentifierSource


@dataclass(frozen=True, slots=True)
class SpeechStarted:
    utterance_id: UtteranceId
    speech_started_at_ns: int
    confirmed_at_ns: int
    barge_in: bool


@dataclass(frozen=True, slots=True)
class SpeechPaused:
    utterance_id: UtteranceId
    paused_at_ns: int


@dataclass(frozen=True, slots=True)
class SpeechResumed:
    utterance_id: UtteranceId
    resumed_at_ns: int


@dataclass(frozen=True, slots=True)
class UtteranceCommitted:
    utterance_id: UtteranceId
    speech_started_at_ns: int
    speech_ended_at_ns: int
    committed_at_ns: int


type TurnEvent = SpeechStarted | SpeechPaused | SpeechResumed | UtteranceCommitted


@dataclass(frozen=True, slots=True)
class TurnDecision:
    stt_frames: tuple[AudioFrame, ...] = ()
    events: tuple[TurnEvent, ...] = ()


class _Phase(StrEnum):
    IDLE = "idle"
    SPEAKING = "speaking"
    PAUSED = "paused"


class TurnManager:
    def __init__(
        self,
        audio_format: AudioFormat,
        identifiers: IdentifierSource,
        *,
        start_threshold: float,
        end_threshold: float,
        start_confirmation_ms: int,
        pause_notification_ms: int,
        utterance_endpoint_ms: int,
        pre_roll_ms: int,
    ) -> None:
        self._identifiers = identifiers
        self._start_threshold = start_threshold
        self._end_threshold = end_threshold
        self._start_confirmation_ns = start_confirmation_ms * 1_000_000
        self._pause_notification_ns = pause_notification_ms * 1_000_000
        self._utterance_endpoint_ns = utterance_endpoint_ms * 1_000_000
        self._pre_roll = AudioPreRollBuffer(audio_format, pre_roll_ms)
        self._phase = _Phase.IDLE
        self._utterance_id: UtteranceId | None = None
        self._speech_started_at_ns: int | None = None
        self._speech_candidate_at_ns: int | None = None
        self._silence_started_at_ns: int | None = None
        self._resume_candidate_at_ns: int | None = None
        self._last_frame_end_ns: int | None = None

    def observe(
        self,
        frame: AudioFrame,
        observation: SpeechObservation,
        *,
        output_active: bool,
    ) -> TurnDecision:
        frame_end_ns = frame.timestamp_ns + _frame_duration_ns(frame)
        self._last_frame_end_ns = frame_end_ns
        if frame.discontinuity:
            self._reset_candidates()
            if self._phase is _Phase.IDLE:
                self._pre_roll.clear()

        if self._phase is _Phase.IDLE:
            return self._observe_idle(frame, observation, frame_end_ns, output_active)
        if self._phase is _Phase.SPEAKING:
            return self._observe_speaking(frame, observation, frame_end_ns)
        return self._observe_paused(frame, observation, frame_end_ns)

    def finish(self) -> TurnDecision:
        if self._phase is _Phase.IDLE:
            self._reset_candidates()
            self._pre_roll.clear()
            return TurnDecision()
        committed_at_ns = self._last_frame_end_ns
        if committed_at_ns is None:
            raise RuntimeError("active utterance has no audio timestamp")
        ended_at_ns = self._silence_started_at_ns or committed_at_ns
        return TurnDecision(events=(self._commit(ended_at_ns, committed_at_ns),))

    def _observe_idle(
        self,
        frame: AudioFrame,
        observation: SpeechObservation,
        frame_end_ns: int,
        output_active: bool,
    ) -> TurnDecision:
        oversized = False
        try:
            self._pre_roll.append(frame)
        except AudioFrameTooLarge:
            self._pre_roll.clear()
            oversized = True

        if observation.speech_probability < self._start_threshold:
            self._speech_candidate_at_ns = None
            return TurnDecision()
        if self._speech_candidate_at_ns is None:
            self._speech_candidate_at_ns = frame.timestamp_ns
        if frame_end_ns - self._speech_candidate_at_ns < self._start_confirmation_ns:
            return TurnDecision()

        utterance_id = UtteranceId(self._identifiers.next_uuid())
        speech_started_at_ns = self._speech_candidate_at_ns
        self._phase = _Phase.SPEAKING
        self._utterance_id = utterance_id
        self._speech_started_at_ns = speech_started_at_ns
        self._speech_candidate_at_ns = None
        stt_frames = (frame,) if oversized else self._pre_roll.frames()
        self._pre_roll.clear()
        return TurnDecision(
            stt_frames=stt_frames,
            events=(
                SpeechStarted(
                    utterance_id=utterance_id,
                    speech_started_at_ns=speech_started_at_ns,
                    confirmed_at_ns=frame_end_ns,
                    barge_in=output_active,
                ),
            ),
        )

    def _observe_speaking(
        self,
        frame: AudioFrame,
        observation: SpeechObservation,
        frame_end_ns: int,
    ) -> TurnDecision:
        events: list[TurnEvent] = []
        if observation.speech_probability <= self._end_threshold:
            if self._silence_started_at_ns is None:
                self._silence_started_at_ns = frame.timestamp_ns
            silence_ns = frame_end_ns - self._silence_started_at_ns
            if silence_ns >= self._pause_notification_ns:
                self._phase = _Phase.PAUSED
                events.append(
                    SpeechPaused(
                        utterance_id=self._require_utterance_id(),
                        paused_at_ns=self._silence_started_at_ns,
                    )
                )
            if silence_ns >= self._utterance_endpoint_ns:
                events.append(self._commit(self._silence_started_at_ns, frame_end_ns))
        else:
            self._silence_started_at_ns = None
        return TurnDecision(stt_frames=(frame,), events=tuple(events))

    def _observe_paused(
        self,
        frame: AudioFrame,
        observation: SpeechObservation,
        frame_end_ns: int,
    ) -> TurnDecision:
        events: list[TurnEvent] = []
        if observation.speech_probability >= self._start_threshold:
            if self._resume_candidate_at_ns is None:
                self._resume_candidate_at_ns = frame.timestamp_ns
            if frame_end_ns - self._resume_candidate_at_ns >= self._start_confirmation_ns:
                self._phase = _Phase.SPEAKING
                self._silence_started_at_ns = None
                self._resume_candidate_at_ns = None
                events.append(
                    SpeechResumed(
                        utterance_id=self._require_utterance_id(),
                        resumed_at_ns=frame_end_ns,
                    )
                )
                return TurnDecision(stt_frames=(frame,), events=tuple(events))
        else:
            self._resume_candidate_at_ns = None

        silence_started_at_ns = self._silence_started_at_ns
        if (
            silence_started_at_ns is not None
            and frame_end_ns - silence_started_at_ns >= self._utterance_endpoint_ns
        ):
            events.append(self._commit(silence_started_at_ns, frame_end_ns))
        return TurnDecision(stt_frames=(frame,), events=tuple(events))

    def _commit(
        self,
        speech_ended_at_ns: int,
        committed_at_ns: int,
    ) -> UtteranceCommitted:
        event = UtteranceCommitted(
            utterance_id=self._require_utterance_id(),
            speech_started_at_ns=self._require_speech_started_at_ns(),
            speech_ended_at_ns=speech_ended_at_ns,
            committed_at_ns=committed_at_ns,
        )
        self._phase = _Phase.IDLE
        self._utterance_id = None
        self._speech_started_at_ns = None
        self._reset_candidates()
        self._pre_roll.clear()
        return event

    def _reset_candidates(self) -> None:
        self._speech_candidate_at_ns = None
        self._silence_started_at_ns = None
        self._resume_candidate_at_ns = None

    def _require_utterance_id(self) -> UtteranceId:
        if self._utterance_id is None:
            raise RuntimeError("active utterance has no identifier")
        return self._utterance_id

    def _require_speech_started_at_ns(self) -> int:
        if self._speech_started_at_ns is None:
            raise RuntimeError("active utterance has no start timestamp")
        return self._speech_started_at_ns


def _frame_duration_ns(frame: AudioFrame) -> int:
    return frame.sample_count * 1_000_000_000 // frame.sample_rate_hz


__all__ = (
    "SpeechPaused",
    "SpeechResumed",
    "SpeechStarted",
    "TurnDecision",
    "TurnEvent",
    "TurnManager",
    "UtteranceCommitted",
)
