from dataclasses import dataclass

from voicepatch.contracts import TranscriptEvent, TranscriptKind, UtteranceId
from voicepatch.turntaking import UtteranceCommitted


class TranscriptBufferFull(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class AssembledTranscript:
    utterance_id: UtteranceId
    text: str
    final_revision: int
    speech_started_at_ns: int
    speech_ended_at_ns: int
    committed_at_ns: int
    language: str | None


class TranscriptAssembler:
    def __init__(self, capacity_chars: int) -> None:
        if capacity_chars <= 0:
            raise ValueError("transcript capacity must be positive")
        self._capacity_chars = capacity_chars
        self._recognition_epoch = 0
        self._last_revision = -1
        self._last_kind: TranscriptKind | None = None
        self._stable_chunks: list[str] = []
        self._partial: TranscriptEvent | None = None
        self._stable_language: str | None = None
        self._current_language: str | None = None
        self._accepted_update_count = 0
        self._last_commit_id: UtteranceId | None = None
        self._last_commit: AssembledTranscript | None = None

    @property
    def recognition_epoch(self) -> int:
        return self._recognition_epoch

    def accept(self, event: TranscriptEvent) -> bool:
        if event.revision < self._last_revision:
            return False
        if event.revision == self._last_revision and (
            self._last_kind is not TranscriptKind.PARTIAL or event.kind is not TranscriptKind.FINAL
        ):
            return False

        self._ensure_capacity(event.text.strip())
        self._last_revision = event.revision
        self._last_kind = event.kind
        self._accepted_update_count += 1
        if event.kind is TranscriptKind.FINAL:
            self._stable_chunks.append(event.text.strip())
            self._partial = None
            if event.language is not None:
                self._stable_language = event.language
            elif self._current_language is not None:
                self._stable_language = self._current_language
            self._current_language = None
        else:
            self._partial = event
            if event.language is not None:
                self._current_language = event.language
        return True

    def start_recognition_epoch(self) -> None:
        self._recognition_epoch += 1
        self._last_revision = -1
        self._last_kind = None
        self._partial = None
        self._current_language = None

    def is_duplicate_commit(self, utterance_id: UtteranceId) -> bool:
        return utterance_id == self._last_commit_id

    def commit(self, event: UtteranceCommitted) -> AssembledTranscript | None:
        if self.is_duplicate_commit(event.utterance_id):
            return self._last_commit

        chunks = [*self._stable_chunks]
        if self._partial is not None:
            chunks.append(self._partial.text.strip())
        text = " ".join(chunk for chunk in chunks if chunk)
        if text:
            assembled = AssembledTranscript(
                utterance_id=event.utterance_id,
                text=text,
                final_revision=max(0, self._accepted_update_count - 1),
                speech_started_at_ns=event.speech_started_at_ns,
                speech_ended_at_ns=event.speech_ended_at_ns,
                committed_at_ns=event.committed_at_ns,
                language=self._current_language or self._stable_language,
            )
        else:
            assembled = None
        self._last_commit_id = event.utterance_id
        self._last_commit = assembled
        self._stable_chunks.clear()
        self._partial = None
        self._stable_language = None
        self._current_language = None
        self._accepted_update_count = 0
        return assembled

    def _ensure_capacity(self, candidate_text: str) -> None:
        chunks = [*self._stable_chunks, candidate_text]
        if len(" ".join(chunks)) > self._capacity_chars:
            raise TranscriptBufferFull("transcript buffer capacity exceeded")


__all__ = ("AssembledTranscript", "TranscriptAssembler", "TranscriptBufferFull")
