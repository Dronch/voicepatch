from uuid import UUID

from voicepatch.contracts import TranscriptEvent, TranscriptKind, UtteranceId
from voicepatch.runtime.transcripts import TranscriptAssembler
from voicepatch.turntaking import UtteranceCommitted


def _event(
    text: str,
    kind: TranscriptKind,
    revision: int,
    *,
    language: str | None = None,
) -> TranscriptEvent:
    return TranscriptEvent(
        text=text,
        kind=kind,
        revision=revision,
        timestamp_ns=revision * 10,
        language=language,
    )


def _commit(value: int = 1) -> UtteranceCommitted:
    return UtteranceCommitted(
        utterance_id=UtteranceId(UUID(int=value)),
        speech_started_at_ns=10,
        speech_ended_at_ns=20,
        committed_at_ns=30,
    )


def test_stale_and_duplicate_revisions_do_not_replace_newer_hypothesis() -> None:
    assembler = TranscriptAssembler(capacity_chars=100)

    accepted = [
        assembler.accept(_event("hel", TranscriptKind.PARTIAL, 1)),
        assembler.accept(_event("ignored", TranscriptKind.PARTIAL, 1)),
        assembler.accept(_event("stale", TranscriptKind.PARTIAL, 0)),
        assembler.accept(_event("hello", TranscriptKind.FINAL, 1)),
        assembler.accept(_event("duplicate", TranscriptKind.FINAL, 1)),
        assembler.accept(_event("world", TranscriptKind.PARTIAL, 2, language="en")),
    ]
    transcript = assembler.commit(_commit())

    assert accepted == [True, False, False, True, False, True]
    assert transcript is not None
    assert transcript.text == "hello world"
    assert transcript.final_revision == 2
    assert transcript.language == "en"


def test_discontinuity_starts_new_epoch_and_drops_only_unstable_text() -> None:
    assembler = TranscriptAssembler(capacity_chars=100)
    assembler.accept(_event("stable", TranscriptKind.FINAL, 5, language="en"))
    assembler.accept(_event("discarded", TranscriptKind.PARTIAL, 6))

    assembler.start_recognition_epoch()
    accepted = assembler.accept(_event("new", TranscriptKind.PARTIAL, 0, language="fr"))
    transcript = assembler.commit(_commit())

    assert accepted
    assert assembler.recognition_epoch == 1
    assert transcript is not None
    assert transcript.text == "stable new"
    assert transcript.language == "fr"


def test_acoustic_commit_is_idempotent() -> None:
    assembler = TranscriptAssembler(capacity_chars=100)
    acoustic_commit = _commit()
    assembler.accept(_event("hello", TranscriptKind.FINAL, 0))

    first = assembler.commit(acoustic_commit)
    second = assembler.commit(acoustic_commit)

    assert first is not None
    assert second is first
