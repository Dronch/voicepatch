import asyncio
from fractions import Fraction

import pytest

from voicepatch.audio import (
    AudioFrameTooLarge,
    AudioPreRollBuffer,
    AudioQueueClosed,
    InboundAudioQueue,
)
from voicepatch.contracts import AudioFormat, AudioFrame, SampleFormat

AUDIO_FORMAT = AudioFormat(sample_rate_hz=16_000)


def _frame(sequence: int, sample_count: int = 320) -> AudioFrame:
    return AudioFrame(
        data=b"\x00\x00" * sample_count,
        sample_rate_hz=AUDIO_FORMAT.sample_rate_hz,
        channels=AUDIO_FORMAT.channels,
        sample_format=SampleFormat.PCM_S16LE,
        timestamp_ns=sequence * 20_000_000,
        sequence=sequence,
    )


def test_inbound_audio_overflow_reports_loss_and_marks_first_retained_frame() -> None:
    queue = InboundAudioQueue(AUDIO_FORMAT, capacity_ms=40)
    queue.put(_frame(0))
    queue.put(_frame(1))

    dropped = queue.put(_frame(2))
    queued_duration = queue.queued_duration_ms
    retained = queue.get_nowait()
    final = queue.get_nowait()

    assert dropped.frame_count == 1
    assert dropped.sample_count == 320
    assert dropped.duration_ms == Fraction(20)
    assert queued_duration == Fraction(40)
    assert retained.sequence == 1
    assert retained.discontinuity is True
    assert final == _frame(2)


def test_inbound_audio_rejects_frame_larger_than_capacity_without_mutation() -> None:
    queue = InboundAudioQueue(AUDIO_FORMAT, capacity_ms=20)

    with pytest.raises(AudioFrameTooLarge):
        queue.put(_frame(0, sample_count=321))

    assert queue.qsize() == 0
    assert queue.queued_sample_count == 0


@pytest.mark.asyncio
async def test_inbound_audio_close_wakes_blocked_consumer() -> None:
    queue = InboundAudioQueue(AUDIO_FORMAT, capacity_ms=20)
    consumer = asyncio.create_task(queue.get())
    await asyncio.sleep(0)

    queue.close()

    with pytest.raises(AudioQueueClosed):
        await consumer


def test_pre_roll_keeps_only_the_newest_bounded_audio() -> None:
    buffer = AudioPreRollBuffer(AUDIO_FORMAT, capacity_ms=40)

    for sequence in range(3):
        buffer.append(_frame(sequence))

    assert [frame.sequence for frame in buffer.frames()] == [1, 2]
    assert buffer.duration_ms == Fraction(40)
