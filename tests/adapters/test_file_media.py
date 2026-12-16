import asyncio
import wave
from pathlib import Path

import pytest

from voicepatch.adapters.media import FileMediaTiming, FileMediaTransport
from voicepatch.contracts import AudioFrame, SampleFormat
from voicepatch.testing import ManualClock


def _write_wave(path: Path, pcm: bytes, sample_rate_hz: int = 16_000) -> None:
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate_hz)
        writer.writeframes(pcm)


async def _collect(transport: FileMediaTransport) -> tuple[AudioFrame, ...]:
    return tuple([frame async for frame in transport.incoming_audio()])


@pytest.mark.asyncio
async def test_accelerated_input_has_repeatable_bounded_timeline(tmp_path: Path) -> None:
    input_path = tmp_path / "input.wav"
    pcm = bytes(range(256)) * 5
    _write_wave(input_path, pcm)
    first = FileMediaTransport(input_path, tmp_path / "first.wav", trailing_silence_ms=20)
    second = FileMediaTransport(input_path, tmp_path / "second.wav", trailing_silence_ms=20)

    first_frames = await _collect(first)
    second_frames = await _collect(second)

    assert first_frames == second_frames
    assert [frame.sequence for frame in first_frames] == [0, 1, 2]
    assert [frame.timestamp_ns for frame in first_frames] == [0, 20_000_000, 40_000_000]
    assert [frame.sample_count for frame in first_frames] == [320, 320, 320]
    assert first_frames[-1].data == bytes(640)


@pytest.mark.asyncio
async def test_output_is_captured_as_wave(tmp_path: Path) -> None:
    input_path = tmp_path / "input.wav"
    output_path = tmp_path / "output.wav"
    _write_wave(input_path, bytes(640))
    transport = FileMediaTransport(input_path, output_path)
    frame = AudioFrame(
        data=b"\x01\x02" * 480,
        sample_rate_hz=24_000,
        channels=1,
        sample_format=SampleFormat.PCM_S16LE,
        timestamp_ns=0,
        sequence=0,
    )

    await transport.send_audio(frame)
    await transport.break_playback()
    await transport.aclose()

    with wave.open(str(output_path), "rb") as reader:
        assert reader.getframerate() == 24_000
        assert reader.getnchannels() == 1
        assert reader.getsampwidth() == 2
        assert reader.readframes(reader.getnframes()) == frame.data
    assert transport.output_sample_count == 480
    assert transport.break_count == 1


@pytest.mark.asyncio
async def test_realtime_input_waits_for_frame_timestamps(tmp_path: Path) -> None:
    input_path = tmp_path / "input.wav"
    _write_wave(input_path, bytes(1_280))
    clock = ManualClock(initial_ns=1_000_000_000)
    transport = FileMediaTransport(
        input_path,
        tmp_path / "output.wav",
        timing=FileMediaTiming.REALTIME,
        clock=clock,
    )
    frames = transport.incoming_audio()

    first = await anext(frames)
    second_pending: asyncio.Future[AudioFrame] = asyncio.ensure_future(anext(frames))
    await asyncio.sleep(0)
    clock.advance_ns(20_000_000)
    second = await second_pending
    with pytest.raises(StopAsyncIteration):
        await anext(frames)
    await transport.aclose()

    assert first.timestamp_ns == 0
    assert second.timestamp_ns == 20_000_000


@pytest.mark.asyncio
async def test_realtime_output_preserves_audio_pacing(tmp_path: Path) -> None:
    input_path = tmp_path / "input.wav"
    _write_wave(input_path, bytes(640))
    clock = ManualClock()
    transport = FileMediaTransport(
        input_path,
        tmp_path / "output.wav",
        timing=FileMediaTiming.REALTIME,
        clock=clock,
    )
    first = AudioFrame(
        data=bytes(960),
        sample_rate_hz=24_000,
        channels=1,
        sample_format=SampleFormat.PCM_S16LE,
        timestamp_ns=0,
        sequence=0,
    )
    second = AudioFrame(
        data=bytes(960),
        sample_rate_hz=24_000,
        channels=1,
        sample_format=SampleFormat.PCM_S16LE,
        timestamp_ns=20_000_000,
        sequence=1,
    )

    await transport.send_audio(first)
    second_pending = asyncio.create_task(transport.send_audio(second))
    await asyncio.sleep(0)
    assert not second_pending.done()
    clock.advance_ns(20_000_000)
    await second_pending
    await transport.aclose()

    assert transport.output_sample_count == 960
