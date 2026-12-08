import pytest

from voicepatch.contracts import AudioFrame, SampleFormat


def test_audio_frame_reports_sample_count() -> None:
    frame = AudioFrame(
        data=b"\x00\x00" * 320,
        sample_rate_hz=16_000,
        channels=1,
        sample_format=SampleFormat.PCM_S16LE,
        timestamp_ns=20_000_000,
        sequence=1,
    )

    assert frame.sample_count == 320


@pytest.mark.parametrize(
    ("data", "channels"),
    [
        (b"\x00", 1),
        (b"\x00\x00", 2),
    ],
)
def test_audio_frame_rejects_noncanonical_data(data: bytes, channels: int) -> None:
    with pytest.raises(ValueError):
        AudioFrame(
            data=data,
            sample_rate_hz=16_000,
            channels=channels,
            sample_format=SampleFormat.PCM_S16LE,
            timestamp_ns=0,
            sequence=0,
        )
