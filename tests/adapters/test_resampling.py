import os

import numpy as np
import pytest

from voicepatch.adapters.resampling import LibsamplerateResamplerFactory, SwresampleResamplerFactory
from voicepatch.contracts import AudioFormat, AudioFrame, SampleFormat
from voicepatch.ports import AudioResamplerFactory

NANOSECONDS_PER_SECOND = 1_000_000_000


@pytest.fixture(params=("libsamplerate", "libswresample"))
def factory(request: pytest.FixtureRequest) -> AudioResamplerFactory:
    if request.param == "libsamplerate":
        return LibsamplerateResamplerFactory()
    library = os.getenv("VOICEPATCH_TEST_SWRESAMPLE")
    if not library:
        pytest.skip("set VOICEPATCH_TEST_SWRESAMPLE to a shared library path or auto")
    return SwresampleResamplerFactory(None if library == "auto" else library)


def _signal(sample_rate_hz: int, duration_ms: int = 200) -> np.ndarray:
    sample_count = sample_rate_hz * duration_ms // 1_000
    time = np.arange(sample_count) / sample_rate_hz
    return np.rint(np.sin(2 * np.pi * 440 * time) * 12_000).astype("<i2")


def _frames(
    samples: np.ndarray,
    sample_rate_hz: int,
    chunk_sizes: tuple[int, ...],
    *,
    timestamp_ns: int = 0,
    first_sequence: int = 7,
    discontinuity: bool = False,
) -> tuple[AudioFrame, ...]:
    frames: list[AudioFrame] = []
    offset = 0
    chunk_index = 0
    while offset < len(samples):
        chunk_size = chunk_sizes[chunk_index % len(chunk_sizes)]
        chunk = samples[offset : offset + chunk_size]
        frames.append(
            AudioFrame(
                data=chunk.tobytes(),
                sample_rate_hz=sample_rate_hz,
                channels=1,
                sample_format=SampleFormat.PCM_S16LE,
                timestamp_ns=timestamp_ns + (offset * NANOSECONDS_PER_SECOND) // sample_rate_hz,
                sequence=first_sequence + chunk_index,
                discontinuity=discontinuity and chunk_index == 0,
            )
        )
        offset += len(chunk)
        chunk_index += 1
    return tuple(frames)


def _resample(
    factory: AudioResamplerFactory,
    frames: tuple[AudioFrame, ...],
    output_rate_hz: int,
) -> tuple[AudioFrame, ...]:
    resampler = factory.create(
        AudioFormat(sample_rate_hz=frames[0].sample_rate_hz),
        AudioFormat(sample_rate_hz=output_rate_hz),
    )
    output: list[AudioFrame] = []
    for frame in frames:
        output.extend(resampler.process(frame))
    output.extend(resampler.flush())
    assert resampler.flush() == ()
    return tuple(output)


@pytest.mark.parametrize(
    ("input_rate_hz", "output_rate_hz"),
    [
        (48_000, 16_000),
        (24_000, 16_000),
        (16_000, 24_000),
        (44_100, 16_000),
    ],
)
def test_streaming_resampler_preserves_continuity_and_timeline(
    factory: AudioResamplerFactory,
    input_rate_hz: int,
    output_rate_hz: int,
) -> None:
    samples = _signal(input_rate_hz)[:-1]
    chunked_input = _frames(samples, input_rate_hz, (137, 911, 23, 480))
    single_input = _frames(samples, input_rate_hz, (len(samples),))

    chunked_output = _resample(factory, chunked_input, output_rate_hz)
    single_output = _resample(factory, single_input, output_rate_hz)

    chunked_pcm = b"".join(frame.data for frame in chunked_output)
    single_pcm = b"".join(frame.data for frame in single_output)
    emitted_samples = 0
    for sequence, frame in enumerate(chunked_output, start=7):
        assert frame.timestamp_ns == (emitted_samples * NANOSECONDS_PER_SECOND) // output_rate_hz
        assert frame.sequence == sequence
        emitted_samples += frame.sample_count
    assert chunked_pcm == single_pcm
    assert emitted_samples == len(samples) * output_rate_hz // input_rate_hz


def test_discontinuity_discards_filter_history(factory: AudioResamplerFactory) -> None:
    input_format = AudioFormat(sample_rate_hz=48_000)
    output_format = AudioFormat(sample_rate_hz=16_000)
    resampler = factory.create(input_format, output_format)
    preceding = _frames(_signal(48_000, 40), 48_000, (960,))
    silence = np.zeros(1_920, dtype="<i2")
    discontinuous = _frames(
        silence,
        48_000,
        (960,),
        timestamp_ns=5_000_000_000,
        first_sequence=100,
        discontinuity=True,
    )

    for frame in preceding:
        resampler.process(frame)
    actual = [output for frame in discontinuous for output in resampler.process(frame)]
    actual.extend(resampler.flush())
    expected = _resample(factory, discontinuous, 16_000)

    assert b"".join(frame.data for frame in actual) == b"".join(frame.data for frame in expected)
    assert actual[0].timestamp_ns == 5_000_000_000
    assert actual[0].sequence == 100
    assert actual[0].discontinuity


def test_reset_reopens_stream_and_requires_explicit_timestamp_discontinuity(
    factory: AudioResamplerFactory,
) -> None:
    input_format = AudioFormat(sample_rate_hz=48_000)
    resampler = factory.create(
        input_format,
        AudioFormat(sample_rate_hz=16_000),
    )
    frame = _frames(_signal(48_000, 20), 48_000, (960,))[0]
    unmarked_gap = AudioFrame(
        data=frame.data,
        sample_rate_hz=frame.sample_rate_hz,
        channels=frame.channels,
        sample_format=frame.sample_format,
        timestamp_ns=frame.timestamp_ns + 1_000_000_000,
        sequence=frame.sequence + 1,
    )

    resampler.process(frame)
    with pytest.raises(ValueError, match="timestamp discontinuity"):
        resampler.process(unmarked_gap)
    resampler.flush()
    with pytest.raises(RuntimeError, match="already flushed"):
        resampler.process(frame)
    resampler.reset()

    restarted = resampler.process(frame)

    assert restarted[0].discontinuity


def test_flush_preserves_duration_for_stream_shorter_than_filter(
    factory: AudioResamplerFactory,
) -> None:
    samples = np.array([4_000, 8_000, 4_000, 0, -4_000, -8_000, -4_000], dtype="<i2")
    frames = _frames(samples, 48_000, (2, 1), discontinuity=True)

    output = _resample(factory, frames, 16_000)

    assert sum(frame.sample_count for frame in output) == 2
    assert output[0].timestamp_ns == frames[0].timestamp_ns
    assert output[0].discontinuity


def test_swresample_identity_does_not_load_native_library() -> None:
    audio_format = AudioFormat(sample_rate_hz=16_000)
    resampler = SwresampleResamplerFactory("/missing/libswresample").create(
        audio_format, audio_format
    )
    (frame,) = _frames(_signal(16_000, 20), 16_000, (320,))

    output = resampler.process(frame)

    assert output == (frame,)
