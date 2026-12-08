from typing import Protocol

from voicepatch.contracts import AudioFormat, AudioFrame


class AudioResampler(Protocol):
    def process(self, frame: AudioFrame) -> tuple[AudioFrame, ...]: ...

    def flush(self) -> tuple[AudioFrame, ...]: ...

    def reset(self) -> None: ...


class AudioResamplerFactory(Protocol):
    def create(
        self,
        input_format: AudioFormat,
        output_format: AudioFormat,
    ) -> AudioResampler: ...


__all__ = ("AudioResampler", "AudioResamplerFactory")
