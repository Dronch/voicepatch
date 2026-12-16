from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from examples.local.providers import EnergyVADProvider, ScriptedSTTProvider, ToneTTSProvider

from voicepatch.artifacts import ArtifactStore, load_artifact_manifest
from voicepatch.ports import STTProvider, TTSProvider, VADProvider


@dataclass(frozen=True, slots=True)
class SpeechProviders:
    vad: VADProvider
    stt: STTProvider
    tts: TTSProvider


def create_speech_providers(environ: Mapping[str, str]) -> SpeechProviders:
    profile = environ.get("VOICEPATCH_SPEECH_PROFILE", "fake")
    if profile == "fake":
        return _fake_providers(environ)
    if profile == "real":
        return _real_providers(environ)
    raise ValueError("VOICEPATCH_SPEECH_PROFILE must be 'fake' or 'real'")


def _fake_providers(environ: Mapping[str, str]) -> SpeechProviders:
    amplitude_threshold = _positive_int(environ, "VOICEPATCH_LOCAL_VAD_AMPLITUDE", 350)
    return SpeechProviders(
        vad=EnergyVADProvider(amplitude_threshold),
        stt=ScriptedSTTProvider(
            environ.get("VOICEPATCH_LOCAL_TRANSCRIPT", "Hello from local speech"),
            amplitude_threshold,
            _positive_int(environ, "VOICEPATCH_LOCAL_STT_SILENCE_MS", 300),
        ),
        tts=ToneTTSProvider(_positive_int(environ, "VOICEPATCH_LOCAL_TONE_DURATION_MS", 1_800)),
    )


def _real_providers(environ: Mapping[str, str]) -> SpeechProviders:
    from voicepatch.adapters.stt import (  # noqa: PLC0415
        SHERPA_STREAMING_ZIPFORMER_EN_MANIFEST_PATH,
        SherpaSTTProvider,
    )
    from voicepatch.adapters.tts import (  # noqa: PLC0415
        KOKORO_82M_V1_MANIFEST_PATH,
        KokoroTTSProvider,
    )
    from voicepatch.adapters.vad import (  # noqa: PLC0415
        SILERO_VAD_V6_3_MANIFEST_PATH,
        SileroVADProvider,
    )

    try:
        cache_directory = Path(environ["VOICEPATCH_ARTIFACT_CACHE"])
    except KeyError as error:
        raise ValueError(
            "VOICEPATCH_ARTIFACT_CACHE is required for the real speech profile"
        ) from error
    store = ArtifactStore(cache_directory)
    vad = _paths_by_id(store, SILERO_VAD_V6_3_MANIFEST_PATH)
    stt = _paths_by_id(store, SHERPA_STREAMING_ZIPFORMER_EN_MANIFEST_PATH)
    tts = _paths_by_id(store, KOKORO_82M_V1_MANIFEST_PATH)
    return SpeechProviders(
        vad=SileroVADProvider(
            vad["silero-vad-v6.3-onnx"],
            thread_count=_positive_int(environ, "VOICEPATCH_REAL_VAD_THREADS", 1),
        ),
        stt=SherpaSTTProvider(
            encoder_path=stt["encoder"],
            decoder_path=stt["decoder"],
            joiner_path=stt["joiner"],
            tokens_path=stt["tokens"],
            thread_count=_positive_int(environ, "VOICEPATCH_REAL_STT_THREADS", 1),
        ),
        tts=KokoroTTSProvider(
            model_path=tts["model"],
            voices_path=tts["voices"],
            voice_map_path=tts["voice-map"],
            tokens_path=tts["tokens"],
            lexicon_path=tts["lexicon"],
            thread_count=_positive_int(environ, "VOICEPATCH_REAL_TTS_THREADS", 4),
        ),
    )


def _paths_by_id(store: ArtifactStore, manifest_path: Path) -> dict[str, Path]:
    artifacts = store.require(load_artifact_manifest(manifest_path))
    return {artifact.descriptor.artifact_id: artifact.path for artifact in artifacts}


def _positive_int(environ: Mapping[str, str], name: str, default: int) -> int:
    value = int(environ.get(name, default))
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


__all__ = ("SpeechProviders", "create_speech_providers")
