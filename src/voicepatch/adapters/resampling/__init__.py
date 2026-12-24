from importlib import import_module
from typing import TYPE_CHECKING

from .swresample import SwresampleResamplerFactory

if TYPE_CHECKING:
    from .libsamplerate import (
        LibsamplerateResampler,
        LibsamplerateResamplerFactory,
        ResamplingQuality,
    )


def __getattr__(name: str) -> object:
    if name in {"LibsamplerateResampler", "LibsamplerateResamplerFactory", "ResamplingQuality"}:
        return getattr(import_module(".libsamplerate", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = (
    "LibsamplerateResampler",
    "LibsamplerateResamplerFactory",
    "ResamplingQuality",
    "SwresampleResamplerFactory",
)
