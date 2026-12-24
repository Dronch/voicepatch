import ctypes
import os
import sys
import weakref
from ctypes.util import find_library

from voicepatch.contracts import AudioFormat
from voicepatch.ports import AudioResampler

from ._stream import IdentityResampler, StreamingPcmResampler

_AV_CHANNEL_ORDER_NATIVE = 1
_AV_CH_FRONT_CENTER = 1 << 2
_AV_SAMPLE_FMT_S16 = 1
_MAX_C_INT = (1 << 31) - 1
_DRAIN_MARGIN_OUTPUT_SAMPLES = 64
_SUPPORTED_ABI_MAJORS = (4, 5, 6, 7)


class _AVChannelLayout(ctypes.Structure):
    _fields_ = [
        ("order", ctypes.c_int),
        ("nb_channels", ctypes.c_int),
        ("mask", ctypes.c_uint64),
        ("opaque", ctypes.c_void_p),
    ]


def _check(result: int, operation: str) -> int:
    if result < 0:
        raise RuntimeError(f"libswresample {operation} failed ({result})")
    return result


def _load_library(path: str | os.PathLike[str] | None) -> ctypes.CDLL:
    if sys.byteorder != "little":
        raise RuntimeError("libswresample PCM S16LE requires a little-endian host")
    library_path = os.fspath(path) if path is not None else find_library("swresample")
    if not library_path:
        raise RuntimeError("libswresample was not found; supply a shared library path")
    library = ctypes.CDLL(library_path)
    library.swresample_version.argtypes = []
    library.swresample_version.restype = ctypes.c_uint
    major = library.swresample_version() >> 16
    if major not in _SUPPORTED_ABI_MAJORS:
        raise RuntimeError(f"unsupported libswresample ABI major {major}; expected 4 through 7")
    library.swr_alloc_set_opts2.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(_AVChannelLayout),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(_AVChannelLayout),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    library.swr_alloc_set_opts2.restype = ctypes.c_int
    library.swr_init.argtypes = [ctypes.c_void_p]
    library.swr_init.restype = ctypes.c_int
    library.swr_get_out_samples.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.swr_get_out_samples.restype = ctypes.c_int
    library.swr_convert.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int,
    ]
    library.swr_convert.restype = ctypes.c_int
    library.swr_free.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    library.swr_free.restype = None
    return library


def _free_context(library: ctypes.CDLL, context: ctypes.c_void_p) -> None:
    library.swr_free(ctypes.byref(context))


class _SwrContext:
    def __init__(self, library: ctypes.CDLL, input_rate_hz: int, output_rate_hz: int) -> None:
        self._library = library
        self._context = ctypes.c_void_p()
        mono = _AVChannelLayout(_AV_CHANNEL_ORDER_NATIVE, 1, _AV_CH_FRONT_CENTER, None)
        _check(
            library.swr_alloc_set_opts2(
                ctypes.byref(self._context),
                ctypes.byref(mono),
                _AV_SAMPLE_FMT_S16,
                output_rate_hz,
                ctypes.byref(mono),
                _AV_SAMPLE_FMT_S16,
                input_rate_hz,
                0,
                None,
            ),
            "context allocation",
        )
        self._release = weakref.finalize(self, _free_context, library, self._context)
        try:
            _check(library.swr_init(self._context), "initialization")
        except RuntimeError:
            self.close()
            raise

    def convert(self, data: bytes) -> bytes:
        return self._convert((ctypes.c_char_p * 1)(data), len(data) // 2)

    def convert_tail(self, padding_samples: int, output_samples: int) -> bytes:
        # A null-input drain can emit nothing for streams shorter than the filter.
        if padding_samples > _MAX_C_INT:
            raise ValueError("too many padding samples for libswresample flush")
        return self._convert(
            (ctypes.c_char_p * 1)(bytes(padding_samples * 2)),
            padding_samples,
            output_samples,
        )

    def _convert(
        self,
        input_planes: ctypes.Array[ctypes.c_char_p],
        input_samples: int,
        output_samples: int | None = None,
    ) -> bytes:
        if input_samples > _MAX_C_INT:
            raise ValueError("too many PCM samples for one libswresample operation")
        capacity = (
            _check(self._library.swr_get_out_samples(self._context, input_samples), "output sizing")
            if output_samples is None
            else output_samples
        )
        if capacity > _MAX_C_INT:
            raise ValueError("too many output samples for one libswresample operation")
        output = ctypes.create_string_buffer(capacity * 2)
        output_planes = (ctypes.c_void_p * 1)(ctypes.addressof(output))
        count = _check(
            self._library.swr_convert(
                self._context, output_planes, capacity, input_planes, input_samples
            ),
            "conversion",
        )
        return ctypes.string_at(ctypes.addressof(output), count * 2)

    def close(self) -> None:
        self._release()


class _SwresampleResampler(StreamingPcmResampler):
    def __init__(
        self, library: ctypes.CDLL, input_format: AudioFormat, output_format: AudioFormat
    ) -> None:
        super().__init__(input_format, output_format)
        self._library = library
        self._context: _SwrContext | None = None

    def _convert(self, data: bytes) -> bytes:
        if self._context is None:
            self._context = _SwrContext(
                self._library, self._input_format.sample_rate_hz, self._output_format.sample_rate_hz
            )
        return self._context.convert(data)

    def _drain(self, remaining_samples: int) -> bytes:
        try:
            if self._context is None or remaining_samples <= 0:
                return b""
            input_rate = self._input_format.sample_rate_hz
            output_rate = self._output_format.sample_rate_hz
            padding_samples = (
                (remaining_samples + _DRAIN_MARGIN_OUTPUT_SAMPLES) * input_rate + output_rate - 1
            ) // output_rate
            return self._context.convert_tail(padding_samples, remaining_samples)
        finally:
            self._reset_native()

    def _reset_native(self) -> None:
        if self._context is not None:
            self._context.close()
            self._context = None


class SwresampleResamplerFactory:
    def __init__(self, library_path: str | os.PathLike[str] | None = None) -> None:
        self._library_path = library_path
        self._library: ctypes.CDLL | None = None

    def create(self, input_format: AudioFormat, output_format: AudioFormat) -> AudioResampler:
        if input_format == output_format:
            return IdentityResampler(input_format)
        if max(input_format.sample_rate_hz, output_format.sample_rate_hz) > _MAX_C_INT:
            raise ValueError("sample rate is out of range for libswresample")
        if self._library is None:
            self._library = _load_library(self._library_path)
        return _SwresampleResampler(self._library, input_format, output_format)


__all__ = ("SwresampleResamplerFactory",)
