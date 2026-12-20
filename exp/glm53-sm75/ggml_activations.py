"""Diagnostic path for matching llama.cpp CPU input rounding. Not for deployment."""
import ctypes as ct
import numpy as np

from parity import Native


class Rounded(Native):
    def __init__(self, cuda, directory):
        super().__init__(cuda)
        base = ct.CDLL(str((directory/"libggml-base.so").resolve()), mode=ct.RTLD_GLOBAL)
        cpu = ct.CDLL(str((directory/"libggml-cpu.so").resolve()))
        self.codecs = {}
        for tag, group, size in [("0", 32, 34), ("K", 256, 292)]:
            encode = getattr(cpu, "quantize_row_q8_" + tag)
            decode = getattr(base, "dequantize_row_q8_" + tag)
            f32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
            u8 = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
            encode.argtypes = [f32, u8, ct.c_int64]
            decode.argtypes = [u8, f32, ct.c_int64]
            encode.restype = decode.restype = None
            self.codecs[tag] = encode, decode, group, size

    def matmul(self, raw, kind, x, rank):
        encode, decode, group, size = self.codecs["0" if kind == 8 else "K"]
        if x.shape[-1] % group:
            raise ValueError("invalid activation width")
        buf = np.empty(x.size//group*size, np.uint8)
        rounded = np.empty(x.shape, np.float32)
        encode(np.ascontiguousarray(x), buf, x.size)
        decode(buf, rounded, x.size)
        return super().matmul(raw, kind, rounded, rank)
