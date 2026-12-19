#!/usr/bin/env python3
"""
Fast zero-PyTorch GGUF -> .q4iq weight packer for qwen4_fast_iq (RTX 3090 sm_86 / RTX 4070 sm_89 / RTX 5090 sm_120).

Converts ISTA-DASLab / Unsloth Qwen4-35B-A3B GGUF weights (e.g. GSQ-RCO-IQ3_XXS, IQ3_S, UD-IQ4_XS, UD-Q4_K_XL)
into a single 64-byte-aligned flat binary (.q4iq) with ZERO re-quantization loss:
  - Keeps EVERY quantized tensor (IQ1_M..IQ3_S, IQ4_XS, Q4_K..Q6_K, Q8_0, BF16, F32) byte-exact.
  - Strips blk.40.* (MTP layer) -> 14.01 GiB trunk for GSQ-RCO-IQ3_XXS.
  - Packs each layer's 256 experts into contiguous per-expert blobs [gate_e | up_e | down_e] so
    the engine can place 100% of experts in VRAM (3090 24GB / 4090 / 16GB / 5090) OR hot experts
    in VRAM + cold tail in zero-copy UVA pinned RAM (4070 12GB) using one unified pointer table.
  - Optionally packs RadixArk/Qwen4-35B-A3B-Dflash2 into compact Q4_0 (~165 MiB GPU) or Q8_0 (~300 MiB GPU).
  - Optionally packs refusal control vector (qwen4-35b-a3b-cvec-nht.gguf) into unit directions + scales.
"""
import argparse
import json
import mmap
import os
import re
import struct
import time
import numpy as np

Q4IQ_MAGIC   = 0x31514934514E434E
Q4IQ_VERSION = 1

GGML_F32     = 0
GGML_F16     = 1
GGML_Q4_0    = 2
GGML_Q8_0    = 8
GGML_Q4_K    = 12
GGML_Q5_K    = 13
GGML_Q6_K    = 14
GGML_IQ2_XXS = 16
GGML_IQ2_XS  = 17
GGML_IQ3_XXS = 18
GGML_IQ1_S   = 19
GGML_IQ4_NL  = 20
GGML_IQ3_S   = 21
GGML_IQ2_S   = 22
GGML_IQ4_XS  = 23
GGML_I64     = 27
GGML_IQ1_M   = 29
GGML_BF16    = 30

SUPPORTED_QUANT_TYPES = {
    GGML_Q8_0, GGML_Q4_0, GGML_IQ4_NL, GGML_IQ4_XS,
    GGML_Q4_K, GGML_Q5_K, GGML_Q6_K,
    GGML_IQ3_S, GGML_IQ3_XXS, GGML_IQ2_S, GGML_IQ2_XS, GGML_IQ2_XXS, GGML_IQ1_M,
}
SUPPORTED_DENSE_TYPES = SUPPORTED_QUANT_TYPES | {GGML_F32, GGML_BF16}
DEQUANT_TO_BF16_TYPES = frozenset({
    GGML_F32, GGML_F16, GGML_BF16, GGML_Q8_0, GGML_Q4_0, GGML_IQ4_NL,
    GGML_IQ4_XS, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K,
})

GGML_INFO = {
    0:  ("F32",     1,   4),
    1:  ("F16",     1,   2),
    2:  ("Q4_0",    32,  18),
    3:  ("Q4_1",    32,  20),
    6:  ("Q5_0",    32,  22),
    7:  ("Q5_1",    32,  24),
    8:  ("Q8_0",    32,  34),
    10: ("Q2_K",    256, 84),
    11: ("Q3_K",    256, 110),
    12: ("Q4_K",    256, 144),
    13: ("Q5_K",    256, 176),
    14: ("Q6_K",    256, 210),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS",  256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S",   256, 50),
    20: ("IQ4_NL",  32,  18),
    21: ("IQ3_S",   256, 110),
    22: ("IQ2_S",   256, 82),
    23: ("IQ4_XS",  256, 136),
    27: ("I64",     1,   8),
    29: ("IQ1_M",   256, 56),
    30: ("BF16",    1,   2),
}


def align64(x: int) -> int:
    return (x + 63) & ~63


KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def f32_to_bf16_bytes(x: np.ndarray) -> bytes:
    """IEEE-754 round-to-nearest-even FP32 -> BF16 raw bytes."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rb = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    bf16 = np.where(is_nan, (u >> np.uint32(16)) | np.uint32(0x0040), (u + rb) >> np.uint32(16)).astype(np.uint16)
    return bf16.tobytes()


def dequant_ggml_blocks_f32(raw_u8: np.ndarray, ggml_type: int) -> np.ndarray:
    """Exact pure-NumPy GGML dequantizer returning flat float32 array."""
    if ggml_type == GGML_F32:
        return raw_u8.view(np.float32).copy()
    if ggml_type == GGML_F16:
        return raw_u8.view(np.float16).astype(np.float32)
    if ggml_type == GGML_BF16:
        u32 = raw_u8.view(np.uint16).astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32)
    if ggml_type == GGML_Q8_0:
        b = raw_u8.reshape(-1, 34)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        qs = b[:, 2:].view(np.int8).astype(np.float32)
        return (d * qs).reshape(-1)
    if ggml_type == GGML_Q4_0:
        b = raw_u8.reshape(-1, 18)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        qs = b[:, 2:]
        lo = (qs & 0x0F).astype(np.float32) - 8.0
        hi = (qs >> 4).astype(np.float32) - 8.0
        return (d * np.concatenate([lo, hi], axis=1)).reshape(-1)
    if ggml_type == GGML_IQ4_NL:
        b = raw_u8.reshape(-1, 18)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        qs = b[:, 2:]
        lo = KVALUES_IQ4NL[qs & 0x0F]
        hi = KVALUES_IQ4NL[qs >> 4]
        return (d * np.concatenate([lo, hi], axis=1)).reshape(-1)
    if ggml_type == GGML_IQ4_XS:
        b = raw_u8.reshape(-1, 136)
        nb = b.shape[0]
        d = b[:, :2].copy().view(np.float16).astype(np.float32).reshape(nb, 1)
        sh = b[:, 2:4].copy().view(np.uint16).reshape(nb)
        sl = b[:, 4:8]
        qs = b[:, 8:]
        out = np.empty((nb, 8, 32), dtype=np.float32)
        for sub8 in range(8):
            ls = ((sl[:, sub8 >> 1] >> ((sub8 & 1) << 2)) & 0x0F) | (((sh >> (2 * sub8)) & 0x03) << 4)
            dw = d * (ls.astype(np.float32) - 32.0)[:, None]
            qsub = qs[:, sub8 * 16:(sub8 + 1) * 16]
            out[:, sub8, :16] = dw * KVALUES_IQ4NL[qsub & 0x0F]
            out[:, sub8, 16:] = dw * KVALUES_IQ4NL[qsub >> 4]
        return out.reshape(-1)
    if ggml_type == GGML_Q4_K:
        b = raw_u8.reshape(-1, 144)
        nb = b.shape[0]
        dm = b[:, :4].copy().view(np.float16).astype(np.float32).reshape(nb, 2)
        d, dmin = dm[:, 0:1], dm[:, 1:2]
        sc_b = b[:, 4:16]
        qs = b[:, 16:]
        out = np.empty((nb, 8, 32), dtype=np.float32)
        for sub8 in range(8):
            if sub8 < 4:
                sc = (sc_b[:, sub8] & 63).astype(np.float32)[:, None]
                m = (sc_b[:, sub8 + 4] & 63).astype(np.float32)[:, None]
            else:
                sc = ((sc_b[:, sub8 + 4] & 0x0F) | ((sc_b[:, sub8 - 4] >> 6) << 4)).astype(np.float32)[:, None]
                m = ((sc_b[:, sub8 + 4] >> 4) | ((sc_b[:, sub8] >> 6) << 4)).astype(np.float32)[:, None]
            chunk = sub8 >> 1
            shift = (sub8 & 1) * 4
            q = ((qs[:, chunk * 32:(chunk + 1) * 32] >> shift) & 0x0F).astype(np.float32)
            out[:, sub8, :] = (d * sc) * q - (dmin * m)
        return out.reshape(-1)
    if ggml_type == GGML_Q5_K:
        b = raw_u8.reshape(-1, 176)
        nb = b.shape[0]
        dm = b[:, :4].copy().view(np.float16).astype(np.float32).reshape(nb, 2)
        d, dmin = dm[:, 0:1], dm[:, 1:2]
        sc_b = b[:, 4:16]
        qh = b[:, 16:48]
        qs = b[:, 48:]
        out = np.empty((nb, 8, 32), dtype=np.float32)
        for sub8 in range(8):
            if sub8 < 4:
                sc = (sc_b[:, sub8] & 63).astype(np.float32)[:, None]
                m = (sc_b[:, sub8 + 4] & 63).astype(np.float32)[:, None]
            else:
                sc = ((sc_b[:, sub8 + 4] & 0x0F) | ((sc_b[:, sub8 - 4] >> 6) << 4)).astype(np.float32)[:, None]
                m = ((sc_b[:, sub8 + 4] >> 4) | ((sc_b[:, sub8] >> 6) << 4)).astype(np.float32)[:, None]
            chunk = sub8 >> 1
            shift = (sub8 & 1) * 4
            lo = (qs[:, chunk * 32:(chunk + 1) * 32] >> shift) & 0x0F
            hi = ((qh >> sub8) & 1) << 4
            q = (lo | hi).astype(np.float32)
            out[:, sub8, :] = (d * sc) * q - (dmin * m)
        return out.reshape(-1)
    if ggml_type == GGML_Q6_K:
        b = raw_u8.reshape(-1, 210)
        nb = b.shape[0]
        ql = b[:, :128]
        qh = b[:, 128:192]
        scales = b[:, 192:208].view(np.int8).astype(np.float32)
        d = b[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(nb, 1)
        out = np.empty((nb, 8, 32), dtype=np.float32)
        for sub8 in range(8):
            ip = sub8 >> 2
            qg = sub8 & 3
            ql_off = 64 * ip + 32 * (qg & 1)
            ql_sh = 4 if qg >= 2 else 0
            qh_off = 32 * ip
            qh_sh = 2 * qg
            lo = (ql[:, ql_off:ql_off + 32] >> ql_sh) & 0x0F
            hi = ((qh[:, qh_off:qh_off + 32] >> qh_sh) & 0x03) << 4
            q = (lo | hi).astype(np.int32) - 32
            out[:, sub8, :16] = (d * scales[:, 2 * sub8:2 * sub8 + 1]) * q[:, :16]
            out[:, sub8, 16:] = (d * scales[:, 2 * sub8 + 1:2 * sub8 + 2]) * q[:, 16:]
        return out.reshape(-1)
    raise ValueError(f"Unsupported GGML type {ggml_type} ({GGML_INFO.get(ggml_type)}) for BF16 dequantization")


def gguf_tensor_to_bf16_chunks(mv: memoryview, ggml_type: int, c_shape):
    """Return list of raw BF16 chunks (zero-copy pass-through when already GGML_BF16)."""
    if ggml_type == GGML_BF16:
        return [mv]
    _, bs, nb = GGML_INFO[ggml_type]
    raw = np.frombuffer(mv, dtype=np.uint8)
    total_blocks = raw.size // nb
    # Stream in chunks (~8M elements -> 16 MiB BF16) to keep peak host RAM tiny on 16 GB laptops
    blocks_per_chunk = max(1, (8 * 1024 * 1024) // bs)
    chunks = []
    for b0 in range(0, total_blocks, blocks_per_chunk):
        b1 = min(total_blocks, b0 + blocks_per_chunk)
        f32 = dequant_ggml_blocks_f32(raw[b0 * nb:b1 * nb], ggml_type)
        chunks.append(f32_to_bf16_bytes(f32))
    mv.release()
    return chunks


class GGUFReaderFast:
    """Minimal zero-dependency mmap GGUF v3 reader for one shard."""
    def __init__(self, path: str, shard_index: int = 0):
        self.path = str(path)
        self.shard_index = int(shard_index)
        if not os.path.isfile(self.path):
            raise ValueError(f"GGUF file not found: {self.path}")
        self.file_size = os.path.getsize(self.path)
        if self.file_size < 24:
            raise ValueError(f"GGUF file too small: {self.path}")
        self.f = open(self.path, "rb")
        try:
            self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            self.f.close()
            raise
        self.kv = {}
        self.tensors = {}
        self.tensor_table = {}
        self.data_start = 0
        self.alignment = 32
        self.split_no = None
        self.split_count = None
        self.split_tensors = None
        try:
            self._parse()
        except Exception:
            try:
                self.mm.close()
            finally:
                self.f.close()
            raise

    def _read_str(self, off):
        if off < 0 or off + 8 > self.file_size:
            raise ValueError(f"truncated GGUF string offset in {self.path}")
        l = struct.unpack_from("<Q", self.mm, off)[0]
        off += 8
        if l > self.file_size - off:
            raise ValueError(f"truncated GGUF string in {self.path}")
        return self.mm[off:off + l].decode("utf-8", errors="replace"), off + l

    def _read_val(self, off, vt, store=True):
        if vt == 0:  return struct.unpack_from("<B", self.mm, off)[0], off + 1
        if vt == 1:  return struct.unpack_from("<b", self.mm, off)[0], off + 1
        if vt == 2:  return struct.unpack_from("<H", self.mm, off)[0], off + 2
        if vt == 3:  return struct.unpack_from("<h", self.mm, off)[0], off + 2
        if vt == 4:  return struct.unpack_from("<I", self.mm, off)[0], off + 4
        if vt == 5:  return struct.unpack_from("<i", self.mm, off)[0], off + 4
        if vt == 6:  return struct.unpack_from("<f", self.mm, off)[0], off + 4
        if vt == 7:  return bool(self.mm[off]), off + 1
        if vt == 8:  return self._read_str(off)
        if vt == 10: return struct.unpack_from("<Q", self.mm, off)[0], off + 8
        if vt == 11: return struct.unpack_from("<q", self.mm, off)[0], off + 8
        if vt == 12: return struct.unpack_from("<d", self.mm, off)[0], off + 8
        if vt == 9:
            et, n = struct.unpack_from("<IQ", self.mm, off)
            off += 12
            if not store and et in (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12):
                sz = {0:1, 1:1, 7:1, 2:2, 3:2, 4:4, 5:4, 6:4, 10:8, 11:8, 12:8}[et]
                return None, off + sz * n
            if store and et in (4, 5, 6, 10, 11) and n <= 1024:
                fmt = {4:"I", 5:"i", 6:"f", 10:"Q", 11:"q"}[et]
                vals = list(struct.unpack_from(f"<{n}{fmt}", self.mm, off))
                return vals, off + struct.calcsize(f"<{n}{fmt}")
            vals = [] if store else None
            for _ in range(n):
                v, off = self._read_val(off, et, store=store)
                if store:
                    vals.append(v)
            return vals, off
        raise ValueError(f"Unknown GGUF value type {vt}")

    def _parse(self):
        if self.mm[:4] != b"GGUF":
            raise ValueError(f"Not a GGUF file: {self.path}")
        ver, n_tensors, n_kv = struct.unpack_from("<IQQ", self.mm, 4)
        if ver != 3:
            raise ValueError(f"Unsupported GGUF version {ver} in {self.path}")
        off = 24
        for _ in range(n_kv):
            k, off = self._read_str(off)
            if off + 4 > self.file_size:
                raise ValueError(f"truncated GGUF KV in {self.path}")
            vt = struct.unpack_from("<I", self.mm, off)[0]
            off += 4
            keep = not k.startswith("tokenizer.")
            val, off = self._read_val(off, vt, store=keep)
            if off > self.file_size:
                raise ValueError(f"truncated GGUF KV value in {self.path}")
            if keep:
                self.kv[k] = val
        align = int(self.kv.get("general.alignment", 32))
        if align <= 0 or (align & (align - 1)) != 0:
            raise ValueError(f"invalid general.alignment={align} in {self.path}")
        self.alignment = align
        self.split_no = self.kv.get("split.no")
        self.split_count = self.kv.get("split.count")
        self.split_tensors = self.kv.get("split.tensors.count")
        for key, val in (("split.no", self.split_no), ("split.count", self.split_count),
                         ("split.tensors.count", self.split_tensors)):
            if val is not None and (not isinstance(val, int) or val < 0):
                raise ValueError(f"invalid {key}={val!r} in {self.path}")
        t_infos = []
        for _ in range(n_tensors):
            name, off = self._read_str(off)
            if off + 4 > self.file_size:
                raise ValueError(f"truncated GGUF tensor info in {self.path}")
            nd = struct.unpack_from("<I", self.mm, off)[0]
            off += 4
            if nd == 0 or nd > 8 or off + 8 * nd + 12 > self.file_size:
                raise ValueError(f"invalid GGUF tensor dims in {self.path} for {name}")
            dims = struct.unpack_from(f"<{nd}Q", self.mm, off)
            off += 8 * nd
            tt, toff = struct.unpack_from("<IQ", self.mm, off)
            off += 12
            t_infos.append((name, dims, tt, toff))
        self.data_start = (off + align - 1) & ~(align - 1)
        if self.data_start > self.file_size:
            raise ValueError(f"GGUF data start {self.data_start} past EOF {self.file_size} in {self.path}")
        for name, dims, tt, toff in t_infos:
            if tt not in GGML_INFO:
                raise ValueError(f"unknown GGML type {tt} for {name} in {self.path}")
            _, bs, nb = GGML_INFO[tt]
            numel = 1
            for d in dims:
                numel *= int(d)
            if bs <= 0 or numel % bs != 0 or int(dims[0]) % bs != 0 or any(int(d) <= 0 for d in dims):
                raise ValueError(f"invalid numel {numel} for block size {bs}: {name} in {self.path}")
            nbytes = (numel // bs) * nb
            abs_off = self.data_start + int(toff)
            if abs_off % align != 0:
                raise ValueError(f"misaligned tensor {name}: offset {toff} (align {align}) in {self.path}")
            if abs_off < self.data_start or abs_off + nbytes > self.file_size:
                raise ValueError(f"tensor {name} out of bounds: [{abs_off},{abs_off + nbytes}) > {self.file_size} in {self.path}")
            if name in self.tensors:
                raise ValueError(f"duplicate tensor {name} in {self.path}")
            self.tensors[name] = (dims, tt, abs_off, nbytes)
            self.tensor_table[name] = (self.shard_index, self.data_start, int(toff), nbytes, dims, tt)
        # Reject overlapping nonempty tensor ranges within this shard
        # (adjacent ranges and zero-byte tensors are fine).
        intervals = sorted((abs_off, abs_off + nbytes, name)
                             for name, (_, _, abs_off, nbytes) in self.tensors.items() if nbytes > 0)
        for (s0, e0, n0), (s1, e1, n1) in zip(intervals, intervals[1:]):
            if s1 < e0:
                raise ValueError(
                    f"overlapping tensor ranges in {self.path}: {n0} [{s0},{e0}) "
                    f"overlaps {n1} [{s1},{e1})")

    def get_view(self, name: str) -> memoryview:
        _, _, abs_off, nbytes = self.tensors[name]
        return memoryview(self.mm)[abs_off:abs_off + nbytes]

    def get_bytes(self, name: str) -> bytes:
        _, _, abs_off, nbytes = self.tensors[name]
        return self.mm[abs_off:abs_off + nbytes]

    def close(self):
        try:
            self.mm.close()
        finally:
            self.f.close()


_GGUF_SHARD_NAME_RE = re.compile(
    r"^(?P<prefix>.*)-(?P<no>\d+)-of-(?P<count>\d+)\.gguf$")


def expand_gguf_shard_paths(paths):
    """Expand a single llama.cpp/gguf-split shard name to its full shard set.

    A path whose basename ends with -NNNNN-of-MMMMM.gguf is expanded to all
    M siblings in numeric order (so --gguf <first-shard> works as before);
    explicit shard lists and non-split names are returned unchanged.
    """
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    paths = [str(p) for p in paths]
    if len(paths) != 1:
        return paths
    path = paths[0]
    match = _GGUF_SHARD_NAME_RE.match(os.path.basename(path))
    if match is None:
        return paths
    count = int(match.group("count"))
    no = int(match.group("no"))
    if count <= 1 or no < 1 or no > count:
        return paths
    prefix = match.group("prefix")
    count_text = match.group("count")
    no_width = len(match.group("no"))
    directory = os.path.dirname(path)
    expanded = []
    missing = []
    for i in range(1, count + 1):
        name = f"{prefix}-{i:0{no_width}d}-of-{count_text}.gguf"
        shard = os.path.join(directory, name) if directory else name
        if not os.path.isfile(shard):
            missing.append(shard)
        expanded.append(shard)
    if missing:
        raise ValueError(
            f"incomplete GGUF split set: filename expects {count} shards, "
            f"missing {missing[0]}")
    return expanded


class GGUFMultiReader:
    """Global tensor table over one or more GGUF shards:
    tensor -> (shard, local data_start, local tensor offset, nbytes, dims, type).
    Also keeps legacy GGUFReaderFast-compatible .tensors/.kv/.get_view().
    """
    def __init__(self, paths):
        paths = expand_gguf_shard_paths(paths)
        if not paths:
            raise ValueError("empty GGUF shard set")
        real = [os.path.realpath(p) for p in paths]
        if len(set(real)) != len(real):
            raise ValueError("duplicate GGUF shard path in shard set")
        readers = [GGUFReaderFast(p, i) for i, p in enumerate(paths)]
        try:
            if len(readers) == 1:
                r = readers[0]
                if r.split_count is not None:
                    if r.split_count != 1:
                        raise ValueError(
                            f"incomplete GGUF split set: split.count={r.split_count}, got 1 shard")
                    if r.split_no not in (None, 0):
                        raise ValueError(f"invalid split.no={r.split_no} for single shard")
                elif r.split_no not in (None, 0):
                    raise ValueError(f"invalid split.no={r.split_no} without split.count")
                ordered = readers
                expected_total = r.split_tensors
            else:
                for r in readers:
                    if r.split_no is None or r.split_count is None or r.split_tensors is None:
                        raise ValueError(
                            f"multi-shard GGUF requires split.no/split.count/split.tensors.count "
                            f"in every shard (missing in {r.path})")
                counts = {r.split_count for r in readers}
                if len(counts) != 1 or next(iter(counts)) != len(readers):
                    raise ValueError(
                        f"split.count mismatch: shards={len(readers)} metadata={sorted(counts)}")
                nos = sorted(r.split_no for r in readers)
                if nos != list(range(len(readers))):
                    raise ValueError(f"incomplete/duplicate split.no set: {nos}")
                tcounts = {r.split_tensors for r in readers}
                if len(tcounts) != 1:
                    raise ValueError(f"split.tensors.count mismatch across shards: {sorted(tcounts)}")
                expected_total = next(iter(tcounts))
                ordered = sorted(readers, key=lambda r: r.split_no)
                for idx, r in enumerate(ordered):
                    r.shard_index = idx
                    for tname, row in r.tensor_table.items():
                        r.tensor_table[tname] = (idx,) + row[1:]
            merged_kv = {}
            for r in ordered:
                for k, v in r.kv.items():
                    if k.startswith("split."):
                        continue
                    if k in merged_kv:
                        if merged_kv[k] != v:
                            raise ValueError(
                                f"metadata mismatch for key {k!r} between shards "
                                f"({r.path})")
                    else:
                        merged_kv[k] = v
            self.kv = merged_kv
            self.paths = [r.path for r in ordered]
            self.readers = ordered
            self.tensors = {}
            self.tensor_table = {}
            self._owner = {}
            for idx, r in enumerate(ordered):
                for name, (dims, tt, abs_off, nbytes) in r.tensors.items():
                    if name in self.tensors:
                        raise ValueError(
                            f"duplicate tensor {name!r} across shards "
                            f"{self._owner[name].path} and {r.path}")
                    _, data_start, rel_off, _, _, _ = r.tensor_table[name]
                    self.tensors[name] = (dims, tt, abs_off, nbytes)
                    self.tensor_table[name] = (idx, data_start, rel_off, nbytes, dims, tt)
                    self._owner[name] = r
            if expected_total is not None and expected_total != len(self.tensors):
                raise ValueError(
                    f"split.tensors.count={expected_total} != collected tensors={len(self.tensors)}")
        except Exception:
            for r in readers:
                try:
                    r.close()
                except Exception:
                    pass
            raise

    def get_view(self, name: str) -> memoryview:
        if name not in self._owner:
            raise KeyError(f"missing tensor {name!r} in GGUF shard set")
        return self._owner[name].get_view(name)

    def get_bytes(self, name: str) -> bytes:
        if name not in self._owner:
            raise KeyError(f"missing tensor {name!r} in GGUF shard set")
        return self._owner[name].get_bytes(name)

    def close(self):
        """Close every shard, then surface the first cleanup failure (e.g. a
        BufferError from a still-live tensor view). Callers must release
        views before closing; cleanup can be retried after releasing them."""
        first_exc = None
        for r in self.readers:
            try:
                r.close()
            except Exception as exc:  # keep closing the remaining shards
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class Q4IQWriter:
    HEADER_RESERVE = 512 * 1024

    def __init__(self, out_path: str):
        self.out_path = out_path
        self.entries = []
        self.f_out = open(out_path, "wb")
        self.f_out.write(b"\x00" * self.HEADER_RESERVE)
        self.cur_off = 0

    def add_raw(self, name: str, raw_chunks, ggml_type: int, shape):
        if isinstance(raw_chunks, (bytes, bytearray, memoryview)):
            raw_chunks = [raw_chunks]
        off = align64(self.cur_off)
        if off > self.cur_off:
            self.f_out.write(b"\x00" * (off - self.cur_off))
        nbytes = 0
        for ch in raw_chunks:
            self.f_out.write(ch)
            nbytes += len(ch)
            if isinstance(ch, memoryview):
                ch.release()
        self.cur_off = off + nbytes
        self.entries.append((name, off, nbytes, ggml_type, list(shape)))

    def add_numpy(self, name: str, arr: np.ndarray, ggml_type: int):
        arr = np.ascontiguousarray(arr)
        self.add_raw(name, arr.view(np.uint8).tobytes(), ggml_type, list(arr.shape))

    def finalize(self):
        n = len(self.entries)
        hdr_size = 32 + n * 184
        assert hdr_size <= self.HEADER_RESERVE, f"Header overflow: {hdr_size}"
        data_start = self.HEADER_RESERVE
        total_size = data_start + self.cur_off
        self.f_out.seek(0)
        self.f_out.write(struct.pack("<QIIQQ", Q4IQ_MAGIC, Q4IQ_VERSION, n, data_start, total_size))
        for name, rel_off, nbytes, gtype, shape in self.entries:
            nb = name.encode("ascii")
            assert len(nb) < 128, f"Name too long: {name}"
            nb = nb + b"\x00" * (128 - len(nb))
            s4 = (shape + [0, 0, 0, 0])[:4]
            self.f_out.write(nb)
            self.f_out.write(struct.pack("<QQII4q", data_start + rel_off, nbytes, gtype, len(shape), *s4))
        self.f_out.close()
        print(f"Wrote {self.out_path}: {n} tensors, {total_size / 1e9:.3f} GB ({total_size / (1024**3):.3f} GiB)", flush=True)


def required_target_tensors():
    """Tensor names required by pack_target_gguf for the Qwen4 target schema."""
    req = ["token_embd.weight", "output.weight", "output_hc_norm.weight",
           "output_hc_down.weight", "output_hc_up.weight",
           "blk.1.ple_key.weight", "blk.1.ple_value.weight",
           "blk.1.ple_norm_key.weight", "blk.1.ple_norm_query.weight",
           "blk.1.ple_norm_conv.weight", "blk.1.ple_conv1d.weight"]
    for l in range(40):
        b = f"blk.{l}."
        req += [b + "hc_attn_norm.weight", b + "hc_attn_down_inject.weight",
                b + "hc_attn_up.weight", b + "hc_ffn_norm.weight",
                b + "hc_ffn_down_inject.weight", b + "hc_ffn_up.weight"]
        if l % 4 != 3:
            req += [b + "attn_qkv_gate.weight", b + "ssm_beta_alpha.weight",
                    b + "ssm_conv1d.weight", b + "ssm_a", b + "ssm_dt.bias",
                    b + "ssm_norm.weight", b + "ssm_out.weight"]
        else:
            req += [b + "attn_q.weight", b + "attn_k.weight", b + "attn_v.weight",
                    b + "attn_q_norm.weight", b + "attn_k_norm.weight",
                    b + "attn_output.weight", b + "indexer.q_proj.weight",
                    b + "indexer.k_proj.weight", b + "indexer.q_norm.weight",
                    b + "indexer.k_norm.weight"]
        req += [b + "ffn_gate_inp.weight", b + "ffn_gate_inp_shexp.weight",
                b + "ffn_gate_shexp.weight", b + "ffn_up_shexp.weight",
                b + "ffn_down_shexp.weight", b + "ffn_gate_exps.weight",
                b + "ffn_up_exps.weight", b + "ffn_down_exps.weight"]
    return req


def _type_name(tt):
    return GGML_INFO.get(tt, (f"type_{tt}",))[0]


def _target_tensor_type_categories():
    """Map target tensor names to how pack_target_gguf consumes them:
    (expect_f32, dequant_to_bf16, expert_quant) name sets."""
    expect_f32 = {
        "output_hc_norm.weight", "blk.1.ple_norm_key.weight",
        "blk.1.ple_norm_query.weight", "blk.1.ple_norm_conv.weight",
    }
    dequant_bf16 = {
        "token_embd.weight", "output_hc_down.weight", "output_hc_up.weight",
        "blk.1.ple_key.weight", "blk.1.ple_value.weight", "blk.1.ple_conv1d.weight",
    }
    experts = set()
    for l in range(40):
        b = f"blk.{l}."
        expect_f32.update((b + "hc_attn_norm.weight", b + "hc_ffn_norm.weight",
                           b + "ffn_gate_inp_shexp.weight"))
        if l % 4 != 3:
            expect_f32.update((b + "ssm_conv1d.weight", b + "ssm_a",
                               b + "ssm_dt.bias", b + "ssm_norm.weight"))
        else:
            expect_f32.update((b + "attn_q_norm.weight", b + "attn_k_norm.weight",
                               b + "indexer.q_norm.weight", b + "indexer.k_norm.weight"))
            dequant_bf16.update((b + "indexer.q_proj.weight", b + "indexer.k_proj.weight"))
        experts.update((b + "ffn_gate_exps.weight", b + "ffn_up_exps.weight",
                        b + "ffn_down_exps.weight"))
    return expect_f32, dequant_bf16, experts


def _target_preflight_errors(r, out_path=None):
    """Shared read-only checks run before any output file is opened:
    expert gate/up type agreement, indexer projection shapes, and dense /
    expert quant type support for every target tensor the packer reads.
    Returns (type_mismatches, indexer_errors, type_errors) as lists of strings."""
    type_mismatches = []
    indexer_errors = []
    type_errors = []
    expect_f32, dequant_bf16, expert_names = _target_tensor_type_categories()
    for l in range(40):
        b = f"blk.{l}."
        g_name, u_name = b + "ffn_gate_exps.weight", b + "ffn_up_exps.weight"
        if g_name in r.tensors and u_name in r.tensors:
            gt, ut = r.tensors[g_name][1], r.tensors[u_name][1]
            if gt != ut:
                type_mismatches.append(
                    f"layer {l}: expert gate/up type mismatch ({gt} vs {ut})")
        for suffix in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"):
            name = b + suffix
            if name not in r.tensors:
                continue
            tt = r.tensors[name][1]
            if tt not in SUPPORTED_QUANT_TYPES:
                type_errors.append(
                    f"layer {l}: unsupported MoE quant type {_type_name(tt)} ({tt}) for {suffix}")
        if l % 4 == 3:
            for suffix, want in (("indexer.q_proj.weight", (2048, 512)),
                                 ("indexer.k_proj.weight", (2048, 128))):
                name = b + suffix
                if name in r.tensors:
                    got = tuple(int(d) for d in r.tensors[name][0])
                    if got != want:
                        indexer_errors.append(
                            f"layer {l}: {suffix} dims {got} != expected {want} "
                            f"(cannot form the [640, 2048] idx_qk concat)")
    for name in required_target_tensors():
        if name not in r.tensors or name in expert_names:
            continue
        tt = r.tensors[name][1]
        if name in expect_f32:
            if tt not in (GGML_F32, GGML_F16, GGML_BF16):
                type_errors.append(
                    f"Expected F32 for {name}, got unsupported {_type_name(tt)} ({tt})")
        elif name in dequant_bf16:
            if tt not in DEQUANT_TO_BF16_TYPES:
                type_errors.append(
                    f"{name}: unsupported GGML type {_type_name(tt)} ({tt}) for BF16 conversion")
        elif tt != GGML_F16 and tt not in SUPPORTED_DENSE_TYPES:
            type_errors.append(
                f"Unsupported dense quant type {_type_name(tt)} ({tt}) for '{name}'. "
                f"engine_iq supports F32/BF16 + 13 GGML quant types (not Q2_K/Q3_K/IQ1_S).")
    return type_mismatches, indexer_errors, type_errors


def _check_out_not_input(r, out_path):
    """Reject an output path that aliases an input shard (samefile covers
    symlinks and hardlinks; realpath covers a dangling symlink)."""
    out_real = os.path.realpath(out_path)
    for p in r.paths:
        if os.path.realpath(p) == out_real or (
                os.path.exists(out_path) and os.path.exists(p)
                and os.path.samefile(out_path, p)):
            raise ValueError(
                f"output path {out_path} aliases input shard {p}; "
                f"refusing to overwrite the input")


def pack_target_gguf(gguf_path, out_path: str):
    t0 = time.perf_counter()
    r = GGUFMultiReader(gguf_path)
    required_kv = ["qwen4exp.ple.layer_multipliers", "qwen4exp.ple.head_offsets",
                   "qwen4exp.ple.head_vocab_sizes"]
    missing_kv = [k for k in required_kv if k not in r.kv]
    missing_tensors = [n for n in required_target_tensors() if n not in r.tensors]
    if missing_kv or missing_tensors:
        r.close()
        raise ValueError(
            f"incomplete target GGUF set: missing {len(missing_kv)} metadata keys "
            f"{missing_kv[:3]} and {len(missing_tensors)} tensors "
            f"{missing_tensors[:5]}")
    type_mismatches, indexer_errors, type_errors = _target_preflight_errors(r)
    try:
        _check_out_not_input(r, out_path)
    except ValueError as exc:
        r.close()
        raise ValueError(f"target GGUF preflight failed: {exc}") from exc
    if type_mismatches or indexer_errors or type_errors:
        r.close()
        raise ValueError(
            "target GGUF preflight failed: "
            + "; ".join((type_mismatches + indexer_errors + type_errors)[:5]))
    w = Q4IQWriter(out_path)

    def copy_gguf(src_name: str, dst_name: str, expect_f32: bool = False):
        dims, tt, _, _ = r.tensors[src_name]
        # Reverse GGUF (ne0, ne1, ...) -> C row-major [..., ne1, ne0]
        c_shape = list(reversed(dims))
        if expect_f32:
            if tt == GGML_F32:
                w.add_raw(dst_name, r.get_view(src_name), tt, c_shape)
                return
            mv = r.get_view(src_name)
            try:
                if tt == GGML_F16:
                    arr = np.frombuffer(mv, dtype=np.float16).astype(np.float32)
                elif tt == GGML_BF16:
                    u16 = np.frombuffer(mv, dtype=np.uint16).astype(np.uint32)
                    arr = (u16 << np.uint32(16)).view(np.float32)
                else:
                    tname = GGML_INFO.get(tt, (f"type_{tt}",))[0]
                    raise ValueError(f"Expected F32 for {src_name}, got unsupported {tname} ({tt})")
                print(f"  [auto-convert] {src_name} ({GGML_INFO[tt][0]} -> F32, shape={c_shape})", flush=True)
                w.add_raw(dst_name, np.ascontiguousarray(arr).tobytes(), GGML_F32, c_shape)
            finally:
                mv.release()
            return
        if tt == GGML_F16:
            print(f"  [auto-convert] {src_name} (F16 -> BF16, shape={c_shape})", flush=True)
            w.add_raw(dst_name, gguf_tensor_to_bf16_chunks(r.get_view(src_name), tt, c_shape), GGML_BF16, c_shape)
            return
        if tt not in SUPPORTED_DENSE_TYPES:
            tname = GGML_INFO.get(tt, (f"type_{tt}",))[0]
            raise ValueError(
                f"Unsupported dense quant type {tname} ({tt}) for '{src_name}'. "
                f"engine_iq supports F32/BF16 + 13 GGML quant types (not Q2_K/Q3_K/IQ1_S)."
            )
        w.add_raw(dst_name, r.get_view(src_name), tt, c_shape)

    def copy_gguf_as_bf16(src_name: str, dst_name: str):
        dims, tt, _, _ = r.tensors[src_name]
        c_shape = list(reversed(dims))
        if tt != GGML_BF16:
            tname = GGML_INFO.get(tt, (str(tt),))[0]
            print(f"  [dequant->BF16] {src_name} ({tname} -> BF16, shape={c_shape})", flush=True)
        chunks = gguf_tensor_to_bf16_chunks(r.get_view(src_name), tt, c_shape)
        w.add_raw(dst_name, chunks, GGML_BF16, c_shape)

    print("Packing global tensors (embed_tokens, lm_head, output_hc, PLE metadata)...", flush=True)
    # Engine kernels require BF16 for embed_tokens, output_hc.{down,up}, ple.{key_proj,value_proj,conv1d}.
    # Zero-copy pass-through when source GGUF is already BF16 (e.g. GSQ-RCO-IQ3_XXS);
    # cleanly dequantizes Unsloth/Bartowski F16/Q8_0/IQ4_NL/Q4_K/Q5_K/Q6_K/IQ4_XS tensors to BF16.
    copy_gguf_as_bf16("token_embd.weight",     "embed_tokens")
    copy_gguf("output.weight",                 "lm_head")
    copy_gguf("output_hc_norm.weight",         "output_hc.norm", expect_f32=True)
    copy_gguf_as_bf16("output_hc_down.weight", "output_hc.down")
    copy_gguf_as_bf16("output_hc_up.weight",   "output_hc.up")

    # PLE metadata arrays from GGUF KV
    mult = np.array(r.kv["qwen4exp.ple.layer_multipliers"], dtype=np.int64)
    offs = np.array(r.kv["qwen4exp.ple.head_offsets"], dtype=np.int64)
    vsz  = np.array(r.kv["qwen4exp.ple.head_vocab_sizes"], dtype=np.int64)
    w.add_numpy("ple.multipliers", mult, GGML_I64)
    w.add_numpy("ple.offsets",     offs, GGML_I64)
    w.add_numpy("ple.vocab_sizes", vsz,  GGML_I64)

    copy_gguf_as_bf16("blk.1.ple_key.weight",   "ple.key_proj")
    copy_gguf_as_bf16("blk.1.ple_value.weight", "ple.value_proj")
    copy_gguf("blk.1.ple_norm_key.weight",      "ple.norm_key", expect_f32=True)
    copy_gguf("blk.1.ple_norm_query.weight",    "ple.norm_query", expect_f32=True)
    copy_gguf("blk.1.ple_norm_conv.weight",     "ple.norm_conv", expect_f32=True)
    copy_gguf_as_bf16("blk.1.ple_conv1d.weight","ple.conv1d")

    for l in range(40):
        b = f"blk.{l}."
        # Hyper-connections (down_inject is already fused [260, 8192]!)
        copy_gguf(b + "hc_attn_norm.weight",        f"L{l}.ahc.norm", expect_f32=True)
        copy_gguf(b + "hc_attn_down_inject.weight", f"L{l}.ahc.down_inj")
        copy_gguf(b + "hc_attn_up.weight",          f"L{l}.ahc.up")
        copy_gguf(b + "hc_ffn_norm.weight",         f"L{l}.mhc.norm", expect_f32=True)
        copy_gguf(b + "hc_ffn_down_inject.weight",  f"L{l}.mhc.down_inj")
        copy_gguf(b + "hc_ffn_up.weight",           f"L{l}.mhc.up")

        if l % 4 != 3:
            # GDN layer
            copy_gguf(b + "attn_qkv_gate.weight",  f"L{l}.gdn.qkvz")
            copy_gguf(b + "ssm_beta_alpha.weight", f"L{l}.gdn.ba")
            copy_gguf(b + "ssm_conv1d.weight",     f"L{l}.gdn.conv", expect_f32=True)
            copy_gguf(b + "ssm_a",                 f"L{l}.gdn.neg_A", expect_f32=True)
            copy_gguf(b + "ssm_dt.bias",           f"L{l}.gdn.dt_bias", expect_f32=True)
            copy_gguf(b + "ssm_norm.weight",       f"L{l}.gdn.norm", expect_f32=True)
            copy_gguf(b + "ssm_out.weight",        f"L{l}.gdn.out")
        else:
            # QSA layer
            copy_gguf(b + "attn_q.weight",        f"L{l}.attn.q")
            copy_gguf(b + "attn_k.weight",        f"L{l}.attn.k")
            copy_gguf(b + "attn_v.weight",        f"L{l}.attn.v")
            copy_gguf(b + "attn_q_norm.weight",   f"L{l}.attn.q_norm", expect_f32=True)
            copy_gguf(b + "attn_k_norm.weight",   f"L{l}.attn.k_norm", expect_f32=True)
            copy_gguf(b + "attn_output.weight",   f"L{l}.attn.o")
            # Concatenate indexer.q_proj [512, 2048] + k_proj [128, 2048] -> [640, 2048] BF16
            q_dims, qt, _, _ = r.tensors[b + "indexer.q_proj.weight"]
            k_dims, kt, _, _ = r.tensors[b + "indexer.k_proj.weight"]
            q_chunks = gguf_tensor_to_bf16_chunks(r.get_view(b + "indexer.q_proj.weight"), qt, list(reversed(q_dims)))
            k_chunks = gguf_tensor_to_bf16_chunks(r.get_view(b + "indexer.k_proj.weight"), kt, list(reversed(k_dims)))
            w.add_raw(f"L{l}.attn.idx_qk", q_chunks + k_chunks, GGML_BF16, [640, 2048])
            copy_gguf(b + "indexer.q_norm.weight", f"L{l}.attn.idx_qn", expect_f32=True)
            copy_gguf(b + "indexer.k_norm.weight", f"L{l}.attn.idx_kn", expect_f32=True)

        # Router + Shared Expert
        copy_gguf(b + "ffn_gate_inp.weight",       f"L{l}.moe.router")
        copy_gguf(b + "ffn_gate_inp_shexp.weight", f"L{l}.moe.sh_gate", expect_f32=True)
        copy_gguf(b + "ffn_gate_shexp.weight",     f"L{l}.moe.sh_g")
        copy_gguf(b + "ffn_up_shexp.weight",       f"L{l}.moe.sh_u")
        copy_gguf(b + "ffn_down_shexp.weight",     f"L{l}.moe.sh_d")

        # Per-expert contiguous blobs: for each e in 0..255, [gate_e | up_e | dn_e] aligned to 64B!
        _, g_t, _, g_nb = r.tensors[b + "ffn_gate_exps.weight"]
        _, u_t, _, u_nb = r.tensors[b + "ffn_up_exps.weight"]
        _, d_t, _, d_nb = r.tensors[b + "ffn_down_exps.weight"]
        assert g_t == u_t, f"Layer {l} gate/up type mismatch: {g_t} vs {u_t}"
        if g_t not in SUPPORTED_QUANT_TYPES or d_t not in SUPPORTED_QUANT_TYPES:
            gt_name = GGML_INFO.get(g_t, (f"type_{g_t}",))[0]
            dt_name = GGML_INFO.get(d_t, (f"type_{d_t}",))[0]
            raise ValueError(
                f"Layer {l} unsupported MoE quant type (gate/up={gt_name}, down={dt_name}). "
                f"engine_iq supports the 13 GGML quant types in DISPATCH_GGML_TYPE (not Q2_K/Q3_K)."
            )
        ge_sz = g_nb // 256
        ue_sz = u_nb // 256
        de_sz = d_nb // 256
        up_off = align64(ge_sz)
        dn_off = align64(up_off + ue_sz)
        blob_sz = align64(dn_off + de_sz)

        g_mv = r.get_view(b + "ffn_gate_exps.weight")
        u_mv = r.get_view(b + "ffn_up_exps.weight")
        d_mv = r.get_view(b + "ffn_down_exps.weight")
        pad1 = b"\x00" * (up_off - ge_sz)
        pad2 = b"\x00" * (dn_off - (up_off + ue_sz))
        pad3 = b"\x00" * (blob_sz - (dn_off + de_sz))

        chunks = []
        for e in range(256):
            chunks.append(g_mv[e * ge_sz:(e + 1) * ge_sz])
            if pad1: chunks.append(pad1)
            chunks.append(u_mv[e * ue_sz:(e + 1) * ue_sz])
            if pad2: chunks.append(pad2)
            chunks.append(d_mv[e * de_sz:(e + 1) * de_sz])
            if pad3: chunks.append(pad3)

        meta = np.array([g_t, d_t, ge_sz // 512, de_sz // 2048, up_off, dn_off, blob_sz], dtype=np.int64)
        w.add_numpy(f"L{l}.moe.meta", meta, GGML_I64)
        w.add_raw(f"L{l}.moe.blobs", chunks, g_t, [256, blob_sz])
        g_mv.release(); u_mv.release(); d_mv.release()

        if (l + 1) % 8 == 0:
            print(f"  Packed layers 0..{l} ({time.perf_counter() - t0:.1f}s)", flush=True)

    w.finalize()
    r.close()
    print(f"Target GGUF packing done in {time.perf_counter() - t0:.1f}s", flush=True)


def quantize_q4_0_np(mat_f32: np.ndarray) -> bytes:
    """Fast vectorized NumPy BF16/F32 [N, K] -> GGML block_q4_0 (18 B per 32 elems)."""
    N, K = mat_f32.shape
    assert K % 32 == 0
    x = mat_f32.reshape(N, K // 32, 32)
    # Match llama.cpp quantize_row_q4_0: scale by signed max-abs element!
    idx_max = np.abs(x).argmax(axis=-1, keepdims=True)
    max_val = np.take_along_axis(x, idx_max, axis=-1).squeeze(-1)  # [N, K/32]
    d = max_val / -8.0
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0)[..., None]
    q = np.clip(np.trunc(x * inv_d + 8.5), 0, 15).astype(np.uint8)  # [N, K/32, 32]
    # Pack low nibble = q[..., 0:16], high nibble = q[..., 16:32]
    qs = q[..., :16] | (q[..., 16:] << 4)  # [N, K/32, 16] uint8
    d_f16 = d.astype(np.float16).view(np.uint8).reshape(N, K // 32, 2)
    packed = np.concatenate([d_f16, qs], axis=-1)  # [N, K/32, 18]
    return np.ascontiguousarray(packed).tobytes()


def quantize_q8_0_np(mat_f32: np.ndarray) -> bytes:
    """Fast vectorized NumPy F32 [N, K] -> GGML block_q8_0 (34 B per 32 elems)."""
    N, K = mat_f32.shape
    assert K % 32 == 0
    x = mat_f32.reshape(N, K // 32, 32)
    amax = np.abs(x).max(axis=-1)
    d = amax / 127.0
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0)[..., None]
    q = np.clip(np.rint(x * inv_d), -127, 127).astype(np.int8).view(np.uint8)
    d_f16 = d.astype(np.float16).view(np.uint8).reshape(N, K // 32, 2)
    packed = np.concatenate([d_f16, q], axis=-1)  # [N, K/32, 34]
    return np.ascontiguousarray(packed).tobytes()


def pack_dflash2_iq(dflash_dir: str, out_path: str, use_q8: bool = False):
    """Pack RadixArk/Qwen4-35B-A3B-Dflash2 into compact Q4_0 (~165 MiB GPU) or Q8_0 (~300 MiB GPU)."""
    import torch
    from safetensors import safe_open
    t0 = time.perf_counter()
    f = safe_open(f"{dflash_dir}/model.safetensors", framework="pt", device="cpu")
    w = Q4IQWriter(out_path)
    qtype = GGML_Q8_0 if use_q8 else GGML_Q4_0
    qfn   = quantize_q8_0_np if use_q8 else quantize_q4_0_np

    def add_bf16(dst: str, t: torch.Tensor):
        t = t.contiguous().to(torch.bfloat16)
        w.add_raw(dst, t.view(torch.uint8).numpy().tobytes(), GGML_BF16, list(t.shape))

    def add_quant(dst: str, t: torch.Tensor):
        arr = t.contiguous().float().numpy()
        w.add_raw(dst, qfn(arr), qtype, list(t.shape))

    add_quant("fc", f.get_tensor("fc.weight"))
    add_bf16("hidden_norm", f.get_tensor("hidden_norm.weight"))
    add_bf16("norm",        f.get_tensor("norm.weight"))
    add_bf16("sel.hproj",   f.get_tensor("candidate_selector.hidden_projection.weight"))
    add_bf16("sel.pred_cb", f.get_tensor("candidate_selector.predecessor_codebook"))
    add_bf16("sel.succ_cb", f.get_tensor("candidate_selector.successor_codebook"))

    for l in range(5):
        lp = f"layers.{l}"
        add_bf16(f"D{l}.in_norm",   f.get_tensor(f"{lp}.input_layernorm.weight"))
        add_bf16(f"D{l}.post_norm", f.get_tensor(f"{lp}.post_attention_layernorm.weight"))
        add_bf16(f"D{l}.q_norm",    f.get_tensor(f"{lp}.self_attn.q_norm.weight"))
        add_bf16(f"D{l}.k_norm",    f.get_tensor(f"{lp}.self_attn.k_norm.weight"))
        qkv = torch.cat([
            f.get_tensor(f"{lp}.self_attn.q_proj.weight"),
            f.get_tensor(f"{lp}.self_attn.k_proj.weight"),
            f.get_tensor(f"{lp}.self_attn.v_proj.weight"),
        ], dim=0)
        o_w = f.get_tensor(f"{lp}.self_attn.o_proj.weight")
        gu  = torch.cat([
            f.get_tensor(f"{lp}.mlp.gate_proj.weight"),
            f.get_tensor(f"{lp}.mlp.up_proj.weight"),
        ], dim=0)
        dn  = f.get_tensor(f"{lp}.mlp.down_proj.weight")
        add_quant(f"D{l}.qkv", qkv)
        add_quant(f"D{l}.o",   o_w)
        add_quant(f"D{l}.gu",  gu)
        add_quant(f"D{l}.dn",  dn)
        add_bf16(f"D{l}.aconv.base", f.get_tensor(f"{lp}.attention_conv.base_kernel"))
        add_bf16(f"D{l}.aconv.proj", f.get_tensor(f"{lp}.attention_conv.kernel_projection.weight"))
        add_bf16(f"D{l}.mconv.base", f.get_tensor(f"{lp}.mlp_conv.base_kernel"))
        add_bf16(f"D{l}.mconv.proj", f.get_tensor(f"{lp}.mlp_conv.kernel_projection.weight"))

    w.finalize()
    print(f"DFlash2 ({'Q8_0' if use_q8 else 'Q4_0'}) packed in {time.perf_counter() - t0:.1f}s", flush=True)


def pack_cvec_gguf(cvec_gguf: str, out_path: str):
    """Convert refusal control vector GGUF (direction.1..39) -> unit dirs [40, 2048] + scales [40]."""
    r = GGUFReaderFast(cvec_gguf)
    dirs = np.zeros((40, 2048), dtype=np.float32)
    scales = np.zeros((40,), dtype=np.float32)
    for l in range(1, 40):
        k = f"direction.{l}"
        if k in r.tensors:
            v = np.frombuffer(r.get_bytes(k), dtype=np.float32).copy()
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-12:
                dirs[l] = v / nrm
                scales[l] = nrm
    r.close()
    w = Q4IQWriter(out_path)
    w.add_numpy("cvec.dirs",   dirs,   GGML_F32)
    w.add_numpy("cvec.scales", scales, GGML_F32)
    w.finalize()


def validate_target_gguf_set(gguf_paths):
    """Read-only validation + per-layer Q4IQ memory budget for a single/split GGUF set."""
    r = GGUFMultiReader(gguf_paths)
    try:
        required_kv = ["qwen4exp.ple.layer_multipliers", "qwen4exp.ple.head_offsets",
                       "qwen4exp.ple.head_vocab_sizes"]
        missing_kv = [k for k in required_kv if k not in r.kv]
        missing_tensors = [n for n in required_target_tensors() if n not in r.tensors]
        bf16_global = {"token_embd.weight", "output_hc_down.weight", "output_hc_up.weight",
                       "blk.1.ple_key.weight", "blk.1.ple_value.weight",
                       "blk.1.ple_conv1d.weight"}

        def tensor_target_bytes(name):
            dims, tt, _, nbytes = r.tensors[name]
            if name in bf16_global:
                numel = 1
                for d in dims:
                    numel *= int(d)
                return numel * 2
            return nbytes

        layers = []
        dense_total = 0
        expert_01 = expert_20 = 0
        global_target = 0
        for name in ["token_embd.weight", "output.weight", "output_hc_norm.weight",
                     "output_hc_down.weight", "output_hc_up.weight",
                     "blk.1.ple_key.weight", "blk.1.ple_value.weight",
                     "blk.1.ple_norm_key.weight", "blk.1.ple_norm_query.weight",
                     "blk.1.ple_norm_conv.weight", "blk.1.ple_conv1d.weight"]:
            if name in r.tensors:
                global_target += tensor_target_bytes(name)
        required_set = set(required_target_tensors())
        # blk.1 PLE tensors are already counted in global_target above.
        ple_global = {"blk.1.ple_key.weight", "blk.1.ple_value.weight",
                      "blk.1.ple_norm_key.weight", "blk.1.ple_norm_query.weight",
                      "blk.1.ple_norm_conv.weight", "blk.1.ple_conv1d.weight"}
        for l in range(40):
            b = f"blk.{l}."
            dense = 0
            for name in r.tensors:
                if not name.startswith(b):
                    continue
                if name not in required_set or name in ple_global:
                    continue
                if name in (b + "ffn_gate_exps.weight", b + "ffn_up_exps.weight",
                            b + "ffn_down_exps.weight"):
                    continue
                if name == b + "indexer.q_proj.weight" or name == b + "indexer.k_proj.weight":
                    continue
                dense += tensor_target_bytes(name)
            if (b + "indexer.q_proj.weight") in r.tensors and (b + "indexer.k_proj.weight") in r.tensors:
                dense += 640 * 2048 * 2
            exp_bytes = 0
            if all((b + n) in r.tensors for n in
                   ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")):
                _, gt, _, g_nb = r.tensors[b + "ffn_gate_exps.weight"]
                _, ut, _, u_nb = r.tensors[b + "ffn_up_exps.weight"]
                _, dt, _, d_nb = r.tensors[b + "ffn_down_exps.weight"]
                ge_sz, ue_sz, de_sz = g_nb // 256, u_nb // 256, d_nb // 256
                up_off = align64(ge_sz)
                dn_off = align64(up_off + ue_sz)
                blob_sz = align64(dn_off + de_sz)
                exp_bytes = 256 * blob_sz
            dense_total += dense
            if l < 20:
                expert_01 += exp_bytes
            else:
                expert_20 += exp_bytes
            layers.append({"layer": l, "dense_target_bytes": dense,
                           "expert_target_bytes": exp_bytes,
                           "total_target_bytes": dense + exp_bytes})
        extra = sorted(set(r.tensors) - required_set)
        ple_suspects = sorted(n for n in r.tensors if ("ple" in n.lower() or "per_layer" in n.lower()))
        type_mismatches, indexer_errors, type_errors = _target_preflight_errors(r)
        return {
            "status": "complete" if not (missing_kv or missing_tensors
                                          or type_mismatches or indexer_errors
                                          or type_errors) else "incomplete",
            "expert_type_mismatches": type_mismatches,
            "indexer_dim_errors": indexer_errors,
            "unsupported_type_errors": type_errors,
            "shard_count": len(r.paths),
            "shards": [{"path": p, "size": os.path.getsize(p)} for p in r.paths],
            "tensor_count": len(r.tensors),
            "missing_kv": missing_kv,
            "missing_tensor_count": len(missing_tensors),
            "missing_tensors_head": missing_tensors[:10],
            "extra_tensor_count": len(extra),
            "extra_tensors_head": extra[:10],
            "ple_suspect_tensors": ple_suspects[:10],
            "global_target_bytes": global_target,
            "dense_non_expert_target_bytes_all40": dense_total,
            "expert_target_bytes_layers0_19": expert_01,
            "expert_target_bytes_layers20_39": expert_20,
            "expert_target_bytes_all40": expert_01 + expert_20,
            "q4iq_target_bytes_est_all40": global_target + dense_total + expert_01 + expert_20,
            "dflash2_vram_mib_est": 165,
            "note": "target bytes estimate for .q4iq layout (experts gated per layer; engine adds "
                    "s8tc repack/slab overhead; PLE table is loaded separately from GGUF)",
            "layers": layers,
        }
    finally:
        r.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf",       action="append",
                    help="Path to Qwen4-35B-A3B GGUF; a -00001-of-0000N.gguf "
                         "name auto-expands to all shards, or repeat --gguf")
    ap.add_argument("--validate-only", action="store_true",
                    help="Read-only structural validation and per-layer memory budget (no pack)")
    ap.add_argument("--out",        default="/root/models/qwen4_iq.q4iq")
    ap.add_argument("--dflash-dir", help="Path to RadixArk/Qwen4-35B-A3B-Dflash2 dir")
    ap.add_argument("--dflash-out", default="/root/models/dflash2_q4.q4iq")
    ap.add_argument("--df-q8",      action="store_true", help="Pack DFlash2 as Q8_0 instead of Q4_0")
    ap.add_argument("--cvec-gguf",  help="Optional path to qwen4-35b-a3b-cvec-nht.gguf")
    ap.add_argument("--cvec-out",   default="/root/models/cvec.q4iq")
    args = ap.parse_args()

    if args.validate_only:
        if not args.gguf:
            ap.error("--validate-only requires --gguf")
        print(json.dumps(validate_target_gguf_set(args.gguf), indent=2))
        return
    if args.gguf:
        pack_target_gguf(args.gguf, args.out)
    if args.dflash_dir:
        pack_dflash2_iq(args.dflash_dir, args.dflash_out, use_q8=args.df_q8)
    if args.cvec_gguf:
        pack_cvec_gguf(args.cvec_gguf, args.cvec_out)


if __name__ == "__main__":
    main()
