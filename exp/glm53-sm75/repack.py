"""S24 routed slots, raw GGUF -> 16x256 Qwen super-tiles, no requantization."""
import argparse
import ctypes as ct
import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

from s24 import Model, GGML_INFO, MAX_CONTEXT


_LIB = None


def _stile():
    global _LIB
    if _LIB is None:
        lib = ct.CDLL(str(Path(__file__).with_name("libstile.so")))
        buf = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
        lib.repack.argtypes = [ct.c_int]*3 + [buf, buf]
        lib.repack.restype = ct.c_int
        _LIB = lib
    return _LIB


def tile(raw, kind, rows, cols):
    return _tile_array(raw, kind, rows, cols).tobytes()


def _tile_array(raw, kind, rows, cols):
    if kind not in (16, 18, 22) or cols not in (2048, 4096) or rows <= 0 or rows % 16:
        raise ValueError("unsupported S24 matrix")
    pitch = cols // 256 * GGML_INFO[kind][2]
    src = np.frombuffer(raw, np.uint8).reshape(rows, pitch)
    try:
        dst = np.empty_like(src)
        if _stile().repack(kind, rows, cols, src, dst):
            raise RuntimeError("repack failed")
        return dst
    finally:
        del src


class ExpertCache:
    """Single-model LRU of complete STile triples. Budget counts packed bytes."""

    def __init__(self, model, capacity):
        if capacity <= 0:
            raise ValueError("expected a positive expert cache size")
        self.model = model
        self.capacity = capacity
        self._slots = OrderedDict()
        self.used = self.hits = self.misses = self.evictions = 0
        model.callback(self.clear)

    def clear(self):
        self._slots.clear()
        self.used = self.hits = self.misses = self.evictions = 0

    def get(self, model, layer, expert):
        if model is not self.model or not (3 <= layer < 45 and 0 <= expert < 288):
            raise ValueError("invalid model or trunk expert")
        key = layer, expert
        if key in self._slots:
            self.hits += 1
            self._slots.move_to_end(key)
            return self._slots[key][1]

        self.misses += 1
        tensors = {p: model.tensors[f"blk.{layer}.ffn_{p}_exps.weight"]
                   for p in ("gate", "up", "down")}
        size = sum(t.row_bytes * t.ne[1] for t in tensors.values())
        if size <= self.capacity:
            while self.used + size > self.capacity:
                _, (old_size, _) = self._slots.popitem(last=False)
                self.used -= old_size
                self.evictions += 1

        # Pack directly from each shard. Never keep an exported mmap view.
        slot = {}
        for p, t in tensors.items():
            cols, rows, _ = t.ne
            length = rows * t.row_bytes
            start = t.offset + expert * length
            with memoryview(model.shards[t.shard].mm)[start:start+length] as raw:
                packed = _tile_array(raw, t.kind, rows, cols)
            packed.flags.writeable = False
            slot[p] = packed
        if size <= self.capacity:
            self._slots[key] = size, slot
            self.used += size
        return slot


def untile(packed, kind, rows, cols):
    """Independent inverse from the byte layout of s8tc_stile_* in kernels_iq_w4."""
    nb = GGML_INFO[kind][2]
    tiles = np.frombuffer(packed, np.uint8).reshape(rows//16, cols//256, 16*nb)
    raw = np.empty((rows//16, cols//256, 16, nb), np.uint8)
    raw[..., :2] = tiles[..., :32].reshape(*tiles.shape[:2], 16, 2)

    def field(begin, size):
        a = tiles[..., begin:begin + 8*16*size].reshape(*tiles.shape[:2], 8, 16, size)
        return a.swapaxes(2, 3).reshape(*raw.shape[:3], 8*size)

    if kind == 16:
        raw[..., 2:] = np.stack((field(544, 4).reshape(-1, 4),
                                 field(32, 4).reshape(-1, 4)), axis=1).reshape(*raw.shape[:3], 64)
    elif kind == 22:
        raw[..., 2:34] = field(800, 4)
        raw[..., 34:66] = field(288, 4)
        raw[..., 66:74] = field(160, 1)
        raw[..., 74:] = field(32, 1)
    elif kind == 18:
        raw[..., 66:] = field(32, 4)
        # [subblock, lane group, lane, row half, byte pair] -> [row, subblock, code]
        codes = tiles[..., 544:].reshape(*tiles.shape[:2], 8, 8, 4, 2, 2)
        raw[..., 2:66] = codes.transpose(0, 1, 5, 3, 2, 6, 4).reshape(*raw.shape[:3], 64)
    else:
        raise ValueError("unsupported codebook")
    return raw.swapaxes(1, 2).tobytes()


def expert_tiles(model, layer, expert, verify=False):
    blob = model.expert(layer, expert)
    start = 0
    out = []
    for proj in ("gate", "up", "down"):
        key = f"blk.{layer}.ffn_{proj}_exps.weight"
        t = model.tensors[key]
        cols, rows, _ = t.ne
        stride = rows*t.row_bytes
        part = memoryview(blob)[start:start+stride]
        packed = tile(part, t.kind, rows, cols)
        if verify:
            with open(model.shards[t.shard].path, "rb") as source:
                source.seek(t.offset + expert*stride)
                if untile(packed, t.kind, rows, cols) != source.read(stride):
                    raise ValueError(f"{key} expert {expert}: roundtrip failed")
        start += stride
        out.append(packed)
    return b"".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    with Model(args.paths) as model:
        info = model.summary()
        info["pp2_1M"] = model.summary(MAX_CONTEXT)["pp2"]
        info["repack"] = []
        for layer, expert in ((3, 0), (7, 287), (40, 287)):
            packed = expert_tiles(model, layer, expert, verify=True)
            info["repack"].append(dict(layer=layer, expert=expert, bytes=len(packed),
                                       tiled_sha256=hashlib.sha256(packed).hexdigest()))
        print(json.dumps(info, indent=2))
