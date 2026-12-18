#!/usr/bin/env python3
"""Synthetic tests for multi-shard GGUF reading/packing in pack_gguf_iq.py.

Fixtures and outputs live in a per-run temporary directory (registered for
cleanup even on failure); no fixed path in the tree is touched.
"""
import hashlib
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack_gguf_iq as P

ROOT = Path(__file__).resolve().parent.parent
# Rebound to a per-run TemporaryDirectory in setUpClass before any use.
FIX = None
OUT = None

ALIGN = 32


def gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def enc_val(vt, val) -> bytes:
    if vt == 0: return struct.pack("<B", val)
    if vt == 1: return struct.pack("<b", val)
    if vt == 2: return struct.pack("<H", val)
    if vt == 3: return struct.pack("<h", val)
    if vt == 4: return struct.pack("<I", val)
    if vt == 5: return struct.pack("<i", val)
    if vt == 6: return struct.pack("<f", val)
    if vt == 7: return struct.pack("<B", 1 if val else 0)
    if vt == 8: return gguf_str(str(val))
    if vt == 10: return struct.pack("<Q", val)
    if vt == 11: return struct.pack("<q", val)
    if vt == 12: return struct.pack("<d", val)
    raise ValueError(vt)


def enc_kv(key: str, vt: int, val) -> bytes:
    out = gguf_str(key) + struct.pack("<I", vt)
    if vt == 9:
        et, arr = val
        out += struct.pack("<IQ", et, len(arr))
        for x in arr:
            out += enc_val(et, x)
        return out
    return out + enc_val(vt, val)


def raw_for(tt, dims, seed: int) -> bytes:
    _, bs, nb = P.GGML_INFO[tt]
    numel = 1
    for d in dims:
        numel *= d
    assert numel % bs == 0, (tt, dims)
    n = (numel // bs) * nb
    # Deterministic non-zero bytes (valid opaquely for raw Q8_0/F32/BF16 pass-through).
    pat = hashlib.sha256(f"{tt}:{dims}:{seed}".encode()).digest()
    return (pat * ((n + len(pat) - 1) // len(pat)))[:n]


def make_tensors():
    items = []
    seed = 0
    def add(name, dims, tt):
        nonlocal seed
        seed += 1
        items.append((name, tuple(dims), tt, raw_for(tt, dims, seed)))
    add("token_embd.weight", (8, 4), P.GGML_BF16)
    add("output.weight", (32, 2), P.GGML_Q8_0)
    add("output_hc_norm.weight", (8,), P.GGML_F32)
    add("output_hc_down.weight", (8, 8), P.GGML_BF16)
    add("output_hc_up.weight", (8, 8), P.GGML_BF16)
    add("blk.1.ple_key.weight", (8, 4), P.GGML_BF16)
    add("blk.1.ple_value.weight", (8, 4), P.GGML_BF16)
    add("blk.1.ple_norm_key.weight", (8,), P.GGML_F32)
    add("blk.1.ple_norm_query.weight", (8,), P.GGML_F32)
    add("blk.1.ple_norm_conv.weight", (8,), P.GGML_F32)
    add("blk.1.ple_conv1d.weight", (8, 4), P.GGML_BF16)
    for l in range(40):
        b = f"blk.{l}."
        add(b + "hc_attn_norm.weight", (8,), P.GGML_F32)
        add(b + "hc_attn_down_inject.weight", (8, 8), P.GGML_BF16)
        add(b + "hc_attn_up.weight", (8, 8), P.GGML_BF16)
        add(b + "hc_ffn_norm.weight", (8,), P.GGML_F32)
        add(b + "hc_ffn_down_inject.weight", (8, 8), P.GGML_BF16)
        add(b + "hc_ffn_up.weight", (8, 8), P.GGML_BF16)
        if l % 4 != 3:
            add(b + "attn_qkv_gate.weight", (32, 8), P.GGML_Q8_0)
            add(b + "ssm_beta_alpha.weight", (8, 8), P.GGML_BF16)
            add(b + "ssm_conv1d.weight", (8,), P.GGML_F32)
            add(b + "ssm_a", (8,), P.GGML_F32)
            add(b + "ssm_dt.bias", (8,), P.GGML_F32)
            add(b + "ssm_norm.weight", (8,), P.GGML_F32)
            add(b + "ssm_out.weight", (32, 8), P.GGML_Q8_0)
        else:
            add(b + "attn_q.weight", (32, 8), P.GGML_Q8_0)
            add(b + "attn_k.weight", (32, 8), P.GGML_Q8_0)
            add(b + "attn_v.weight", (32, 8), P.GGML_Q8_0)
            add(b + "attn_q_norm.weight", (8,), P.GGML_F32)
            add(b + "attn_k_norm.weight", (8,), P.GGML_F32)
            add(b + "attn_output.weight", (32, 8), P.GGML_Q8_0)
            add(b + "indexer.q_proj.weight", (2048, 512), P.GGML_BF16)
            add(b + "indexer.k_proj.weight", (2048, 128), P.GGML_BF16)
            add(b + "indexer.q_norm.weight", (8,), P.GGML_F32)
            add(b + "indexer.k_norm.weight", (8,), P.GGML_F32)
        add(b + "ffn_gate_inp.weight", (8, 8), P.GGML_F32)
        add(b + "ffn_gate_inp_shexp.weight", (8,), P.GGML_F32)
        add(b + "ffn_gate_shexp.weight", (32, 8), P.GGML_Q8_0)
        add(b + "ffn_up_shexp.weight", (32, 8), P.GGML_Q8_0)
        add(b + "ffn_down_shexp.weight", (32, 8), P.GGML_Q8_0)
        add(b + "ffn_gate_exps.weight", (32, 2, 256), P.GGML_Q8_0)
        add(b + "ffn_up_exps.weight", (32, 2, 256), P.GGML_Q8_0)
        add(b + "ffn_down_exps.weight", (32, 2, 256), P.GGML_Q8_0)
    # MTP layer 40 is present in real files and must be ignored by packer.
    add("blk.40.nextn.hnorm.weight", (8,), P.GGML_F32)
    return items


def base_kvs():
    return [
        ("general.architecture", 8, "qwen4exp"),
        ("general.name", 8, "synthetic-qwen4"),
        ("general.alignment", 4, ALIGN),
        ("qwen4exp.block_count", 4, 41),
        ("qwen4exp.ple.layers", 9, (4, [1])),
        ("qwen4exp.ple.layer_multipliers", 9, (11, [111, 222, 333])),
        ("qwen4exp.ple.head_offsets", 9, (11, list(range(16)))),
        ("qwen4exp.ple.head_vocab_sizes", 9, (11, [100 + i for i in range(16)])),
        ("tokenizer.ggml.model", 8, "gpt2"),
    ]


def write_gguf(path: Path, tensors, kvs, *, split_no=None, split_count=None,
               split_tensors_count=None, misalign_first=False, truncate_bytes=0):
    """Write a GGUF v3 file; tensor offsets are relative to aligned data_start."""
    path.parent.mkdir(parents=True, exist_ok=True)
    kvs = list(kvs)
    if split_no is not None:
        kvs += [("split.no", 2, split_no), ("split.count", 2, split_count),
                ("split.tensors.count", 5, split_tensors_count)]
    # Compute tensor offsets and layout relative to data_start.
    offsets = []
    cur = 0
    for idx, (name, dims, tt, raw) in enumerate(tensors):
        if misalign_first and idx == 0 and cur == 0:
            cur = 8  # deliberately not ALIGN-aligned
        off = (cur + ALIGN - 1) & ~(ALIGN - 1)
        if misalign_first and idx == 0:
            off = 8
        offsets.append(off)
        cur = off + len(raw)
    hdr = bytearray()
    hdr += b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for key, vt, val in kvs:
        hdr += enc_kv(key, vt, val)
    for (name, dims, tt, raw), off in zip(tensors, offsets):
        hdr += gguf_str(name)
        hdr += struct.pack("<I", len(dims))
        hdr += struct.pack(f"<{len(dims)}Q", *dims)
        hdr += struct.pack("<IQ", tt, off)
    data_start = (len(hdr) + ALIGN - 1) & ~(ALIGN - 1)
    buf = bytearray(hdr)
    buf += b"\x00" * (data_start - len(buf))
    for (name, dims, tt, raw), off in zip(tensors, offsets):
        need = data_start + off
        if len(buf) < need:
            buf += b"\x00" * (need - len(buf))
        buf += raw
    if truncate_bytes:
        buf = buf[:-truncate_bytes]
    path.write_bytes(bytes(buf))
    return path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


class MultiShardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global FIX, OUT
        cls._tmp = tempfile.TemporaryDirectory(prefix="pack-gguf-multishard-")
        cls.addClassCleanup(cls._tmp.cleanup)
        root = Path(cls._tmp.name)
        FIX = root / "fixtures"
        OUT = root / "out"
        FIX.mkdir(parents=True)
        OUT.mkdir(parents=True)
        cls.items = make_tensors()
        cls.kvs = base_kvs()
        cls.single = write_gguf(FIX / "single.gguf", cls.items, cls.kvs)
        cls._single_q4iq = None
        cls._split2 = None

    def _single_pack(self):
        """Reference single-shard pack, built on demand so tests 02-04 do
        not depend on test_01 having run first."""
        if self._single_q4iq is None or not self._single_q4iq.exists():
            self._single_q4iq = self._pack([self.single], "single.q4iq")
        return self._single_q4iq

    def _make_split2(self):
        """The canonical 2-shard split (also used by tests 10-11)."""
        if self._split2 is not None and all(p.exists() for p in self._split2):
            return self._split2
        shard0, shard1 = [], []
        for name, dims, tt, raw in self.items:
            l = int(name.split(".")[1]) if name.startswith("blk.") else None
            if l is None or l < 18:
                shard0.append((name, dims, tt, raw))
            elif l == 18:
                if name in ("blk.18.ffn_up_exps.weight", "blk.18.hc_attn_norm.weight",
                            "blk.18.ffn_up_shexp.weight", "blk.18.hc_attn_down_inject.weight"):
                    shard1.append((name, dims, tt, raw))
                else:
                    shard0.append((name, dims, tt, raw))
            else:
                shard1.append((name, dims, tt, raw))
        total = len(self.items)
        p0 = write_gguf(FIX / "split2-0.gguf", shard0, self.kvs,
                        split_no=0, split_count=2, split_tensors_count=total)
        p1 = write_gguf(FIX / "split2-1.gguf", shard1, [],
                        split_no=1, split_count=2, split_tensors_count=total)
        self._split2 = (p0, p1)
        return self._split2

    def _pack(self, shards, out_name):
        out = OUT / out_name
        P.pack_target_gguf(shards, str(out))
        return out

    def test_01_single_packs_ok(self):
        out = self._pack([self.single], "single.q4iq")
        self.assertGreater(out.stat().st_size, 512 * 1024)
        self.assertEqual(sha256(out), sha256(self._pack([self.single], "single2.q4iq")))

    def test_02_full_split_matches_single_and_tensor_table(self):
        # Layers 0..17 + part of layer 18 in shard0; rest (starting with
        # blk.18.ffn_up_exps and blk.18.hc_attn_norm) in shard1.
        p0, p1 = self._make_split2()
        total = len(self.items)
        with P.GGUFMultiReader([str(p0), str(p1)]) as r:
            self.assertEqual(set(r.tensors), {x[0] for x in self.items})
            self.assertEqual(len(r.tensor_table), total)
            # Global table entries: (shard, data_start, local offset, nbytes, dims, type)
            for name, (shard, dstart, off, nbytes, dims, tt) in r.tensor_table.items():
                owner = r.readers[shard]
                self.assertEqual(dstart, owner.data_start)
                self.assertEqual(nbytes, len(r.get_view(name)))
                self.assertIn(name, owner.tensors)
        out_single = self._single_pack()
        out_split = self._pack([p0, p1], "split2.q4iq")
        self.assertEqual(sha256(out_split), sha256(out_single))
        # reversed input shard order must produce identical result
        out_rev = self._pack([p1, p0], "split2-rev.q4iq")
        self.assertEqual(sha256(out_rev), sha256(out_single))

    def test_03_three_shards_expert_matrices_together_in_different_shards(self):
        shards = [[], [], []]
        for idx, (name, dims, tt, raw) in enumerate(self.items):
            if name == "blk.18.ffn_gate_exps.weight":
                s = 0
            elif name == "blk.18.ffn_up_exps.weight":
                s = 1
            elif name == "blk.18.ffn_down_exps.weight":
                s = 2
            elif name.startswith("blk.40."):
                s = 2
            else:
                l = int(name.split(".")[1]) if name.startswith("blk.") else 0
                if l < 18:
                    s = idx % 2
                elif l == 18:
                    s = (idx + 1) % 3
                else:
                    s = (l + idx) % 3
            shards[s].append((name, dims, tt, raw))
        total = len(self.items)
        paths = []
        for i, tlist in enumerate(shards):
            paths.append(write_gguf(FIX / f"split3-{i}.gguf", tlist,
                                    self.kvs if i == 0 else [],
                                    split_no=i, split_count=3,
                                    split_tensors_count=total))
        out = self._pack(paths, "split3.q4iq")
        self.assertEqual(sha256(out), sha256(self._single_pack()))

    def test_04_moving_part_of_layer18_between_shards_is_equivalent(self):
        # Same 2-shard size but move blk.18.hc_attn_norm.weight and
        # blk.18.ffn_gate_exps.weight to other shards; output must be byte-identical.
        total = len(self.items)
        s0, s1 = [], []
        for idx, (name, dims, tt, raw) in enumerate(self.items):
            l = int(name.split(".")[1]) if name.startswith("blk.") else 0
            if l < 18:
                s0.append((name, dims, tt, raw))
            elif l == 18:
                if name in ("blk.18.hc_attn_norm.weight", "blk.18.ffn_gate_exps.weight",
                            "blk.18.ffn_down_exps.weight", "blk.18.attn_qkv_gate.weight"):
                    s1.append((name, dims, tt, raw))
                else:
                    s0.append((name, dims, tt, raw))
            else:
                s1.append((name, dims, tt, raw))
        p0 = write_gguf(FIX / "split3-0-moved.gguf", s0, self.kvs,
                        split_no=0, split_count=2, split_tensors_count=total)
        p1 = write_gguf(FIX / "split3-1-moved.gguf", s1, [],
                        split_no=1, split_count=2, split_tensors_count=total)
        out = self._pack([p0, p1], "split2-moved.q4iq")
        self.assertEqual(sha256(out), sha256(self._single_pack()))

    # ---- negative tests ----
    def test_10_empty_and_incomplete_sets(self):
        with self.assertRaises(ValueError):
            P.GGUFMultiReader([])
        p0, _ = self._make_split2()
        with self.assertRaisesRegex(ValueError, "incomplete GGUF split set"):
            P.GGUFMultiReader([str(p0)])
        with self.assertRaises(ValueError):
            P.GGUFMultiReader([str(p0), str(p0)])
        # missing split metadata on one shard
        p_nosplit = write_gguf(FIX / "nosplit.gguf", self.items[:1], self.kvs)
        with self.assertRaises(ValueError):
            P.GGUFMultiReader([str(p0), str(p_nosplit)])
        # duplicate split.no
        dupno = write_gguf(FIX / "dupno.gguf", [], [],
                           split_no=0, split_count=2, split_tensors_count=len(self.items))
        with self.assertRaises(ValueError):
            P.GGUFMultiReader([str(p0), str(dupno)])

    def test_11_split_counts_validation(self):
        p0, p1 = self._make_split2()
        # inconsistent split.tensors.count across shards
        bad = write_gguf(FIX / "bad-tcount.gguf", [], [],
                         split_no=1, split_count=2, split_tensors_count=len(self.items) + 1)
        with self.assertRaisesRegex(ValueError, "split.tensors.count mismatch"):
            P.GGUFMultiReader([str(p0), str(bad)])
        # same tensor count but wrong total
        b0 = write_gguf(FIX / "bad-total0.gguf", self.items[:1], self.kvs,
                        split_no=0, split_count=2, split_tensors_count=999)
        b1 = write_gguf(FIX / "bad-total1.gguf", self.items[1:2], [],
                        split_no=1, split_count=2, split_tensors_count=999)
        with self.assertRaises(ValueError):
            P.GGUFMultiReader([str(b0), str(b1)])
        # wrong split.count
        c1 = write_gguf(FIX / "bad-count.gguf", [], [],
                        split_no=1, split_count=3, split_tensors_count=len(self.items))
        with self.assertRaises(ValueError):
            P.GGUFMultiReader([str(p0), str(c1)])

    def test_12_duplicates_metadata_mismatch(self):
        dup0 = write_gguf(FIX / "dup-t0.gguf", self.items[:1], self.kvs,
                          split_no=0, split_count=2, split_tensors_count=2)
        dup1 = write_gguf(FIX / "dup-t1.gguf", self.items[:1], [],
                          split_no=1, split_count=2, split_tensors_count=2)
        with self.assertRaises(ValueError):
            P.GGUFMultiReader([str(dup0), str(dup1)])
        # metadata present in both shards but different
        meta2 = [("general.architecture", 8, "different")]
        mm0 = write_gguf(FIX / "meta0.gguf", self.items[:1], self.kvs,
                         split_no=0, split_count=2, split_tensors_count=2)
        mm1 = write_gguf(FIX / "meta1.gguf", self.items[1:2], meta2,
                         split_no=1, split_count=2, split_tensors_count=2)
        with self.assertRaises(ValueError):
            P.GGUFMultiReader([str(mm0), str(mm1)])

    def test_13_bounds_alignment_and_missing_tensors(self):
        bad = FIX / "truncated.gguf"
        write_gguf(bad, self.items, self.kvs, truncate_bytes=1)
        with self.assertRaises(ValueError):
            P.GGUFMultiReader([str(bad)])
        mis = FIX / "misaligned.gguf"
        write_gguf(mis, self.items, self.kvs, misalign_first=True)
        with self.assertRaises(ValueError):
            P.GGUFMultiReader([str(mis)])
        # unknown/missing required tensor: preflight must reject before writing.
        missing = [t for t in self.items if t[0] != "blk.39.attn_output.weight"]
        p = write_gguf(FIX / "missing.gguf", missing, self.kvs)
        v = P.validate_target_gguf_set([str(p)])
        self.assertEqual(v["status"], "incomplete")
        self.assertGreaterEqual(v["missing_tensor_count"], 1)
        self.assertEqual(len(v["layers"]), 40)
        out = OUT / "should_not_exist.q4iq"
        if out.exists():
            out.unlink()
        with self.assertRaises(ValueError):
            P.pack_target_gguf([str(p)], str(out))
        self.assertFalse(out.exists())
        # empty tensor list also rejected before writing
        empty = write_gguf(FIX / "empty.gguf", [], self.kvs)
        with self.assertRaises(ValueError):
            P.pack_target_gguf([str(empty)], str(out))
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
