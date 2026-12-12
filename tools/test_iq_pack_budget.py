"""CPU-only tests for iq_pack_budget placement math; .q4iq headers are synthetic."""
import struct
import tempfile
import unittest
from pathlib import Path

import iq_pack_budget as budget

GIB = 1024 ** 3


def make_entry(name, nbytes, gtype, ndim, shape):
    nb = name.encode("ascii")
    nb = nb + b"\0" * (128 - len(nb))
    return struct.pack(budget.ENTRY_FMT, nb, 0, nbytes, gtype, ndim, *shape, 0, 0)


def write_pack(entries):
    hdr = struct.pack("<QIIQQ", budget.Q4IQ_MAGIC, 1, len(entries),
                      512 * 1024, 512 * 1024)
    body = b"".join(make_entry(*e) for e in entries)
    blob = hdr + body
    blob += b"\0" * (512 * 1024 - len(blob))
    f = tempfile.NamedTemporaryFile(suffix=".q4iq", delete=False)
    f.write(blob)
    f.close()
    return f.name


class ParseTests(unittest.TestCase):
    def test_round_trip_shapes(self):
        path = write_pack([("L0.attn.q", 12345, 23, 2, (8192, 2048))])
        pack = budget.parse_q4iq(path)
        self.assertEqual(pack["entries"][0]["name"], "L0.attn.q")
        self.assertEqual(pack["entries"][0]["shape"], (8192, 2048))
        Path(path).unlink()

    def test_reads_header_only_not_whole_pack(self):
        # A real pack is ~19 GiB; parsing must stay in the 512 KiB header
        # reserve. A sparse 256 MiB file would blow up peak memory if
        # the reader loaded the payload (the old read_bytes() bug).
        import tracemalloc
        path = write_pack([("embed_tokens", 1017118720, 30, 2, (248320, 2048))])
        with open(path, "r+b") as f:
            f.truncate(256 * 1024 * 1024)
        tracemalloc.start()
        pack = budget.parse_q4iq(path)
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertEqual(pack["entries"][0]["name"], "embed_tokens")
        self.assertLess(peak, 16 * 1024 * 1024)
        Path(path).unlink()


class DenseSlabTests(unittest.TestCase):
    def test_iq4xs_dense_tile_math(self):
        # 8192x2048 IQ4_XS: ceil(8192/16) * (2048/32) tiles * 288 B.
        expect = (8192 // 16) * (2048 // 32) * 288
        self.assertEqual(budget.packed_dense_bytes("IQ4_XS", 8192, 2048), expect)

    def test_q6k_tile_is_larger(self):
        self.assertEqual(budget.S8TC_TILE_BYTES["Q6_K"], 448)
        self.assertGreater(budget.packed_dense_bytes("Q6_K", 2048, 2048),
                           budget.packed_dense_bytes("IQ4_XS", 2048, 2048))

    def test_non_s8tc_type_stays_raw(self):
        # IQ3_S dense (2000x2048 values) is not s8tc-tile eligible.
        raw = 2000 * 2048 // 256 * 110
        path = write_pack([("L0.gdn.qkvz", raw, 21, 2, (2000, 2048))])
        b = budget.budget(budget.parse_q4iq(path), 22 * GIB // 2)
        self.assertEqual(b["dense_packed_bytes"], 0)
        self.assertEqual(b["dense_raw_bytes"], budget.align256(raw))
        Path(path).unlink()

    def test_small_n_requires_force_mmq(self):
        entries = [("L0.gdn.ba", 8 * 2048 // 32 * 34, 8, 2, (8, 2048))]
        path = write_pack(entries)
        pack = budget.parse_q4iq(path)
        b = budget.budget(pack, 11 * GIB)
        self.assertEqual(b["dense_packed_bytes"], 0)
        b = budget.budget(pack, 11 * GIB, force_mmq=True)
        self.assertGreater(b["dense_packed_bytes"], 0)
        Path(path).unlink()


class EmbedPlacementTests(unittest.TestCase):
    def test_big_pack_puts_embed_in_uva(self):
        # 20 GiB file on a 22.5 GiB card: file + 5 GiB > card -> UVA.
        entries = [("embed_tokens", 1017118720, 30, 2, (248320, 2048)),
                   ("big", 20 * GIB, 30, 2, (16, 16))]
        path = write_pack(entries)
        b = budget.budget(budget.parse_q4iq(path), int(22.5 * GIB))
        self.assertTrue(b["embed_in_uva"])
        self.assertEqual(b["embed_gpu_bytes"], 0)
        Path(path).unlink()

    def test_small_pack_keeps_embed_on_gpu(self):
        entries = [("embed_tokens", 1017118720, 30, 2, (248320, 2048)),
                   ("small", 1024, 30, 2, (16, 16))]
        path = write_pack(entries)
        b = budget.budget(budget.parse_q4iq(path), int(22.5 * GIB))
        self.assertFalse(b["embed_in_uva"])
        self.assertEqual(b["embed_gpu_bytes"], budget.align256(1017118720))
        Path(path).unlink()


class ExpertsTests(unittest.TestCase):
    def test_uniform_iq4xs_experts(self):
        got = budget.uniform_experts_bytes("IQ4_XS")
        expect = 40 * 256 * budget.align256(3 * 2048 * 512 // 256 * 136)
        self.assertEqual(got, expect)
        self.assertAlmostEqual(got / GIB, 15.94, places=2)

    def test_synthetic_experts_replaces_pack(self):
        blob = budget.align256(1048576) * 256
        entries = [("L0.moe.blobs", blob, 16, 2, (256, blob))]
        path = write_pack(entries)
        pack = budget.parse_q4iq(path)
        b = budget.budget(pack, 11 * GIB, synthetic_experts="IQ4_XS")
        self.assertEqual(b["experts_bytes"],
                         budget.uniform_experts_bytes("IQ4_XS"))
        Path(path).unlink()


class SyntheticDenseTests(unittest.TestCase):
    def test_retypes_quant_but_not_norms(self):
        q = 8192 * 2048 // 256 * 110  # IQ3_S raw bytes
        entries = [("L0.gdn.qkvz", q, 21, 2, (8192, 2048)),
                   ("L0.gdn.norm", 2048 * 4, 0, 1, (2048, 0))]
        path = write_pack(entries)
        b = budget.budget(budget.parse_q4iq(path), 11 * GIB,
                          synthetic_dense="IQ4_XS")
        expect_packed = budget.packed_dense_bytes("IQ4_XS", 8192, 2048)
        self.assertEqual(b["dense_packed_bytes"], expect_packed)
        self.assertEqual(b["dense_raw_bytes"], budget.align256(2048 * 4))
        Path(path).unlink()


class SyntheticLmHeadTests(unittest.TestCase):
    def _pack(self):
        entries = [("lm_head", 248320 * 2048 // 256 * 110, 21, 2, (248320, 2048))]
        return write_pack(entries)

    def test_packed_branch(self):
        path = self._pack()
        b = budget.budget(budget.parse_q4iq(path), int(22.5 * GIB),
                          synthetic_lm_head="Q6_K")
        self.assertEqual(b["dense_packed_bytes"],
                         budget.packed_dense_bytes("Q6_K", 248320, 2048))
        self.assertEqual(b["dense_raw_bytes"], 0)
        Path(path).unlink()

    def test_raw_branch_and_dp4a(self):
        path = self._pack()
        pack = budget.parse_q4iq(path)
        b = budget.budget(pack, int(22.5 * GIB), synthetic_lm_head="IQ3_S")
        self.assertEqual(b["dense_packed_bytes"], 0)
        self.assertEqual(b["dense_raw_bytes"],
                         budget.align256(248320 * 2048 // 256 * 110))
        b = budget.budget(pack, int(22.5 * GIB), synthetic_lm_head="Q6_K",
                          dp4a=True)
        self.assertEqual(b["dense_packed_bytes"], 0)
        self.assertGreater(b["dense_raw_bytes"], 0)
        Path(path).unlink()

    def test_dense_only_synthetic_keeps_experts(self):
        # Regression: synthetic-dense alone must not reprice experts in
        # the file-size estimate either (the old code priced them as
        # uniform IQ4_XS and flipped the embed decision below).
        blob = budget.align256(1048576) * 256
        metas = [(f"L{l}.moe.meta", 56, 27, 1, (56, 0)) for l in range(40)]
        entries = [("embed_tokens", 1017118720, 30, 2, (248320, 2048)),
                   ("L0.moe.blobs", blob, 23, 2, (256, blob)),
                   ("L0.gdn.qkvz", 8192 * 2048 // 256 * 110, 21, 2, (8192, 2048)),
                   ("filler", 2 * GIB, 30, 2, (16, 16))] + metas
        path = write_pack(entries)
        pack = budget.parse_q4iq(path)
        base = budget.budget(pack, int(22.5 * GIB))
        synth = budget.budget(pack, int(22.5 * GIB), synthetic_dense="Q6_K")
        self.assertEqual(synth["experts_bytes"], base["experts_bytes"])
        # .moe.meta bytes (40 x 56 B) count toward the synthetic file
        # estimate even though they never enter the dense slabs.
        expect_est = blob + 40 * 56 + 8192 * 2048 // 256 * 210 + 1017118720 + 2 * GIB
        self.assertEqual(synth["file_bytes"], expect_est)
        self.assertFalse(base["embed_in_uva"])
        self.assertFalse(synth["embed_in_uva"])
        Path(path).unlink()


class TierGateTests(unittest.TestCase):
    def test_small_card_disables_packing(self):
        entries = [("L0.attn.q", 8192 * 2048 // 256 * 136, 23, 2, (8192, 2048))]
        path = write_pack(entries)
        pack = budget.parse_q4iq(path)
        b = budget.budget(pack, 6 * GIB)
        self.assertEqual(b["dense_packed_bytes"], 0)
        b = budget.budget(pack, 6 * GIB, force_mmq=True)
        self.assertGreater(b["dense_packed_bytes"], 0)
        Path(path).unlink()

    def test_embed_boundary_exact_fit_stays_on_gpu(self):
        # file + 5 GiB == card -> NOT UVA (strict > in the engine rule).
        card = int(22.5 * GIB)
        filler = card - 5120 * budget.MIB - 1017118720
        entries = [("embed_tokens", 1017118720, 30, 2, (248320, 2048)),
                   ("filler", filler, 30, 2, (16, 16))]
        path = write_pack(entries)
        b = budget.budget(budget.parse_q4iq(path), card)
        self.assertFalse(b["embed_in_uva"])
        Path(path).unlink()

    def test_embed_uva_override(self):
        entries = [("embed_tokens", 1017118720, 30, 2, (248320, 2048))]
        path = write_pack(entries)
        b = budget.budget(budget.parse_q4iq(path), int(22.5 * GIB),
                          embed_uva=True)
        self.assertTrue(b["embed_in_uva"])
        Path(path).unlink()


class KvAndFitTests(unittest.TestCase):
    def test_kv_formula(self):
        self.assertEqual(budget.kv_bytes(4096, "bf16"), 4096 * 20480 + 1024 * 1320)
        self.assertEqual(budget.kv_bytes(65536, "int8"), 65536 * 10880 + 16384 * 1320)
        self.assertEqual(budget.kv_bytes(4096, "int4"), 4096 * 5760 + 1024 * 1320)
        # Non-multiple-of-4 contexts round the index groups up.
        self.assertEqual(budget.kv_bytes(4097, "int4"), 4097 * 5760 + 1025 * 1320)

    def test_fit_row_marks_exceeds_vram(self):
        # Fixed allocations alone exceeding VRAM must be flagged as OOM,
        # not reported as a benign 0% resident offload.
        b = {"dense_raw_bytes": 23 * GIB, "dense_packed_bytes": 0,
             "embed_gpu_bytes": 0, "experts_bytes": int(2 * GIB)}
        r = budget.fit_row(b, int(22.5 * GIB), 4096, "bf16")
        self.assertTrue(r["exceeds_vram"])
        self.assertEqual(r["experts_resident_bytes"], 0)

    def test_fit_row_reserve_is_not_mandatory(self):
        # Dense+KV+scratch fit exactly, less than the 384 MiB reserve
        # remains: engine would leave 0 experts resident (host RAM),
        # which is a valid offload fit, NOT an OOM. The reserve must
        # not flip exceeds_vram.
        vram = int(22.5 * GIB)
        kv = budget.kv_bytes(4096, "bf16")
        dense = vram - kv - 200 * budget.MIB
        b = {"dense_raw_bytes": dense, "dense_packed_bytes": 0,
             "embed_gpu_bytes": 0, "experts_bytes": int(2 * GIB)}
        r = budget.fit_row(b, vram, 4096, "bf16", scratch_mib=200)
        self.assertFalse(r["exceeds_vram"])
        self.assertEqual(r["experts_resident_bytes"], 0)
        self.assertEqual(r["experts_resident_pct"], 0.0)
        # One MiB more mandatory allocation crosses into real OOM.
        b["dense_raw_bytes"] += budget.MIB
        r = budget.fit_row(b, vram, 4096, "bf16", scratch_mib=200)
        self.assertTrue(r["exceeds_vram"])

    def test_fit_row_exact_fit_is_not_exceeds(self):
        # fixed == VRAM exactly: fits on paper with 0 experts resident.
        b = {"dense_raw_bytes": 0, "dense_packed_bytes": 0,
             "embed_gpu_bytes": 0, "experts_bytes": int(2 * GIB)}
        r = budget.fit_row(b, 384 * budget.MIB, 0, "bf16", reserve_mib=384)
        self.assertFalse(r["exceeds_vram"])
        self.assertEqual(r["experts_resident_bytes"], 0)
        self.assertEqual(r["experts_resident_pct"], 0.0)
        r = budget.fit_row(b, int(22.5 * GIB), 4096, "bf16")
        self.assertFalse(r["exceeds_vram"])

    def test_default_reserve_by_capacity(self):
        self.assertEqual(budget.default_reserve_mib(6 * GIB), 224)
        self.assertEqual(budget.default_reserve_mib(10 * GIB), 384)
        self.assertEqual(budget.default_reserve_mib(int(22.5 * GIB)), 384)
        # Default in fit_row follows the capacity; explicit override wins.
        b = {"dense_raw_bytes": 0, "dense_packed_bytes": 0,
             "embed_gpu_bytes": 0, "experts_bytes": int(2 * GIB)}
        r = budget.fit_row(b, 6 * GIB, 4096, "bf16")
        self.assertEqual(r["fixed_bytes"],
                         budget.kv_bytes(4096, "bf16") + 224 * budget.MIB)
        r = budget.fit_row(b, 6 * GIB, 4096, "bf16", reserve_mib=384)
        self.assertEqual(r["fixed_bytes"],
                         budget.kv_bytes(4096, "bf16") + 384 * budget.MIB)

    def test_fit_row_allowances(self):
        b = {"dense_raw_bytes": 0, "dense_packed_bytes": 0, "embed_gpu_bytes": 0,
             "experts_bytes": int(20 * GIB)}
        r = budget.fit_row(b, int(22.5 * GIB), 4096, "bf16",
                           dflash_mib=165, dflash_lm_mib=108, scratch_mib=100)
        fixed = (budget.kv_bytes(4096, "bf16")
                 + (165 + 108 + 100 + 384) * budget.MIB)
        self.assertEqual(r["fixed_bytes"], fixed)
        self.assertEqual(r["experts_resident_bytes"], int(20 * GIB))

    def test_fit_caps_at_experts_total(self):
        b = {"dense_raw_bytes": 0, "dense_packed_bytes": 0, "embed_gpu_bytes": 0,
             "experts_bytes": int(2 * GIB)}
        r = budget.fit_row(b, int(22.5 * GIB), 4096, "bf16")
        self.assertEqual(r["experts_resident_pct"], 100.0)

    def test_fit_shrinks_with_context(self):
        b = {"dense_raw_bytes": 0, "dense_packed_bytes": 0, "embed_gpu_bytes": 0,
             "experts_bytes": int(30 * GIB)}
        small = budget.fit_row(b, int(22.5 * GIB), 4096, "bf16")
        large = budget.fit_row(b, int(22.5 * GIB), 262144, "bf16")
        self.assertLess(large["experts_resident_pct"], small["experts_resident_pct"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
