#!/usr/bin/env python3
"""VRAM fit calculator for .q4iq packs: will this recipe fit, at what context?

Mirrors the placement rules the IQ engine applies at load time
(csrc/engine_iq.cu init and csrc/kernels_iq_w4.cuh tile sizes):

  * embed_tokens goes to zero-copy UVA RAM when the card has < 20 GiB or
    file_bytes + 5 GiB > card_bytes, otherwise it stays in VRAM (BF16).
  * Dense tensors of s8tc-eligible types (Q8_0, Q4_0, IQ4_XS, Q4_K, Q5_K,
    Q6_K; 2-D, K % 32 == 0, N >= 16) are repacked into 16x32 tiles.
  * Routed experts keep their raw blob bytes (stile repack is in-place,
    same size) and fill whatever VRAM remains after dense slabs, KV,
    states/scratch and the reserve; the rest stays in host RAM.
  * KV per QSA token: BF16 20480 B, INT8 10880 B, INT4 5760 B, plus
    1320 B of INT8 index keys per 4-token group.

Usage:
  python3 tools/iq_pack_budget.py PACK.q4iq [--vram-gib 21.99 --card-gib 22.5]
      [--dflash-mib 165] [--dflash-lm-mib 108] [--scratch-mib N]
      [--dp4a] [--embed-uva] [--force-mmq]
      [--synthetic-experts IQ4_XS] [--synthetic-dense Q6_K]
      [--synthetic-lm-head Q6_K]

--synthetic-experts TYPE replaces the routed-expert total with the uniform
formula (all 40x256 experts at TYPE block size) while keeping the dense
slabs of the given pack, for recipe what-if analysis. --synthetic-dense
TYPE likewise retypes every quantized dense tensor of the pack (F32/BF16
norms and embeddings untouched). --synthetic-lm-head TYPE recomputes
only the lm_head slab entry.
"""
import argparse
import struct
import sys

GIB = 1024 ** 3
MIB = 1024 ** 2

Q4IQ_MAGIC = 0x31514934514E434E
ENTRY_FMT = "<128sQQII4q"
ENTRY_SIZE = struct.calcsize(ENTRY_FMT)  # 184

TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 27: "I64",
    29: "IQ1_M", 30: "BF16",
}
# GGML block bytes per block (block size in elements is 256 unless noted).
BLOCK_BYTES = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "I64": (1, 8),
    "Q4_0": (32, 18), "Q8_0": (32, 34), "IQ4_NL": (32, 18),
    "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210),
    "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98),
    "IQ3_S": (256, 110), "IQ2_S": (256, 82), "IQ4_XS": (256, 136),
    "IQ1_S": (256, 50), "IQ1_M": (256, 56),
}
# s8tc packed tile bytes per 16x32 tile (512 weights), kernels_iq_w4.cuh.
S8TC_TILE_BYTES = {
    "Q8_0": 544, "Q4_0": 288, "IQ4_XS": 288,
    "Q4_K": 320, "Q5_K": 384, "Q6_K": 448,
}
QUANT_TYPES = {"Q4_0", "Q8_0", "IQ4_NL", "Q4_K", "Q5_K", "Q6_K", "IQ2_XXS",
               "IQ2_XS", "IQ3_XXS", "IQ3_S", "IQ2_S", "IQ4_XS", "IQ1_S", "IQ1_M"}
KV_BYTES_PER_TOKEN = {"bf16": 20480, "int8": 10880, "int4": 5760}
INDEX_BYTES_PER_GROUP = 1320  # per 4 tokens
NUM_LAYERS = 40
NUM_EXPERTS = 256
EXPERT_VALUES = NUM_LAYERS * NUM_EXPERTS * 3 * 2048 * 512  # 32,212,254,720
LM_HEAD_N, LM_HEAD_K = 248320, 2048


def align256(x):
    return (x + 255) & ~255


def parse_q4iq(path):
    # Read only the 512 KiB header reserve; a pack is ~19 GiB and the
    # tensor payloads are never needed for budget math.
    with open(path, "rb") as f:
        data = f.read(512 * 1024)
    magic, _ver, n, _data_start, total = struct.unpack_from("<QIIQQ", data, 0)
    if len(data) < 32 + n * ENTRY_SIZE:
        raise ValueError(f"truncated .q4iq header in {path}")
    if magic != Q4IQ_MAGIC:
        raise ValueError(f"not a .q4iq file: {path}")
    entries = []
    for i in range(n):
        name, off, nbytes, gtype, ndim, s0, s1, _s2, _s3 = struct.unpack_from(
            ENTRY_FMT, data, 32 + i * ENTRY_SIZE)
        entries.append({
            "name": name.split(b"\0")[0].decode("ascii"),
            "offset": off, "nbytes": nbytes, "gtype": gtype,
            "ndim": ndim, "shape": (s0, s1),
        })
    return {"total_size": total, "entries": entries}


def packed_dense_bytes(gtype_name, n, k):
    tile = S8TC_TILE_BYTES[gtype_name]
    return align256(((n + 15) >> 4) * (k >> 5) * tile)


def raw_bytes(gtype_name, n):
    bs, nb = BLOCK_BYTES[gtype_name]
    return (n // bs) * nb


def _expert_file_bytes(gtype_name):
    """On-disk bytes of one routed expert at a uniform type (3 segments)."""
    bs, nb = BLOCK_BYTES[gtype_name]
    seg = (512 * 2048 // bs) * nb
    seg = (seg + 63) & ~63  # packer align64 between gate/up/down segments
    return NUM_LAYERS * NUM_EXPERTS * 3 * seg


def budget(pack, vram_bytes, card_bytes=None, force_mmq=False, dp4a=False,
           embed_uva=False, synthetic_experts=None,
           synthetic_dense=None, synthetic_lm_head=None):
    """Return the placement breakdown in bytes (mirrors engine init).

    vram_bytes is usable VRAM (fit), card_bytes is the total card size
    the engine compares in its embed/packing tier rules (they differ:
    cudaMemGetInfo total vs free on a 23040 MiB card is 22.5 vs ~21.99
    GiB). dp4a mirrors Q4SM_IQ_MATMUL_MODE=dp4a (no dense s8tc tiles);
    packed tiles also require a >=7 GiB card unless force_mmq (the
    sm_75 s8tc override) is set.
    """
    entries = pack["entries"]
    if card_bytes is None:
        card_bytes = vram_bytes
    file_bytes = sum(e["nbytes"] for e in entries)
    if synthetic_experts or synthetic_dense or synthetic_lm_head:
        # Estimate the what-if file size so the embed UVA rule sees the
        # synthetic recipe, not the base pack on disk. Only the parts a
        # synthetic flag actually replaces change; experts stay as-is
        # unless --synthetic-experts is given. The .moe.meta records
        # (40 x 56 B) count toward the file size the embed rule sees,
        # even though they never enter the dense slabs below.
        meta_bytes = sum(e["nbytes"] for e in entries if ".moe.meta" in e["name"])
        if synthetic_experts:
            est = _expert_file_bytes(synthetic_experts) + meta_bytes
        else:
            est = sum(e["nbytes"] for e in entries if ".moe.blobs" in e["name"]) + meta_bytes
        for e in entries:
            if ".moe.blobs" in e["name"] or ".moe.meta" in e["name"]:
                continue
            tname = TYPE_NAMES.get(e["gtype"], str(e["gtype"]))
            if e["name"] == "lm_head" and synthetic_lm_head:
                est += raw_bytes(synthetic_lm_head, LM_HEAD_N * LM_HEAD_K)
            elif synthetic_dense and tname in QUANT_TYPES:
                numel = 1
                for d in e["shape"][:e["ndim"]]:
                    numel *= d
                est += raw_bytes(synthetic_dense, numel)
            else:
                est += e["nbytes"]
        file_bytes = est
    embed_in_uva = (embed_uva or card_bytes < (20 * GIB)
                    or file_bytes + (5120 * MIB) > card_bytes)
    packed_enabled = (not dp4a) and (card_bytes >= (7 * GIB) or force_mmq)
    dense_raw = dense_packed = 0
    embed_gpu = 0
    by_type = {}
    experts_bytes = 0
    for e in entries:
        tname = TYPE_NAMES.get(e["gtype"], str(e["gtype"]))
        by_type[tname] = by_type.get(tname, 0) + e["nbytes"]
        if ".moe.blobs" in e["name"] or ".moe.meta" in e["name"]:
            continue
        if e["name"] == "embed_tokens":
            if not embed_in_uva:
                embed_gpu = align256(e["nbytes"])
            continue
        if e["name"] == "lm_head" and synthetic_lm_head:
            g = synthetic_lm_head
            if g in S8TC_TILE_BYTES and packed_enabled:
                dense_packed += packed_dense_bytes(g, LM_HEAD_N, LM_HEAD_K)
            else:
                dense_raw += align256(raw_bytes(g, LM_HEAD_N * LM_HEAD_K))
            continue
        n_rows, k_cols = e["shape"]
        eff_type = tname
        eff_nbytes = e["nbytes"]
        if synthetic_dense and tname in QUANT_TYPES:
            eff_type = synthetic_dense
            numel = 1
            for d in e["shape"][:e["ndim"]]:
                numel *= d
            eff_nbytes = raw_bytes(eff_type, numel)
        can_pack = (packed_enabled and eff_type in S8TC_TILE_BYTES and e["ndim"] == 2
                    and k_cols % 32 == 0 and (n_rows >= 16 or force_mmq))
        if can_pack:
            dense_packed += packed_dense_bytes(eff_type, n_rows, k_cols)
        else:
            dense_raw += align256(eff_nbytes)
    for e in entries:
        if ".moe.blobs" in e["name"]:
            blob_sz = e["nbytes"] // NUM_EXPERTS
            experts_bytes += NUM_EXPERTS * align256(blob_sz)
    if synthetic_experts:
        experts_bytes = uniform_experts_bytes(synthetic_experts)
    return {
        "file_bytes": file_bytes,
        "embed_in_uva": embed_in_uva,
        "embed_gpu_bytes": embed_gpu,
        "dense_raw_bytes": dense_raw,
        "dense_packed_bytes": dense_packed,
        "experts_bytes": experts_bytes,
        "by_type_bytes": by_type,
    }


def kv_bytes(tokens, mode):
    return tokens * KV_BYTES_PER_TOKEN[mode] + ((tokens + 3) // 4) * INDEX_BYTES_PER_GROUP


def default_reserve_mib(capacity_bytes):
    """Expert-placement reserve by effective card capacity (engine rule:
    224 MiB below 10 GiB cards, else 384 MiB)."""
    return 224 if capacity_bytes < 10 * GIB else 384


def fit_row(b, vram_bytes, tokens, kv_mode, dflash_mib=0, dflash_lm_mib=0,
            scratch_mib=0, reserve_mib=None):
    if reserve_mib is None:
        reserve_mib = default_reserve_mib(vram_bytes)
    fixed = (b["dense_raw_bytes"] + b["dense_packed_bytes"] + b["embed_gpu_bytes"]
             + kv_bytes(tokens, kv_mode)
             + (dflash_mib + dflash_lm_mib + scratch_mib + reserve_mib) * MIB)
    room = max(0, vram_bytes - fixed)
    resident = min(b["experts_bytes"], room)
    pct = 100.0 * resident / b["experts_bytes"] if b["experts_bytes"] else 100.0
    # Mandatory allocations (dense + KV + dflash/scratch allowances)
    # alone exceeding VRAM is an OOM configuration, not a "0 % resident"
    # offload: flag it so callers do not read it as a successful fit.
    # The expert reserve is NOT mandatory in that sense: when less than
    # the reserve remains, the engine simply leaves 0 experts in VRAM
    # and keeps them in host RAM. The reserve therefore stays in the
    # resident-bytes computation above but out of the OOM check.
    mandatory_bytes = fixed - reserve_mib * MIB
    return {"fixed_bytes": fixed, "experts_resident_bytes": resident,
            "experts_resident_pct": pct, "exceeds_vram": mandatory_bytes > vram_bytes}


def uniform_experts_bytes(gtype_name):
    bs, nb = BLOCK_BYTES[gtype_name]
    per_expert = 3 * 2048 * 512 // bs * nb
    return NUM_LAYERS * NUM_EXPERTS * align256(per_expert)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pack", help=".q4iq pack file")
    ap.add_argument("--vram-gib", type=float, default=22.5,
                    help="usable VRAM in GiB (default 22.5 = 23040 MiB card)")
    ap.add_argument("--card-gib", type=float, default=None,
                    help="total card VRAM for tier rules (default: --vram-gib; "
                         "pass 22.5 with --vram-gib 21.99 on a 23040 MiB card)")
    ap.add_argument("--dflash-mib", type=float, default=0,
                    help="extra VRAM for the DFlash2 drafter slab")
    ap.add_argument("--dflash-lm-mib", type=float, default=0,
                    help="extra VRAM for the compact DF2 lm_head slab (~108 MiB)")
    ap.add_argument("--scratch-mib", type=float, default=0,
                    help="extra allowance for states/scratch/graphs")
    ap.add_argument("--dp4a", action="store_true",
                    help="mirror Q4SM_IQ_MATMUL_MODE=dp4a (no dense s8tc tiles)")
    ap.add_argument("--embed-uva", action="store_true",
                    help="force embed_tokens to UVA (engine --embed-uva/force flag)")
    ap.add_argument("--force-mmq", action="store_true",
                    help="mirror Q4SM_IQ_MATMUL_MODE=s8tc (pack N<16 rows too)")
    ap.add_argument("--synthetic-experts", choices=sorted(BLOCK_BYTES),
                    help="replace experts with a uniform-type what-if")
    ap.add_argument("--synthetic-dense", choices=sorted(BLOCK_BYTES),
                    help="retype every quantized dense tensor (what-if)")
    ap.add_argument("--synthetic-lm-head", choices=sorted(BLOCK_BYTES),
                    help="replace lm_head with a what-if type")
    args = ap.parse_args(argv)

    pack = parse_q4iq(args.pack)
    vram = int(args.vram_gib * GIB)
    card = int(args.card_gib * GIB) if args.card_gib else vram
    b = budget(pack, vram, card_bytes=card, force_mmq=args.force_mmq,
               dp4a=args.dp4a, embed_uva=args.embed_uva,
               synthetic_experts=args.synthetic_experts,
               synthetic_dense=args.synthetic_dense,
               synthetic_lm_head=args.synthetic_lm_head)

    def gib(x):
        return f"{x / GIB:.3f} GiB"

    print(f"pack: {args.pack} ({gib(pack['total_size'])} file)")
    if args.synthetic_experts:
        print(f"synthetic experts: uniform {args.synthetic_experts} "
              f"({gib(b['experts_bytes'])})")
    if args.synthetic_dense:
        print(f"synthetic dense: all quantized dense -> {args.synthetic_dense}")
    if args.synthetic_lm_head:
        print(f"synthetic lm_head: -> {args.synthetic_lm_head}")
    bpw = 8 * b["experts_bytes"] / EXPERT_VALUES
    print(f"embed_tokens: {'UVA host RAM' if b['embed_in_uva'] else 'VRAM ' + gib(b['embed_gpu_bytes'])}")
    print(f"dense raw slab: {gib(b['dense_raw_bytes'])}")
    print(f"dense s8tc-packed slab: {gib(b['dense_packed_bytes'])}")
    src = "uniform " + args.synthetic_experts if args.synthetic_experts else "from pack"
    print(f"routed experts ({src}): {gib(b['experts_bytes'])} ({bpw:.2f} bpw effective)")
    print("file bytes by type: " + ", ".join(
        f"{k}={v / GIB:.3f}" for k, v in sorted(b["by_type_bytes"].items(),
                                                key=lambda kv: -kv[1])))
    print(f"\nfit in {args.vram_gib:.2f} GiB usable VRAM "
          f"(reserve {default_reserve_mib(card)} MiB, dflash {args.dflash_mib:.0f}+{args.dflash_lm_mib:.0f} MiB, "
          f"scratch allowance {args.scratch_mib:.0f} MiB):")
    print(f"{'context':>10} {'kv':>5} {'KV+idx':>9} {'experts resident':>18} {'%':>7}")
    for tokens in (4096, 16384, 65536, 262144):
        for mode in ("bf16", "int8", "int4"):
            r = fit_row(b, vram, tokens, mode, args.dflash_mib,
                        args.dflash_lm_mib, args.scratch_mib,
                        reserve_mib=default_reserve_mib(card))
            pct_str = "EXCEEDS" if r["exceeds_vram"] else f"{r['experts_resident_pct']:.1f}%"
            print(f"{tokens:>10} {mode:>5} {kv_bytes(tokens, mode) / GIB:>8.3f}G "
                  f"{r['experts_resident_bytes'] / GIB:>16.3f}G {pct_str:>7}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
