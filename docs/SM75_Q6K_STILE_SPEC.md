# TP2 Q6_K 3360-byte stile: byte and lane specification

This document specifies the size-preserving Q6_K layout used by the sm_75 TP2
MoE kernels. The executable definition is `csrc/moe_q6k_stile.hpp`; its host
oracle is `tests/sm75_q6k_stile_repack_test.cpp`. This is a storage format for
local expert matrix shards, not a change to GGUF/Q6_K wire bytes on disk.

## Contract and shape

A canonical GGML `block_q6_K` represents 256 weights in 210 bytes:

```text
ql[128] | qh[64] | scales[16] (signed int8) | d (binary16, 2 bytes)
```

A stile is exactly 16 adjacent matrix rows by one 256-element K block:

```text
16 rows * 210 bytes = 3360 bytes
```

The transform is therefore capacity-neutral and keeps all TP2 expert blob,
rank-half, and layer offsets unchanged. Supported host repack shapes require
`N > 0`, `N % 16 == 0`, `K > 0`, and `K % 256 == 0`; the source pointer must
be 16-byte aligned. Invalid inputs are rejected before modifying the source.
There is no padded row or partial-Q6-block encoding. Current TP2 local shards
(G/U `256 x 2048`, down `1024 x 512`) satisfy the contract. Token-count tails
are a separate GEMM concern and are masked by the kernels; they do not change
this weight layout.

## Matrix and stile offsets

Let `r` be a matrix row, `kbx = floor(k / 256)`, `k` a K coordinate, and
`r0 = r % 16`. For row-major raw weights, the raw block address is:

```text
raw + r * (K / 256) * 210 + kbx * 210
```

A stile band contains the 16 rows for one `kbx`. Its index in the repacked
matrix is `r_tile * (K / 256) + kbx`, where `r_tile = floor(r / 16)`. Thus:

```text
stile_base = packed + (r_tile * (K / 256) + kbx) * 3360
```

Inside each 3360-byte stile, all offsets are byte offsets and are multiples of
16:

| Region | Offset | Shape | Size | Meaning |
|---|---:|---:|---:|---|
| `ql` | 0 | `[8][32][2] uint32` | 2048 B | Eight 32-wide K sub-blocks, 32 lanes, two row words |
| `qh` | 2048 | `[8][32] uint32` | 1024 B | Two-bit high planes for the same sub-block/lane |
| `sc` | 3072 | `[16][16] int8` | 256 B | Canonical signed Q6_K scales, row then scale index |
| `d` | 3328 | `[16] uint16` | 32 B | Canonical binary16 super-block scale bits, one per row |

The C++ type `s8tc_stile_q6_K` has static assertions for total size and each
region boundary. No header, padding, or per-stile side metadata is present.

## Lane-to-byte mapping

For K within a Q6_K super-block, write `sub8 = floor(k / 32)` and `j = k %
32`. A warp lane has coordinates:

```text
 gid  = r0 % 8                  // row pair index, 0..7
 gth  = floor((j % 16) / 4)     // 4-byte group, 0..3
 byte = j % 4                   // byte inside a uint32, 0..3
 half = floor(j / 16)           // K16 scale half, 0 or 1
 row_hi = floor(r0 / 8)          // 0 for row gid, 1 for row gid+8
 lane = 4 * gid + gth            // 0..31
 field = 2 * half + row_hi       // qh field 0..3
```

The four operand fragments in one lane are:

| Operand | Matrix row | K positions in the sub8 | `ql` word | `qh` field |
|---|---|---|---|---|
| `a0` | `gid` | `4*gth + byte` (`j=0..15`) | word 0, low nibble | 0 |
| `a1` | `gid+8` | `4*gth + byte` (`j=0..15`) | word 1, low nibble | 1 |
| `a2` | `gid` | `16 + 4*gth + byte` (`j=16..31`) | word 0, high nibble | 2 |
| `a3` | `gid+8` | `16 + 4*gth + byte` (`j=16..31`) | word 1, high nibble | 3 |

For a given `sub8`, the warp loads 32 consecutive `uint2` values from `ql`
(256 payload bytes) and 32 consecutive `uint32` values from `qh` (128 bytes).
The field order in each qh byte is `a0` in bits 1:0, `a1` in 3:2, `a2` in
5:4, and `a3` in 7:6. In the packed storage, each 32-bit ql word's four bytes
correspond to `byte=0..3`; each byte's low/high nibble holds the matching
`j` and `j+16` low four bits.

The exact helpers `q6k_stile_lane_of`, `q6k_stile_code`, and
`q6k_stile_set_code` in the host header implement this mapping. The device
consumer `stile_q6_K_mma_sub8` loads the same `uint2`/`uint32` fragments.

## Q6_K low/high bits and signed conversion

Let `c` be the canonical unsigned six-bit code, `lo = c & 0xf`, and
`hi = (c >> 4) & 3`. The raw GGML wire arrangement uses `lo` in the appropriate
low/high nibble of `ql` and `hi` in one of four two-bit fields of `qh`. The
stile preserves `lo` unchanged and stores the two-bit high field biased by
XORing its high bit:

```text
encoded_hi = hi ^ 2
encoded_byte = lo | (encoded_hi << 4)
operand_byte = encoded_byte | ((encoded_byte & 0x20) * 6)
```

`operand_byte` is the sign-extended int8 representation of `c - 32`, the
signed Q6_K integer consumed by S8 MMA. Equivalently, the XOR flips bit 5 to
make the six-bit two's-complement sign bit visible, then bits 6 and 7 are
filled from bit 5. The multiply-by-six mask is safe here because the selected
bit is only `0x20`, yielding `0xc0` without cross-byte carries. The device
helper `stile_q6_K_unpack_a` applies this operation lane-wise; the host helper
`q6k_stile_decode_lane_host` mirrors it. The host test checks all 64 possible
codes against `c - 32`.

## Scales, dequantization and reductions

Scale index is per 16 weights, not per 32-wide MMA step:

```text
scale_idx = 2 * sub8 + half
weight_float_scale(row, sub8, half) = float(d[row]) * float(sc[row][scale_idx])
```

`d` retains its exact 16-bit binary16 payload; the signed `sc` bytes are copied
verbatim. The two `k=16` integer dots are kept separate because they use
independent scales. For each row/token output and sub8, the FP32 operation is
kept as the raw Q6_K helper's low-half-fused expression:

```text
acc = fma(fma(d*sc[2*sub8], dot0,
              (d*sc[2*sub8+1])*dot1), activation_d8, acc)
```

The raw and stile reductions retain their established TP2 K-block order and
reduction tree. The Q6_K kernel path uses two `mma_m16n8k16_s8` wrapper calls
per sub8, one per scale half. On sm_75, each call issues two native
`m8n8k16` S8 MMAs, for four native instructions per sub8. Other architectures
retain safe generic compile-time paths; this representation and kernel
dispatch are selected for the sm_75 TP2 path.

## Golden raw/repacked fixture

`golden_fixture()` in the host test builds an aligned zero-filled raw 16x256
matrix and sets selected codes (other codes are zero):

| Row | K positions | Canonical codes |
|---:|---|---|
| 0 | 0..3 | `0, 1, 32, 63` |
| 0 | 16..19 | `16, 31, 48, 47` |
| 1 | 0..3 | `4, 5, 6, 7` |
| 8 | 0..3 | `63, 32, 1, 0` |
| 8 | 16..19 | `0, 16, 32, 48` |

It also puts signed scales `-8..7` and `d=0x3555` in row 0, and scales
`(-7,11)` and `d=0x3c00` in row 8. Repacked little-endian fragment literals
are independently asserted:

```text
ql[0][lane 0][word 0] = 0xff00f100   // row 0: both nibble planes
ql[0][lane 0][word 1] = 0x0001000f   // row 8: row-pair word 1
ql[0][lane 4][word 0] = 0x07060504   // row 1 is lane 4
qh[0][lane 0]         = 0x4918f2b6   // all four row/half fields
```

The fixture additionally checks the region byte offsets, scale and `d` bits,
compares every decoded code for rows 0 and 8 to a direct GGML-order decoder,
and requires byte-exact raw -> stile -> raw round trip. The broader host test
covers random and edge-byte fixtures at small and actual TP2 local shapes,
all lane operands and metadata, invalid shapes/alignment, and non-mutation on
rejection.

## Production parity test and run commands

The GPU parity harness `tests/sm75_tp2_q6k_stile_test.cu` compares production
raw and Q6_K stile GU/DN paths at TP2-local dimensions, with random, edge,
finite, directed FMA, and Q8_1 vector fixtures. It checks output bits and
write masks, including incomplete assignment tails. It also covers the
coupled GU -> merge -> DN path. On a Turing host with the CUDA 13.5.1 toolchain:

```bash
g++ -O2 -std=c++17 -Wall -Wextra -Werror -Icsrc \
  tests/sm75_q6k_stile_repack_test.cpp -o /tmp/q6k-stile-host
/tmp/q6k-stile-host

nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_75 \
  -Xptxas=-v,-warn-spills tests/sm75_tp2_q6k_stile_test.cu \
  -o /tmp/sm75-tp2-q6k-stile
compute-sanitizer --tool memcheck --error-exitcode 1 /tmp/sm75-tp2-q6k-stile
/tmp/sm75-tp2-q6k-stile
```

The host suite is part of repository CI. GPU compilation, sanitizer, and
runtime parity require the target CUDA/Turing environment and are not replaced
by the host round-trip test.

## Benchmarking questions (not answered by this layout test)

The format preserves capacity and exact Q6_K codes; it does not itself prove a
throughput gain. On the two-card, PCIe-only sm_75 rig, benchmark with the
existing PR #40 path as the matched control and compare Q6_K `gu`, `gu+dn`, and
raw fallback in alternating order. Record per-stage and end-to-end results,
including the dflash2 `--no-tree` accept rate, clocks/power, and whether the
repack/startup cost is excluded. In particular verify:

- does the paired K16 MMA/unpack cost or the Q6_K metadata traffic dominate on
  Turing at actual routed expert counts?
- do rank-local tensor-parallel transfers overlap GU/DN work over PCIe, or does
  communication hide the local-kernel savings?
- do the existing two accumulator scales and per-row metadata increase
  register pressure or reduce occupancy versus the Q8_0/Q4_K stile paths?
- do the whole-run metrics improve beyond the reported PR #40 control
  (prefill 1358.3 tok/s, decode 199.9 tok/s, accept 2.9911, E2E 482.6 tok/s)
  without a parity, quality, or memory-safety regression?

No new 2x RTX 6000 timing or quality result is claimed by this change.
