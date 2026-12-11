# Q4SM-29 audit: 64-bit KV addressing in QSA (sm_75)

Motivation: a similar Turing FP8 stack lost KV pages when a 32-bit byte
offset crossed 2 GiB. Our layout differs (per-layer KV tensors, not one
paged pool), but the same class of bug would silently read/write the wrong
token row. This note records every KV/index offset site that was audited on
`main` (8f920ec) and the regression test that locks the behaviour.

## Verdict

All hot KV paths already compute element offsets in `size_t`:

| Site | Offset expression | Type / bound |
|---|---|---|
| KV store `k_qsa_qkv_rope_store_kv_iq` (`kernels_iq_sm86.cuh`) | `base_k/base_v = (size_t)store_pos * 2 + kh`, then `* 256` / `* 128` | `size_t` |
| Index group write, same kernel | `(size_t)g * 128`, scales `[(size_t)g]` (hardened in this change) | `size_t` |
| Compact commit `k_qsa_kv_compact_commit_iq` | `s_row/d_row = (size_t)(base_pos + src) * 2 + kh` | `size_t` |
| Split-KV stage1 (`sm86`) and GQA-8 variant | `kv_base = (size_t)pos * 2 + kh`, scales `kv_base * 8` | `size_t` |
| FP16-TC GQA (`kernels_iq_w4.cuh`) | same `kv_base` pattern; `part_O` writes via `(size_t)` casts | `size_t` |
| Index scoring (`sm86`, batched in `w4`) | `(size_t)gn * 128`, `(size_t)tok * scores_stride` | `size_t` |
| Top-512 group select | row pointer `(size_t)b * scores_stride`; in-row index `< valid_g` | bounded by groups |
| DFlash ctx KV (`DF_SLIDING_WIN=2048`) | `(size_t)slot * 2 * 128` | `size_t`, window-bounded |
| Host allocations (`engine_iq.cu`) | `(size_t)max_seq * 2 * 256 * sizeof(...)`, scores `(size_t)idx_batch * max_groups * ...` | `size_t` |

Remaining `int` values are token positions and counts (`pos`, `valid_len`,
`base_pos`). They are bounded by `max_seq`, itself an `int` engine
parameter; no allocatable configuration approaches 2^31 tokens. The only
arithmetic on item counts that could overflow in principle was the
split-KV chunk partition (`n_items + n_splits - 1`, `sp * chunk`); those
now compute in `int64_t` inside the kernel bodies (no signature changes).

## Regression test

`tests/sm75_kv64_test.cu` exercises the production store and split-KV
kernels directly:

- Short context: split-KV output vs a host FP32 reference (no degradation).
- Long offset: token 4,400,000 in BF16 KV starts at element offset
  2.25e9 (> INT_MAX) and byte offset ~4.5 GiB (> 2 GiB). The store kernel
  must land its row exactly there (neighbours stay zero), and split-KV
  attention over a top-k group containing that token must reproduce the
  host-computed score/weights. Any int32 truncation of the address breaks
  both checks.
- The same far row is also read through `k_qsa_gqa8_f16tc_iq<0>` with
  `n_splits=16` (the configuration the engine launches on sm_75), with the
  target group placed in split 3 and the tail item in split 15 — not split
  0 — and the per-split partials combined on the host exactly like
  stage-2. This covers the production GQA kernel's split addressing, not
  just the sm86 split-KV kernel.

Build and run (one reserved sm_75 GPU):

```bash
nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_75 \
  tests/sm75_kv64_test.cu -o build/sm75_kv64_test
./build/sm75_kv64_test
```
