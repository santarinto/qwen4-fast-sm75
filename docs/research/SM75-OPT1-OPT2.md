<!-- coderabbit-ai-generated:v1 -->

# Q4SM-22/23: IQ loads and batched IQ2_XS on Turing

## What changed

All raw IQ MMVQ variants (warp, subwarp, single row and K=2048) share `dot256_sub8_typed` in `csrc/ggml_iq_common.cuh`. The gate/up and down DP4A kernels reuse this helper. Only the four MMVQ variants and single-token down opt into wide loads on sm_75; Ampere retains its existing loader. Packed tensor-core tiles and FP16 dequantization have separate loaders.

| Raw format | Finding and decision |
|---|---|
| IQ4_XS | 136 bytes/block; payload at byte 8. A lane consumes 16 consecutive bytes: use two 64-bit reads. A 16-byte read is not aligned on every block. |
| IQ1_M | 56 bytes/block; the eight scale bytes start at 48. On sm_75 read them together; select the half-scale nibbles and lane scale in registers. Keep scalar scales on Ampere: widening raised the CUDA 12.8.1 B=4 probe from 48 to 56 registers. Neighboring lanes reuse these bytes; this need not reduce DRAM bytes. |
| IQ4_NL, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS | Respective strides 18, 110, 98, 82, 74, 66, with payload starting at 2. Adjacent blocks alternate alignment modulo four. Keep paired halfword reads. Individual scale/high-bit bytes already serve multiple values; wider reads can duplicate adjacent lanes' work. |
| Other raw GGML types | Q4_0/Q8_0 also start quants after a half; Q4_K/Q5_K already use word reads for contiguous planes; Q6_K uses paired halfwords. Q8_1 activations stride by 36 bytes, supporting word reads but not uniform 64-bit alignment. |

Static assertions check the offsets and strides; each vector read also checks the actual pointer. The fallback copies exactly eight bytes. This preserves the existing packed format and supports views displaced by four bytes. Vectorization reduces load instructions on the aligned path; a branch and the fallback add code. Establish sector and time savings on the bench before treating this as a speedup.

For `k_moe_gu_silu_q8_pf<IQ2_XS>`, main unrolled both eight-token accumulator arrays alongside decoded weights. The candidate retains token order, the eight-token shared activation tile and reduction order, but computes two groups of four. Weights may be decoded more often. A shorter live range is useful only if enough registers are released for another resident CTA.

## Static evidence

Base `ad48704` (merged #8/#9/#10); candidate `3642628`. For **all 686 production engine entry points** in each build, ptxas and cuobjdump agree on registers and stack. STACK, LOCAL, spill stores and spill loads are **zero**, before and after, for all four compiler/target pairs.

Each cell below is **registers/thread (resident warps/SM)**, base → candidate. For gate/up, 256 threads/CTA use 19,456 bytes of static shared memory; down uses 128 threads/CTA. With 65,536 registers/SM allocated in 256-register warp units, 127 and 128 registers/thread both admit two gate/up CTAs. Both tiles fit in shared memory. The warp ceilings are 32 on sm_75 and 64 on sm_80. Thus 8 → 16 warps is **25% → 50%** on Turing and **12.5% → 25%** on sm_80. These are theoretical limits at the stated launch dimensions. No audited variant lost residency; on sm_80 only IQ2_XS prefill changed its resource counts.

| CUDA | Target | IQ2_XS batched gate/up | IQ4_XS single-token down | IQ1_M single-token down |
|---|---|---:|---:|---:|
| 12.8.1 | sm_75 | 169 → 127 (8 → 16) | 34 → 37 (32 → 32) | 41 → 36 (32 → 32) |
| 12.8.1 | sm_80 | 168 → 127 (8 → 16) | 30 → 30 (64 → 64) | 32 → 32 (64 → 64) |
| 13.5.1 | sm_75 | 188 → 128 (8 → 16) | 34 → 37 (32 → 32) | 41 → 36 (32 → 32) |
| 13.5.1 | sm_80 | 169 → 128 (8 → 16) | 30 → 30 (64 → 64) | 32 → 32 (64 → 64) |

The [per-kernel measurements](../../benchmarks/sm75/static/q4sm-22-23.csv) also cover all production MMVQ entries for both changed formats and **every** engine specialization exceeding 128 registers/thread on sm_75 under either compiler. The high-register gate/up siblings are Q6_K, IQ2_XXS, IQ3_XXS, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS and IQ1_M. Outside gate/up, the only other entries above 128 are Q5_K and IQ1_M K=2048 shared-X MMVQ, both output types. Their 18,432-byte shared tile is a second residency limit. Next experiments: four-token staging in IQ2_S and IQ1_M gate/up; assess weight re-decode cost. For misaligned MMVQ views, test dispatching on the tensor alignment once per launch to remove fallback instructions from the hot loop.

On sm_75 the float B=1 warp MMVQ SASS gained two 64-bit LDG sites in IQ4_XS and one in IQ1_M, under both compilers. Counts include both sides of the alignment guard, so static instruction totals do not measure memory transactions. Applying the loader across all users was rejected: under CUDA 13.5.1 on sm_75, IQ4_XS prefill went from 124 to 200 registers and IQ1_M single-token gate/up from 64 to 70. Both lost theoretical residency. Only pure MMVQ and single-token down opt in, only on sm_75.

To reproduce the measurements, run the following from each revision with each pinned Ubuntu 22.04 devel image listed in the [compiler study](SM75-CUDA13-AND-OPTIMIZATIONS.md). `--cubin` measures the production engine translation unit; no GPU is required.

```bash
set -eu
for sm in 75 80; do
  nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_$sm --cubin \
    -Xptxas=-v,-warn-spills csrc/engine_iq.cu -o engine-$sm.cubin 2>ptxas-$sm.log
  cuobjdump --dump-resource-usage engine-$sm.cubin > resources-$sm.txt
done
```

## Two-card verification

Run from a full checkout of the PR in Bash, once per toolkit (12.8.1 and 13.5.1) with its `nvcc`, Compute Sanitizer and a compatible driver. The base commit must be available locally. No model or network is needed. Both builds use the candidate's **same probe source**. Run each card independently. The script saves all binaries and raw outputs in the specified directory.

```bash
# Run once in each matching toolkit environment; choose a fresh output directory.
bash tools/verify_iq_opt1_opt2.sh results-12.8.1   # CUDA 12.8.1
bash tools/verify_iq_opt1_opt2.sh results-13.5.1   # CUDA 13.5.1
```

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:3bed5d1cc1c3f8beead0ef44486d8279b113026403952b7cf2e0743e78e7a34f -->

Pass: both devices report CC 7.5; every process exits zero, memcheck reports zero errors, and every output matches byte for byte. The load probe compares IQ4_XS and IQ1_M at both pointer alignments through warp MMVQ, both subwarp widths, shared-X MMVQ, split-K and single-token expert down. It checks that all expected outputs are written and finite before comparing bytes. IQ2_XS compares the full 64-expert Q8_1 output including scales and also checks the first expert against one-token launches.

<!-- /coderabbit-ai-generated:v1 -->

For performance, use an idle card and repeat the following with each build. Choose a Turing-compatible Nsight Compute. Compare identical launches: seeding and serial oracle work are outside the profiled kernel. This prefill path is not exercised by a serial S1 prompt.

```bash
out=results-12.8.1  # repeat with results-13.5.1
for gpu in 0 1; do
  export CUDA_VISIBLE_DEVICES=$gpu
  for rev in base candidate; do
    ncu --kernel-name-base demangled -k regex:k_moe_gu_silu_q8_pf --launch-count 1 \
      --metrics sm__warps_active.avg.pct_of_peak_sustained_active,gpu__time_duration.sum \
      "$out/$rev-iq2_xs_prefill" 64 "$out/discard.bin"
    ncu --kernel-name-base demangled -k regex:k_ggml_mmvq_32 \
      --metrics dram__bytes_read.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,gpu__time_duration.sum \
      "$out/$rev-iq_mmvq_load" "$out/discard.bin"
  done
done
```

Reject a consistent kernel-time regression even if occupancy increases. Compare aligned and fallback cases separately. Confirm any improvement on representative production sizes and unprofiled end-to-end runs; use the [S2 quality and parity protocol](../SM75-S2.md) before deployment. No achieved occupancy, numerical GPU results or timings were measured here.
