<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:22aff474be89d698a22532cb077e0e4c760ad9eb9d14139d60547fd65b4c0b18 -->

# TU102: IQ4_XS payload cache policy

**Decision:** leave the production default at 0. Test one change: load the 8-byte packed weight pair per lane through L2 with `-DQ4SM_SM75_IQ4XS_OPT=1`. This applies to IQ4_XS dense S8 unpacking and the MoE 1x8 super-tile helper on sm_75. It changes neither layout nor traffic requested in bytes. The intended gain is fewer activation and metadata evictions; a weight hit that would have come from L1 can become more expensive. No throughput result is available from compilation.

## Which kernels actually run?

The launch predicates matter more than the family names. In this revision sm_75 caps prompt chunks at 64. The forward pass chooses the exact branch for verify **or B ≤ 64**. Resident IQ4_XS experts use the gate/up and down **decode-named** super-tile kernels even during prompt processing. The two `*_pf_stile` kernels assemble successfully but live behind the opposite branch. Their 64-row shared activation tile is not an optimization target for this stand. Likewise the two `*_t1` DP4A expert entries are gated on both matrices lacking super-tile support. Changing the dense matmul selector does not turn off expert repacking. Check the actual matrix types in the pack and record a kernel trace for each workload.

* **Raw dense decode:** each 136-byte block holds 128 nibble bytes and eight header bytes for 256 weights. One sub-block consumes 16 packed bytes and one 36-byte Q8_1 activation block per token, ignoring sharing and cache-line amplification. Four unpacked words feed eight dependent signed DP4As per token, then the six-bit group scale and activation scale enter FP32 arithmetic. The K=2048 multi-row kernel already stages 8 × 64 × 36 = 18,432 activation bytes; its wide path checks alignment before a pair load. Subwarp and one-row kernels distribute the same dot across different numbers of lanes. Do not change the shuffle tree to chase occupancy.
* **Dense S8:** a warp reads 256 contiguous payload bytes (eight aligned 32-byte sectors) and 32 bytes of scales per 16 × 32 tile. BT groups reuse the unpacked weights in registers. Different output tiles reuse the same activation panel. Split-K warps work on different K slices; shared memory in the SK4 epilogue holds partial **outputs**. Moving weights into it would require a producer, another read and synchronization. The 64-row kernel gives each of its four warps a separate weight tile.
* **MoE:** a 2,176-byte super-tile holds eight such 256-byte payloads plus 128 bytes of group metadata. For each sub-block the helper expands two words per lane, uses four m8n8k16 operations per logical m16n8k32 and scales immediately. Separate output row halves share the B fragment. Gate and up traverse distinct weight panels; the down projection consumes quantized intermediates. Repeated expert selection or multiple token groups can give the payload real L1 reuse, especially during prefill. A cache hint is a trade, not a reduction in mandatory reads.

## Ranked experiments

| Rank | Kernel and mechanism | Expected opportunity / exactness risk | Decision |
|---|---|---|---|
| 1 | S8 dense tile step and active MoE 1x8: change only the naturally aligned uint2 payload load from the compiler default to .cg. | Highest coverage on the production pack; conditional on limited weight reuse. Low numerical risk: immutable addresses, operands, accumulator order and FP32 scaling expressions are identical. | Implemented. Keep scale, pointer and activation loads cacheable. |
| 2 | K=2048 DP4A: shared carveout versus cached activations. | At 32 KiB shared, only one 18 KiB CTA fits; at 64 KiB up to three fit before register limits. Low numerical risk, but shrinking L1 can evict weight sectors and other kernels may prefer the opposite split. | Profile active CTAs and L1 sectors first; small dense dispatch share under S8 limits end-to-end gain. |
| 3 | DP4A LUT and scheduling: interleave the next nibble word with the current dot/scale chain. | The nonlinear LUT already uses four packed constants and PRMT; there is no indexed global LUT load to eliminate. A tightly packed 16-byte shared LUT spans only four words on distinct banks: same-word reads broadcast. Its drawback is per-index extraction, added loads and initialization, not a necessary bank conflict. More live fragments can cross a register allocation boundary. | Keep PRMT/selector logic. Measure eligible warps and dependency stalls before extending live ranges. Static INT32 and FFMA interleaving cannot establish simultaneous execution. |
| 4 | Prefill shared-tile layout and ldmatrix. | The 65-word shared stride in the large MoE prefill helper maps eight four-lane groups onto just eleven banks per scalar read. Stride 68 would separate them but costs 768 bytes/block and changes producer conflicts. Medium implementation risk from the lane map. | No expected gain on this dispatch. Active S8 kernels feed register fragments directly; staging weights just for LDSM is extra work. |
| 5 | Launch bounds / different split-K widths. | Extra residency helps only if issue stalls and enough CTAs are available. Stricter bounds may introduce spills; changing split-K can change the FP32 reduction tree. | Retain launches and grouping. Use the per-instance limits below to choose profile candidates. |

## Reproduce the offline audit

Use the CUDA 12.8.1 development toolkit (nvcc V12.8.93), a C++17 host compiler and Python 3. Run from the repository root. The following retains full verbose reports, cubins and disassembly locally.

```bash
set -euo pipefail
for sm in 75 80; do
  for opt in 0 1; do
    out="build-audit/sm${sm}-v${opt}"
    mkdir -p "$out"
    export NVCC_PREPEND_FLAGS="-DQ4SM_SM75_IQ4XS_OPT=$opt -Xptxas=-v"
    bash tools/ci_compile_iq.sh "$sm" "$out" 2>"$out/ptxas.log"
    python3 tools/check_ptxas_spills.py "$out/ptxas.log"
  done
done
unset NVCC_PREPEND_FLAGS
```

**Compile receipt:** both switch values compiled for sm_75 and sm_80. In each of the four engine builds, all 693 verbose ptxas function reports had zero stack frame, spill stores and spill loads; cuobjdump reported zero STACK and LOCAL for all 693 entries. The complete sm_80 cubins were byte-identical (SHA-256 `e678068765d04664bc86a37f0c01c5fd0f46f3422a69ec4b502b8af19d6041b3`). The complete default sm_75 SASS matched a separate build of unmodified base `1f90978` (disassembly SHA-256 `31a22a0851a9983237142e568bceb13c17dfc5ba9404b662c6845a148a116619`). CPU tile and Python unit tests passed. Stand orchestration was exercised with synthetic output including a deliberate token mismatch. No hardware parity, sanitizer or speed result is implied.

## Generated code and residency

The following are instruction addresses in two sm_75 **engine** entries, not probe kernels. In `k_s8tc_packed_64r<23,2,true>`, follow the backward branch: the payload load, LUT selection, integer MMA and FP32 accumulation are inside the K loop. Excerpts omit intervening instructions.

```text
                           flag 0                                    flag 1
0380  LDG.E.64.CONSTANT.SYS R2, [R2]              LDG.E.64.STRONG.GPU R2, [R2]
0780  LDG.E.U16.CONSTANT.SYS R6, [R34+-0x10]      LDG.E.U16.SYS R6, [R34+-0x10]
0920  PRMT R11, R11, R10.reuse, 0xf6eaddcf        same
0b00  IMMA.8816.S8.S8 R10, R38.reuse.ROW, R32.reuse.COL, RZ   same
0c80  FFMA.FTZ R28, R3, R4, R28                   same
0de0  @!P0 BRA 0x310                              same

k_moe_down_s8tc_stile<23>, second payload slice:
flag 0: 05b0  LD.E.64.SYS R14, [R36+0x180]
flag 1: 0620  LDG.E.64.STRONG.GPU R14, [R30+0x180]
```

The explicit policy replaces 16 generic 64-bit loads in the unrolled down projection. Both versions contain 256 PRMT, 64 IMMA and 64 FFMA there. In the dense example ptxas **also** changed the implicit cache encoding of two 16-bit scale loads, though the scale source expression is untouched. The A/B measures this complete generated instruction stream. For the raw `k_ggml_mmvq_32<23,1,true>`, both variants have two predicated 64-bit payload loads, byte loads and PRMT on the unaligned path, eight IDP.4A.S8.S8 and one FFMA. The byte fallback is needed for views; a static count that sums both paths overstates the aligned cost.

For the two BT=4 split-K part kernels, registers drop from 66 to 64. At 128 threads the allocation moves from 9 to 8 units of 256 registers per warp, so eight CTAs can fit instead of seven. Other specializations gain registers without losing a resident warp in the table. The large gate/up prefill entry at 117 registers is limited to two 256-thread CTAs even with 64 KiB shared. Raising launch bounds to force a third could cause spills for a kernel that does not run here.

Entries below are selected by mangled template argument 23 (IQ4_XS); false/true is the output specialization. Single values mean identical before and after; arrows give 0 → 1. Counts are static instructions per full function, including tails and output conversion. For example, 16 PRMT for one pair in the dense inner body already select both low and high nibbles with register/immediate constants. No shared LUT banks are involved. `sk4x8_part` is defined but has no engine instantiation. Additional dense consumers of the same unpack helper include packed argmax, draft top-k, fused HC up and packed dequantization; the two-build gate covers them too.

Warps/SM is the **upper bound**, assuming the 64 KiB shared carveout, zero dynamic shared, 65,536 registers, 32 warps, and the actual 128/256-thread launches. Round registers per warp up to 256, shared bytes up to 256, then fit whole CTAs against all limits. Divide by 32 for occupancy; small grids, routing and scheduler stalls can all reduce achieved utilization.

| IQ4_XS instantiation | Registers/thread | Shared B/CTA | Warps/SM | LDG.64.STRONG.GPU | PRMT / IDP / IMMA / FFMA (baseline) | sm_80 registers / shared bytes (both) |
|---|---:|---:|---:|---:|---:|---:|
| `k_ggml_mmvq_1row_256<23,1,false>` | 46 | 32 | 32 | 0 | 45 / 8 / 0 / 1 | 32 / 32 |
| `k_ggml_mmvq_1row_256<23,1,true>` | 46 | 32 | 32 | 0 | 44 / 8 / 0 / 1 | 32 / 32 |
| `k_ggml_mmvq_1row_256<23,8,false>` | 64 | 256 | 32 | 0 | 52 / 64 / 0 / 8 | 48 / 256 |
| `k_ggml_mmvq_1row_256<23,8,true>` | 64 | 256 | 32 | 0 | 44 / 64 / 0 / 8 | 48 / 256 |
| `k_ggml_mmvq_32<23,1,false>` | 47 | 0 | 32 | 0 | 45 / 8 / 0 / 1 | 31 / 0 |
| `k_ggml_mmvq_32<23,1,true>` | 47 | 0 | 32 | 0 | 44 / 8 / 0 / 1 | 31 / 0 |
| `k_ggml_mmvq_32<23,8,false>` | 64 | 0 | 32 | 0 | 51 / 64 / 0 / 8 | 48 / 0 |
| `k_ggml_mmvq_32<23,8,true>` | 64 | 0 | 32 | 0 | 44 / 64 / 0 / 8 | 48 / 0 |
| `k_ggml_mmvq_32_k2048_sx<23,8,4,false>` | 106 | 18432 | 12 | 0 | 375 / 512 / 0 / 64 | 56 / 18432 |
| `k_ggml_mmvq_32_k2048_sx<23,8,4,true>` | 106 | 18432 | 12 | 0 | 352 / 512 / 0 / 64 | 56 / 18432 |
| `k_ggml_mmvq_subwarp<23,1,16,false>` | 35 | 0 | 32 | 0 | 45 / 8 / 0 / 1 | 31 / 0 |
| `k_ggml_mmvq_subwarp<23,1,16,true>` | 35 | 0 | 32 | 0 | 44 / 8 / 0 / 1 | 31 / 0 |
| `k_ggml_mmvq_subwarp<23,1,8,false>` | 36 | 0 | 32 | 0 | 45 / 8 / 0 / 1 | 31 / 0 |
| `k_ggml_mmvq_subwarp<23,1,8,true>` | 36 | 0 | 32 | 0 | 44 / 8 / 0 / 1 | 31 / 0 |
| `k_ggml_mmvq_subwarp<23,8,16,false>` | 64 | 0 | 32 | 0 | 52 / 64 / 0 / 8 | 32 / 0 |
| `k_ggml_mmvq_subwarp<23,8,16,true>` | 64 | 0 | 32 | 0 | 44 / 64 / 0 / 8 | 32 / 0 |
| `k_ggml_mmvq_subwarp<23,8,8,false>` | 64 | 0 | 32 | 0 | 52 / 64 / 0 / 8 | 32 / 0 |
| `k_ggml_mmvq_subwarp<23,8,8,true>` | 64 | 0 | 32 | 0 | 44 / 64 / 0 / 8 | 32 / 0 |
| `k_moe_down_s8tc_pf_stile<23>` | 80 | 18944 | 24 | 0 | 128 / 0 / 64 / 64 | 80 / 18944 |
| `k_moe_down_s8tc_stile<23>` | 64 | 96 | 32 | 0→16 | 256 / 0 / 64 / 64 | 48 / 96 |
| `k_moe_down_t1<23>` | 37 | 0 | 32 | 0 | 44 / 8 / 0 / 1 | 30 / 0 |
| `k_moe_gu_silu_q8_t1<23>` | 60 | 2432 | 32 | 0 | 517 / 128 / 0 / 16 | 40 / 2432 |
| `k_moe_gu_silu_s8tc_pf_stile<23>` | 117 | 19200 | 16 | 0 | 262 / 0 / 128 / 128 | 117 / 19200 |
| `k_moe_gu_silu_s8tc_stile<23>` | 80 | 4128 | 24 | 0→8 | 130 / 0 / 32 / 58 | 80 / 4128 |
| `k_s8tc_packed_16r_sk2x4_part<23,1>` | 58→61 | 2048 | 32 | 0→3 | 48 / 0 / 12 / 12 | 48 / 2048 |
| `k_s8tc_packed_16r_sk2x4_part<23,2>` | 54→52 | 2048 | 32 | 0→1 | 16 / 0 / 8 / 8 | 40 / 2048 |
| `k_s8tc_packed_16r_sk2x4_part<23,4>` | 66→64 | 2048 | 28→32 | 0→1 | 16 / 0 / 16 / 16 | 56 / 2048 |
| `k_s8tc_packed_16r_sk4<23,1,false>` | 52→53 | 2048 | 32 | 0→3 | 49 / 0 / 12 / 12 | 39 / 2048 |
| `k_s8tc_packed_16r_sk4<23,1,true>` | 52→53 | 2048 | 32 | 0→3 | 48 / 0 / 12 / 12 | 39 / 2048 |
| `k_s8tc_packed_16r_sk4<23,2,false>` | 51 | 2048 | 32 | 0→1 | 18 / 0 / 8 / 8 | 40 / 2048 |
| `k_s8tc_packed_16r_sk4<23,2,true>` | 51 | 2048 | 32 | 0→1 | 16 / 0 / 8 / 8 | 40 / 2048 |
| `k_s8tc_packed_16r_sk4<23,4,false>` | 71 | 2048 | 28 | 0→1 | 20 / 0 / 16 / 16 | 48 / 2048 |
| `k_s8tc_packed_16r_sk4<23,4,true>` | 71 | 2048 | 28 | 0→1 | 16 / 0 / 16 / 16 | 48 / 2048 |
| `k_s8tc_packed_16r_sk8<23,1,false>` | 52→53 | 4096 | 32 | 0→3 | 49 / 0 / 12 / 12 | 39 / 4096 |
| `k_s8tc_packed_16r_sk8<23,1,true>` | 52→53 | 4096 | 32 | 0→3 | 48 / 0 / 12 / 12 | 39 / 4096 |
| `k_s8tc_packed_16r_sk8<23,2,false>` | 52→54 | 4096 | 32 | 0→1 | 18 / 0 / 8 / 8 | 40 / 4096 |
| `k_s8tc_packed_16r_sk8<23,2,true>` | 52→54 | 4096 | 32 | 0→1 | 16 / 0 / 8 / 8 | 40 / 4096 |
| `k_s8tc_packed_16r_sk8<23,4,false>` | 69 | 4096 | 24 | 0→1 | 20 / 0 / 16 / 16 | 48 / 4096 |
| `k_s8tc_packed_16r_sk8<23,4,true>` | 69 | 4096 | 24 | 0→1 | 16 / 0 / 16 / 16 | 48 / 4096 |
| `k_s8tc_packed_16r_sk8x4_part<23,1>` | 58→61 | 2048 | 32 | 0→3 | 48 / 0 / 12 / 12 | 48 / 2048 |
| `k_s8tc_packed_16r_sk8x4_part<23,2>` | 54→52 | 2048 | 32 | 0→1 | 16 / 0 / 8 / 8 | 40 / 2048 |
| `k_s8tc_packed_16r_sk8x4_part<23,4>` | 66→64 | 2048 | 28→32 | 0→1 | 16 / 0 / 16 / 16 | 56 / 2048 |
| `k_s8tc_packed_64r<23,1,false>` | 44→47 | 0 | 32 | 0→3 | 52 / 0 / 12 / 12 | 32 / 0 |
| `k_s8tc_packed_64r<23,1,true>` | 44→47 | 0 | 32 | 0→3 | 48 / 0 / 12 / 12 | 32 / 0 |
| `k_s8tc_packed_64r<23,2,false>` | 44 | 0 | 32 | 0→1 | 24 / 0 / 8 / 8 | 40 / 0 |
| `k_s8tc_packed_64r<23,2,true>` | 44 | 0 | 32 | 0→1 | 16 / 0 / 8 / 8 | 40 / 0 |
| `k_s8tc_packed_64r<23,4,false>` | 64 | 0 | 32 | 0→1 | 32 / 0 / 16 / 16 | 48 / 0 |
| `k_s8tc_packed_64r<23,4,true>` | 64 | 0 | 32 | 0→1 | 16 / 0 / 16 / 16 | 48 / 0 |
| `k_s8tc_packed_dual_16r_sk4<23,1>` | 52 | 2048 | 32 | 0→3 | 49 / 0 / 12 / 12 | 39 / 2048 |
| `k_s8tc_packed_dual_16r_sk4<23,2>` | 51→52 | 2048 | 32 | 0→1 | 18 / 0 / 8 / 8 | 40 / 2048 |
| `k_s8tc_packed_dual_16r_sk4<23,4>` | 70 | 2048 | 28 | 0→1 | 20 / 0 / 16 / 16 | 48 / 2048 |

## GPU stand

Reserve one idle Quadro RTX 6000. Set MODEL, PLE and DFLASH to the same Q4SM-32 artifacts used for the baseline; record their hashes, toolkit, driver, clock range, power limit, ECC state, revision and expert residency. Use the same clock and power settings throughout. Run the script from the repository root; raw engine logs and logits are private temporary files.

```bash
export CUDA_VISIBLE_DEVICES=0
Q4SM_IQ_MATMUL_MODE=s8tc bash tools/verify_sm75_iq4xs_opt.sh > s8tc-pairs.txt
Q4SM_IQ_MATMUL_MODE=dp4a bash tools/verify_sm75_iq4xs_opt.sh > dp4a-pairs.txt
```

1. Gate A: each 33-token greedy row must match baseline nospec for both engines and eager/graphed linear verify. Include board prompts, a 64-token chunk, a tail, a crossing of position 2051 and a sparse prompt. No hybrid path exists in this sm_75 CLI. Require byte-for-byte equal Q4LG headers and FP16 prompt logits across the 65-token fixture. This tests the precision exported by the engine; it is not an internal FP32 decode-logit trace.
2. Require clean memcheck, racecheck (including warnings) and synccheck summaries with exact tokens and matching acceptance on each path. The eager override selects verify/commit; other engine work can still use graphs. Run the repository accuracy/KLD gate against the same production pack before promotion. Require no loss against the baseline on identical fixtures.
3. Six pairs alternate A/B and B/A after one warm-up request per process. Report per-prompt paired ratios and their median/spread for prompt tok/s, nospec decode tok/s and DFlash2 decode tok/s. Report accepted draft tokens and verify steps separately. With stop disabled and 33 outputs, the anchor precedes 32 emitted verify tokens; on sm_75 the final T is clipped. One token per step is the target prediction, the rest are draft matches.
4. Profile separately from timing. Compare duration, global load sectors, L1/L2 hits, DRAM bytes, eligible warps and long-scoreboard stalls for the actual IQ4_XS kernels at matching prompts. Separate cold first reads from warmed repeats. Promote only if all correctness gates pass, the paired gain survives order reversal and run-to-run variation, and neither decode nor prefill has a repeatable regression. Otherwise retain default 0.

<!-- /coderabbit-ai-generated:v1 -->
