# H2 Stage 2: Compact Q6_K 3360-byte TP2 stile — byte and performance analysis

Status: **analysis only; no production Q6_K stile kernel is implemented or measured.** Quantitative performance numbers below are pre-measurement scenario bounds, not benchmark claims. The specification distinguishes the existing engine path from the proposed compact layout so that no modeled saving is mistaken for an actual one.

## 1. Current Q6_K TP2 MoE path (code-grounded)

`csrc/engine_iq.cu` loads each rank's row shard in TP2 and, unless an explicit compatible stile option is active, sets `lw.tp2_stile_gu/dn=false` for Q6_K. The existing `Q4SM_TP2_Q8_STILE` option only matches Q8_0. For Q6_K, launch dispatch therefore takes:

- GU: `k_tp2_moe_gu_silu_q8_pf<GGML_TYPE_Q6_K>` from `csrc/kernels_tp2.cuh` for the routed/prefill path; B=1 uses `k_tp2_moe_gu_silu_q8_t1`. These call `dot256_sub8_typed<Q6_K>` in `csrc/ggml_iq_common.cuh`.
- DN: `k_moe_down_grouped<GGML_TYPE_Q6_K>` from `csrc/kernels_iq_sm86.cuh`, also calling `dot256_sub8_typed<Q6_K>`. This TP2 code is shared as a templated implementation; TP2 passes local rank row pointers and `dn_off`.

Canonical `block_q6_K` is 210 B for K=256: `ql[128] + qh[64] + scales[16] + half d[2]`. Thus one 16-row x 256-K tile is exactly 16*210=**3360 B**. Current Q6_K raw traffic is that same 3360 B per tile before cache/sector effects; there is no additional compact-layout copy in the default path.

Local dimensions per TP2 rank (from engine sharding) are GU 256 output rows x K=2048 for each of gate and up; DN 1024 output rows x K=512. Consequently, per expert/rank the logical weight payload read once is:

- GU: 2 * 256 * 8 * 210 = **860,160 B** (two projections, eight Q6_K superblocks per row).
- DN: 1024 * 2 * 210 = **430,080 B**.
- Combined: **1,290,240 B = 1.230 MiB/expert/rank**. Eight selected experts across 40 layers would represent 412,876,800 B = 393.7 MiB/rank per one-token decode if every selected expert payload came from external memory exactly once. This is a logical cold-read bound, not actual DRAM traffic: L1/L2 reuse, repeated token assignments, and memory transactions change it.

For a CTA output-tile work unit, GU's `blk` covers 32 rows and processes K=2048 (8 superblocks): 32*8*210=53,760 B for one projection; both G and U total **107,520 B** before reuse. DN's output tile is 8 rows in the raw grouped kernel and K=512 (2 superblocks), i.e. **3,360 B per CTA tile**; a whole rank-local expert DN matrix remains 430,080 B. This is the useful logical accounting; a request/sector count needs an actual profiler trace.

The raw Q6_K decoder in `dot256_sub8_q6_K` maps `sub8=0..7`: `ip=sub8>>2`, `qg=sub8&3`, `ql_off=64*ip+32*(qg&1)`, `ql_shift=(qg>=2?4:0)`, `qh_off=32*ip`, `qh_shift=2*qg`. It loads packed `ql`/`qh`, recenters the unsigned six-bit values by 32 using `__vsub4`, reads two signed scales per 32-element subgroup (each scale applies to 16), and combines `d * scale` with the activation scale and integer dot. The actual dot is **DP4A**, not MMA: for each token/subgroup it has 8 signed-byte vectors and accumulates the eight 4-byte pieces into two integer sums using `__dp4a`, then scales and adds to FP32 `acc[t]`. No shared-memory weight staging occurs in the raw helper.

Current GU shared memory in `k_tp2_moe_gu_silu_q8_pf`: `s_x[8][64]` of 36-byte `block_q8_1` = 18,432 B, plus `s_act[8][32]` floats = 1,024 B, total **19,456 B/CTA**. B=1 `k_tp2_moe_gu_silu_q8_t1` stages `s_x[64]` = 2,304 B and `s_act[32]` = 128 B, total **2,432 B/CTA**. Raw DN grouped path has no explicit shared array in its shown kernel. These are current allocations, not a proposed stile kernel's measured footprint.

## 2. Compact 3360-B layout and exact tradeoff

The compact unit is a **lossless permutation** for 16 rows and one K=256 block per row. It is not a compression versus raw GGML: input and output are both 3360 B, so theoretical payload reduction against current Q6_K TP2 is **0 B (0%)**. The advantage sought is transaction coalescing and lane-friendly field placement, not lower nominal bytes.

Wire layout for a tile `(row_band, k_superblock)`:

```text
bytes 0..3071: q-payload, 8 groups * 16 rows * 24 B
  group g = sub8 0..7; row r=0..15; local K positions 0..31
  each group-row payload: packed low 4-bit plane[16] then high 2-bit plane[8]
bytes 3072..3327: scales, 8 groups * 16 rows * 2 signed int8 values
bytes 3328..3359: d, 16 rows * original 16-bit FP16 bit pattern
```

For group `g`, let `ip=g>>2`, `qg=g&3`. For each source local index `j=0..31`, canonical `ql` source is `ql[64*ip+32*(qg&1)+j]`; select nibble shift 0 for qg 0/1, shift 4 for qg 2/3. Canonical `qh` source is `qh[32*ip+j]`; extract two bits at `2*qg`. Pack the resulting 32 low nibbles into 16 bytes in increasing j order, and the 32 high 2-bit values into 8 bytes in increasing j order. Signed `scale[2*g]` and `[2*g+1]` follow in the scale plane. Each row's raw FP16 `d` bits are copied verbatim to the d-plane. Inverse mapping restores every canonical byte (including FP16 payloads and signed-scale encodings).

Proposed warp mapping is one warp per group-row tile: lanes 0..31 cover logical j=lane; each lane loads its low nibble and two high bits, performs `q=(lo | hi<<4)-32`, then packs four signed bytes per lane group for the existing S8 operand convention. However, current `stile_kbx_mma_1x8` has no Q6_K specialization, and `s8tc_tile_q6_K` is **448 B per 16x32 tile**; eight such tiles cost 3584 B, 224 B (6.25%) more than the compact 3360 B. Existing dense Q6_K repack/decode paths in `kernels_iq_w4.cuh` build/consume that 448-B format and use `mma_m16n8k32_s8` (lowered on sm_75 to the existing m8n8k16 sequence). They do not currently consume the proposed 3360-B format. A production compact consumer must be implemented and verified before this layout can claim any instruction saving.

The existing raw code executes eight `__dp4a` operations per Q6_K subgroup/token after unpack. A compact MMA consumer would additionally unpack low/high fields and stage/reuse operands; no source inspection alone proves that it wins. A safe initial target is <=80 registers/thread and <=19,456 B shared/CTA for GU, with no spill. SM75 has 65,536 32-bit registers/SM and 64-KiB shared-memory maximum per SM; CTA occupancy depends on actual registers and carveout. The current raw Q6_K code's ptxas resource count is not isolated in this analysis, so no exact baseline register count is asserted.

## 3. Forecast versus current main (pre-measurement)

Assumptions: same TP2 placement, fixed prompts and accepted-token count, no-tree DFlash2; gains are positive speed changes in throughput. Since compact Q6_K stores the same 210 bytes per 256 weights as raw Q6_K, the bandwidth-only payload ceiling is zero. Best-case upside comes only from lower transaction waste and/or replacing repeated scalar unpack/DP4A work with an efficient MMA path. The current raw decoder's eight DP4A steps per subgroup make a modest compute-side opportunity plausible, but unpack instructions and routing/launch overhead limit it. Without device counters or an implemented kernel, uncertainty is intentionally wide.

| Opt-in vs `Q4SM_TP2_Q6K_STILE=0` | Prefill | Decode | E2E | Persistent VRAM delta |
|---|---:|---:|---:|---:|
| `gu` | **0 to +4%** | **0 to +2%** | **0 to +2%** | **0 MiB** |
| `gu+dn` | **0 to +6%** | **0 to +3%** | **0 to +3%** | **0 MiB** |

VRAM is modeled at zero because the compact repack has the same bytes as raw and should be in-place; temporary repack scratch is host-side in the design. A GPU staging buffer would add transient VRAM and is not included. These are forecast bounds, not results. E2E intervals are narrower because other target-model work and DFlash2 scheduling remain unchanged. For a Q6_K-only workload the relevant operator speedup could approach the upper bound; mixed-quant impact scales with the fraction of routed GU/DN time actually Q6_K.

### Roofline and comparison to PR #36

Peak per GPU is 672 GB/s. The theoretical cold-read lower bound for a complete TP2 expert pair is 1.230 MiB / 672 GB/s = **1.92 us per expert/rank**, before activations, routing, transactions, or compute; it is not the measured service time. Compact layout reduces that payload by zero, so it cannot improve this lower bound. Any increase must come from transaction efficiency or unpack/compute. A notional 10% transaction reduction on only 50% of the operator time yields at most about 5% operator-time reduction (Amdahl); end-to-end change is smaller still.

PR #36 Q8_0 TP2 stile reported +3.60% prefill and +2.11% decode on GU, and +9.43% prefill / +2.85% decode / +4.36% E2E on GU+DN (using the current prompt's comparison figures). Q8_0 has an 8-bit integer payload with an established lane-packed consumer and achieved real gains; Q6_K has bitplane unpack, signed scale application, and no production TP2 stile consumer yet. It would be unjustified to project Q8_0's larger gains onto Q6_K. The forecast therefore caps GU+DN prefill below the reported Q8_0 result and gives a zero-gain floor for unpack overhead, cache hits, or insufficient coalescing. Decode's serial layer chain and small work size make launch/unpack cost more exposed, hence the lower decode range.

**#1 risk:** field unpack and scale bookkeeping increases instruction count/register live ranges enough to erase coalescing gains or spill, especially CUDA 12.8 sm_80. Mitigation: keep ql/qh words and scales live only for one subgroup, process a single four-byte MMA fragment at a time, keep FP32 accumulators minimal, compile sm_75 first, require <=80 registers/zero spills, then check sm_80 with headroom; retain the raw path as the default and reject any candidate with spills or parity differences.

## 4. Correctness and acceptance requirements

- Preserve Q6_K signed scales, raw `d` bits, exact FP32 accumulation order, GU SiLU/BF16/Q8_1 epilogue, DN weighted scatter, and downstream reduction order.
- Dispatch knob must be exactly `Q4SM_TP2_Q6K_STILE=0|gu|gu+dn`, default 0, TP2-only, Q6_K-only, without altering Q8_0 or single-GPU code paths.
- CPU oracle: `-Wall -Wextra -Werror`, repack/inverse byte exact, decoder against the canonical GGML mapping, explicit fixtures, reduction association positive and negative controls, and dispatch truth table.
- GPU test: exact allocation tails, multiple work items, variable counts including zero-count experts, GU/DN modes, all inter Q8_1 bytes and final `part8` parity; run sanitizer.
- Barrier audit: enumerate all shared writers/readers and every barrier edge, including loop conditions, continue/early exits. Do not publish a kernel until this audit and actual sm_75/sm_80 resource gates are complete.
