<!-- coderabbit-ai-generated:v1 -->

# Turing MoE stile: single-card exit decision

**Close single-card kernel micro-optimization for the measured UD-IQ4_XS, 4K INT8 KV configuration. Move to the two–Quadro RTX 6000 NVLink design.** The largest remaining gate/up cost is in prompt processing. Its weights are already packed for warp loads, the tensor path is active, and the compiler shows no spill traffic to remove. Sparse expert tiles waste arithmetic, but filling them requires more tokens routed to the *same* expert. This is a practical stopping point for exact, low-risk changes, not a claim of hardware saturation.

## Where the time goes

| Stand observation | Gate + up + SiLU | Down projection |
|---|---:|---:|
| Total kernel time across the profiled run (range across modes) | 842–848 ms | 382–385 ms |
| Approximate prefill window (DFlash2 trace) | 788 ms | 355 ms |
| One steady DFlash2 window (14.51 ms wall) | 2.27 ms | Not separately reported |

The [stand receipt](https://github.com/santarinto/qwen4-fast-sm75/blob/217b19f3c9ab0b8a6a737adfedf558702ff3e25c/benchmarks/sm75/qsa-ple-s8tc-4k-int8.json) gives the totals; the per-kernel window cuts behind the 788 ms / 355 ms prefill figures, the 2.27 ms steady gate/up value, and the derived ~93% / 1.56% figures are saved in [sm75-moe-stile-audit-timing-cuts.json](../../benchmarks/sm75/sm75-moe-stile-audit-timing-cuts.json). About 93% of each total falls in prefill. Consecutive PLE lookups straddle forwards, so the steady figure is an attribution estimate. Even cutting gate/up **duration** by 10% would save at most 0.227 ms, or 1.56% of that wall interval, assuming all saved work lies on its critical path. The corresponding steady down value in the same DFlash2 window (1.171 ms, 40 calls) is recorded in the cuts JSON but was not added to this gate/up-only estimate.

## Which kernels actually run

In the [engine dispatch](../../csrc/engine_iq.cu), verify or batch size ≤64 selects the exact path. Thus the 64-token prompt chunks also use plain `*_stile`, not `*_pf_stile`. Routing groups token/slot pairs by expert; grid-stride CTAs take one expert and one output-row tile, then process its assignments eight at a time. For an expert with count *c* > 0, useful token columns occupy *c* / (8 × ceil(*c*/8)) of those tiles. A singleton uses 1/8 even with every warp resident. The trace supplied no expert-count histogram or achieved occupancy.

* **Gate/up (2048 → 512 per projection):** 16 tiles of 32 rows per expert. Eight warps split two row groups × gate/up × two K halves. Each half walks four 256-weight blocks with outer unrolling disabled. Shared partials reunite the halves before SiLU, BF16 rounding and warp Q8_1 quantization. One warp writes 32 adjacent quantized bytes per live token. Changing the split or reassociating the partial sums risks changing those bytes.
* **Down (512 → 2048):** 32 tiles of 64 rows per expert. Four warps each own 16 rows and unroll two K blocks; shared memory holds only token IDs, slots and routing weights. Input is contiguous in expert assignment order. Outputs scatter back by token and slot: lanes with the same token column write adjacent rows, but the whole warp does not write one contiguous row segment. Preserving the separate slot outputs also preserves the subsequent reduction order.
* **Larger, non-verify batches:** the separate prefill family consumes work-list tiles of up to 64 assignments per expert. Its 256-thread CTAs stage padded Q8 words and scales in shared memory, reuse weights across two eight-column subtiles per warp when populated, and skip absent subtiles. The current sm_75 forward guard rejects B > 64 (and verify B > 8), so these compiled kernels are unreachable on this card.

### Weight and activation traffic

In [`stile_kbx_mma_1x8`](../../csrc/kernels_iq_w4.cuh), each of eight 32-weight subgroups loads `q[sub8][lane]`: 32 adjacent `uint2` entries (256 contiguous payload bytes). Four lanes share a row metadata index. IQ4_XS expands nonlinear nibbles through the 16-entry lookup and reconstructs a signed six-bit group scale. Q4_K masks and shifts linear nibbles but must decode scale/min and apply the minimum correction using the Q8_1 scaled activation sum. Both accumulate per subgroup in FP32 after the integer dot. Gate/up gathers Q8_1 blocks by sorted token ID; each four-lane group reads adjacent words, but different tokens need not be adjacent. Masking a tail suppresses invalid activation reads and stores, not the weight load or warp MMA. Coalesced weight addresses alone do not establish bandwidth saturation.

### CUDA 12.8.1 evidence

Archived sm_75 evidence from [compiler baseline `77d2dc5`](SM75-CUDA13-AND-OPTIMIZATIONS.md): [resources](../../benchmarks/sm75/static/q4sm-19/sm75-resources.csv), [ptxas diagnostics](../../benchmarks/sm75/static/q4sm-19/12.8.1-sm75-ptxas.txt.gz) and [SASS counts](../../benchmarks/sm75/static/q4sm-19/sm75-hot-opcodes.csv); format IDs 23 / 12 respectively. Shared bytes are static per CTA. All eight entries have **STACK=0, LOCAL=0, zero spill loads and stores** in those artifacts.

| Kernel | Threads | Registers/thread (IQ4_XS / Q4_K) | Shared bytes | Static IMMA sites (each format) |
|---|---:|---:|---:|---:|
| Gate/up stile | 256 | 80 / 80 | 4,128 | 32 |
| Down stile | 128 | 64 / 64 | 96 | 64 |
| Gate/up pf_stile | 256 | 117 / 127 | 19,200 | 128 |
| Down pf_stile | 256 | 80 / 89 | 18,944 | 64 |

The [sm_75 adapter](../../csrc/kernels_iq_sm75.cuh) implements one logical m16n8k32 S8 dot with four m8n8k16 instructions (two row halves, two K halves). The 32 gate/up sites match eight unrolled subgroups × four instructions; down also unrolls the two K blocks. Neither format shows an IDP or HMMA fallback in these symbols. These are instruction locations, not issue rates or fresh disassembly of the stand executable.

At 65,536 registers and 32 warps per SM, plain gate/up fits at most three CTAs (24 warps); plain down fits at most eight (32 warps). Gate/up already meets its three-block launch bound. Raising it to four would require ≤64 registers/thread; forcing a cap risks spills or recomputation. Shared capacity is not the limiting resource for either plain kernel. Without sector, stall or active-warp counters, neither a cache hint nor a different schedule has an identified bottleneck to remove.

## Why exit here

[L2 streaming (#17)](https://github.com/santarinto/qwen4-fast-sm75/pull/17) measured 1.000×. [Packed Q5_K SK4 lookahead (#20)](https://github.com/santarinto/qwen4-fast-sm75/pull/20) slowed its BT=1 kernel by 8–9% and decode by 0.9%; it was reverted. These concern other paths, but weaken the case for another speculative load change. Steady PLE lookup was only 4–7 µs median.

[Rank #4: native INT4 MMA](SM75-ARCH-OPPORTUNITIES.md) doubles K per instruction only when both operands fit four bits. IQ4_XS indices are not signed linear weights. Q4_K can be recentered with a group correction, but exact Q8 activations still need multiple nibble products and recombination. W4A4 requantization changes results. None is an exact drop-in speedup. Retain the existing math, zero-stack/local gates and sm_80 byte-identity requirement.

Start the dual-card design with peer-access and bridge bandwidth/latency measurements, then budget activation transfers for a contiguous layer split against the measured single-card baseline. Report capacity and single-request latency separately: a second card can improve residency while successive layers still execute serially.
