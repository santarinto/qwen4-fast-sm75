# SM75 kernel optimization audit

**qwen4-fast-sm75 · e258c535dd9943aa3a3cdafe05bb8e9771f89feb · UD-IQ4_XS (R1) · CUDA 12.8.1 · Quadro RTX 6000**

## Decision

**Batch assignments across adjacent exact slices at the same layer. Start with plain stile at 128 prompt rows.** This exploits the largest visible waste, repeated expert tiles with empty token columns. Keep dense, recurrent, attention and router calls at their original widths. Compare 256 rows next. Enable the heavier prefill kernels only where measured expert counts pay for their staging and their arithmetic passes a byte comparison.

**For dense projections, first remove redundant activation address work and tail handling from full BT=4 tiles.** Keep the four K streams intact. Test wider weight reuse separately. An isolated Q5_K improvement is unlikely to deliver 5% overall. The credible second route to 5% is a change that transfers to multiple frequently executed packed formats.

No stand result establishes a new 5% decode win. The best decode experiment is reducing routed work at very small assignment counts. Measure exposed graph gaps before spending a verify cycle optimizing launch overhead.

### Evidence and accounting

All engine behavior, line anchors and baseline resources below come from `SM75-ENGINE-DIGEST.md` at e258c53. Historical timing comes from `SM75-QSA-PLE-S8TC.md` (95fc832 trace and f735ea5 experiment), `SM75-MOE-STILE-AUDIT.md` and the supplied README. Hardware accounting and prior controls follow `SM75-REPACK-RESEARCH.md` and `SM75-ARCH-OPPORTUNITIES.md`. Historical binaries differ from the audited revision. All new code below is schematic. All forecasts are conditional engineering estimates. No new SASS, counters, equality tests or stand timings were collected.

| Observation | Correct use |
|---|---|
| README 2K/4K means, INT8 KV, 32 generated | Nospec 1345.8 prefill / 105.6 decode, linear 1338.7 / 138.4 tok/s. The supplied same-pack llama.cpp cell is pending. Use 2211 as a target. No reference-kernel attribution follows from these data. |
| 4K trace configuration | One TU102, 65,536 INT8 slots, forced packed S8TC, chunk 64, 10,240/10,240 resident experts, embedding and PLE via UVA. Timing runs give 1328.4–1329.3 nospec and 1321.1–1324.8 linear prefill. |
| Nospec summed GPU durations | 1392.65 / 3846.7 ms = **36.2%** for all packed S8TC across prefill and generation. Q5_K BT=4 BF16 SK4 contributes 379.70 ms, **9.87%** of that sum. Raw MMQ has zero calls. Concurrent kernels and trace overhead prevent direct conversion to wall fractions. |
| Approximate linear prefill cut | Gate/up 788 ms + down 355 ms over ~3096 ms at 1323 tok/s gives a 0.369 proxy. The 65th PLE lookup cuts through the final forward. |
| Approximate linear steady cut | 14.51 ms, gate/up 2.270 ms, down 1.171 ms, all SK4 3.408 ms. PLE boundaries straddle forwards. Compare time per committed token at identical acceptance. |

At 4096 tokens, 1339 → 2211 tok/s means 3059 → 1853 ms, **39.44% less time**. For exclusive wall fractions `f`, local speed ratios `s` and added time `h` as a fraction of baseline, use `S = 1 / (1 − Σ f(1 − 1/s) + h)`. A 5% throughput gain requires **4.762% net time saved**, ~146 ms at 1339 or 0.691 ms per 14.51 ms step. With no overhead this requires 1.148× at f=0.369, 1.189× at f=0.30 or ~1.63× at f=0.124 (379.70 ms divided by 3059 ms as a scale illustration). With 2% overhead routed needs ~1.225×.

| Hypothetical routed / other packed speed | Added wall fraction | Total at f=0.37 / 0.30 | tok/s from 1339 |
|---|---:|---:|---:|
| 1.30× / 1.00× | 0.02 | 1.070× | 1433 |
| 1.50× / 1.20× | 0.02 | 1.181× | 1581 |
| 2.00× / 1.35× | 0.02 | 1.321× | 1768 |

Reaching 2211 with those two fractions and zero overhead needs ~2.43× on both. Recompute with disjoint intervals measured on the patched binary. Never add nested QKVZ and SK4 savings, or credit work hidden behind the shared expert.

## TU102 resource limits

72 SMs, 672 GB/s peak, 65,536 registers/SM, 32 warps/SM. **96 KiB unified means 32 or 64 KiB shared**, leaving 64 or 32 KiB L1 respectively. The digest §4 estimate using 96 KiB as shared overstates GQA residency. For W warps, R registers/thread and A shared bytes use the minimum of 16 blocks, floor(32/W), floor(65536 / (W × 256 × ceil(R/8))) and the shared limit after allocation rounding. Launch bounds constrain compilation. The second launch-bounds argument requests a minimum residency target from the compiler.

| Instantiation | Threads / R / static B | Max CTAs at 32 / 64 KiB shared | Warps at 64 KiB | Practical limit |
|---|---:|---:|---:|---|
| SK4 Q5_K BT4, also Q4_K BT4 | 128 / 96 / 2048 | 5 / 5 | 20 | 97 registers rounds to 104 → 4 CTAs. ≤80 permits 6. |
| SK4 Q5_K BT1 | 128 / 50 / 2048 | 8 / 8 | 32 | Warp limit. K256 64r BT1 at 48 R, 0 B also fits 8. |
| GU plain IQ4_XS | 256 / 80 / 4128 | 3 / 3 | 24 | 81 → 88 R gives 2. Four require ≤64. |
| Down plain Q4_K | 128 / 64 / 96 | 8 / 8 | 32 | 65 → 72 R gives 7. |
| GU pf / down pf | 256 / 117 or 89 / 19200 or 18944 | 1 / 2 each | 16 | 120 or 96 rounded R. Three need ≤80 and 64 KiB shared. |
| GDN conv | 64 / 42 / 5632 | 5 / 11 | 22 | Only 128 CTAs total. |
| GDN recurrence | 128 / 54 / 8512 | 3 / 7 | 28 | 512 CTAs, 7×72=504. |
| GDN norm | 128 / 21 / 16 | 8 / 8 | 32 | 32 × B blocks where B denotes rows. |
| QSA scorer BT1 / BT8 | 128 / 48 or 72 / 0 | 8 / 8 or 7 / 7 | 32 or 28 | 256 blocks total. |
| QSA top-k / RoPE store | 512 / 48 / 3276 or 256 / 26 / 3168 | 2 / 2 or 4 / 4 | 32 | Top-k has only B CTAs. |
| INT8 GQA | 128 / 69 / 24224 | 1 / 2 | 8 | Three need ≤21,845 B before rounding. |
| Split merge / PLE lookup | 256 / 44 / 0 or 128 / 24 / 0 | 4 / 4 or 8 / 8 | 32 | Small grids in decode. |
| PLE conv | 256 / 44 / 17408 | 1 / 3 | 24 | 32 CTAs total. |

These are ceilings for one kernel alone. Ask `cudaOccupancyMaxActiveBlocksPerMultiprocessor` on the actual function and check achieved active and eligible warps. A 64 KiB shared preference is worth testing for **pf, recurrence and multirow GQA**. For plain stile and SK4 it buys no CTA. A T=1 GQA launch has 32 CTAs for 72 SMs regardless of preference. Compare default, maximum L1 and maximum shared at initialization, before capture, with separate specializations where policies differ.

```cuda
// Proposed host experiment. Check every return code in the harness.
cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                     cudaSharedmemCarveoutMaxShared);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, threads, 0);
```

### Three transcription hazards

1. Digest `0/5.1 describe two m8n8k16 instructions per full m16n8k32 S8 operation. Volume requires **four** (4096 / 1024 MACs). Two cover both M halves for one K16. Older static counts agree with four. Count logical K32 steps here. Inspect `csrc/kernels_iq_sm75.cuh:11–59` and the emitted IMMA sequence before attributing issue cycles. Do not remove a K half.
2. `sm[4][16][8]` holds one BT slice of partials. BT4 needs four such reductions or an equivalent reuse schedule. The digest’s single barrier summary cannot establish the exact barrier count or reuse fences. Similarly GU has 16 **tiles of 32** outputs (two 16-row groups) for 512 channels.
3. Recurrence describes 16 K lanes with eight floats each and also `k0=16*k_lane`. A literal contiguous eight-float range at that stride would exceed 128. Preserve the existing logical index map. Test changes with lane-tagged data before using any inferred physical stride.

## Seven hot paths

### 1. Packed dense SK4 and GDN QKVZ

`csrc/engine_iq.cu:595–725,2116–2119` and `csrc/kernels_iq_w4.cuh:355–492,578–634,780–828,882–928`.

For QKVZ [12288,2048] and B=64, grid (768,2) gives 1536 CTAs. Each warp visits 16 of 64 K32 blocks in fixed order. BT4 carries 16 FP32 accumulators/thread. Each CTA consumes 64 × 384 B = 24 KiB of Q5_K and logically 32 × 64 × 36 B = 72 KiB of Q8_1 if each block is fetched once per token per CTA. That is **36 MiB weights and 108 MiB logical activations per layer** before cache, broadcasts and instruction duplication. The distinct activation panel is only 144 KiB. Weight reuse across grid.y is twofold. A perfect single DRAM read of 18 MiB takes ~28 µs at peak against ~198 µs per BT4 call in the 380.94 ms / 1920-call control. This lower bound cannot diagnose bandwidth saturation.

Q5_K high bits pass through `__byte_perm(...,0x5140)` then shift/merge before IMMA. The affine correction depends on both halves of `ds`. Unrolling across four token groups can extend live S32, scales and pointer lifetimes. Check PRMT→logic→IMMA dependencies, long scoreboard, FP32 issue and final shared reduction. For scalar FP32 partial writes to rows gid and columns 2·gth, bank = `(8*gid + 2*gth) mod 32`, a two-way alias for rows four apart. Adjacent pair vector stores may already be optimal across separate transactions. Verify actual STS/LDS widths and excess wavefronts before padding. Keep warp order and the original FP32 expression tree.

### 2. Routed gate/up, SiLU and Q8_1

`csrc/kernels_iq_w4.cuh:4599–4632,5184–5263` and `csrc/ggml_iq_common.cuh:166–183`.

At B=1 there are eight experts × 16 = 128 work units for 144 persistent CTAs. At most 128 do useful work. Each still executes eight-column MMAs with one live token. The 256-thread split is two row groups × gate/up × two K halves. Every warp traverses four kbx × eight subgroups. The contiguous 32 × uint2 code stream is already 256 B per subgroup. IQ4_XS uses immediate LUT words and two rounds of byte permutations, no global table fetch. Scale reconstruction (low four, high two, subtract 32, multiply by d) is independent of the code permutation. Schedule it against current subgroup loads, retaining outer unroll 1 and (256,3). Check dependent PRMT stalls before changing it.

A sorted token gather gives four adjacent words per lane quartet with unrelated addresses between quartets. The two projections and row groups reuse activations. Masked columns still consume decode and IMMA. For a scalar shared store to `[token][row]` at stride 32, different tokens at equal row hit the same bank. If the writer uses t=2·gth and row=gid+offset, four distinct words alias. A candidate stride **36** gives shifts 0,8,16,24 for even tokens, disjoint for eight gids. The epilogue still reads consecutive rows. Four planes × 8 × 4 extra floats cost 512 B (4640 B total). Check addresses for each instruction and both K halves. Retain the cross-warp barrier, bit-exact SiLU, BF16 product rounding, amax, integer sum and half2 scales.

### 3. Routed Q4_K down and slot reduction

`csrc/kernels_iq_w4.cuh:4633–4662,5266–5337` and `csrc/engine_iq.cu:2578–2582`.

B=1 gives 256 useful units for 432 CTAs. Four warps own independent 16-row stripes. K=512 gives two fully unrolled kbx, with scale/min extraction and `dm*ds.y` on every subgroup. At 64 R even one extra register loses a CTA. Input follows sorted positions. Outputs scatter by (token,slot), so lanes with a common token cover only part of a segment per scalar instruction. Measure requested store bytes versus sectors for live counts 1,2,4,8. Test remapping the **store only** after multiplying by the original weight. Preserve separate slots and their reduction order. A warp shuffle transpose costs instructions and must beat existing stores. Summing different experts with atomics loses that order.

### 4. Routed worklist GU and down

`csrc/kernels_iq_w4.cuh:4868+,5341–5443,5446–5529`. These are dormant in the audited dispatch. One list entry covers up to 64 assignments of one expert. Shared codes and scales cost `64*(65+9)*4 = 18,944 B`. GU adds 256 B. Two 8-column groups can reuse weights via `stile_kbx_mma_2x8_smem`. With one group present, `do0/do1` saves absent work but cannot refund shared residency.

Padding 65 breaks a stride-64 alias for fixed-column reads across tokens. It need not remove quartet conflicts. For scalar access `[gid][base+gth]` the bank is `gid+base+gth mod 32`, up to four distinct words per bank. Permuting only the four words inside each quartet cannot change its bank set. If the measured access matches, test stride **68** (4·gid+gth covers 32 banks). This adds 768 B, retaining two CTAs with 64 KiB shared. Recheck staging stores, alignment and the scale stream separately. Same-address scale reads broadcast. Skipped subtiles must never skip a block-wide barrier. The digest establishes FP32 SiLU, without demonstrating identical GU K partition and product rounding. Require the exact epilogue and split before enabling it.

### 5. GDN conv, recurrence and norm

`csrc/kernels_iq_w4.cuh:2242–2294`, `csrc/kernels_iq_sm86.cuh:3023–3166`, `csrc/engine_iq.cu:2116–2157,2982+`.

* Conv has only 256 warps across the card (~3.56/SM). One thread owns a channel and rotates three history values through a serial four-tap FMA and SiLU loop. Load the next independent input while finishing the current SiLU only if SASS shows a wait. Compare one warp per 32 channels against the 64-thread mapping, retaining output BF16 and snapshot semantics. This redistributes the same 256 warps. Extra shared capacity alone cannot help that grid.
* Recurrence keeps eight FP32 state values/thread across the call. A normal read and write moves 4 MiB/layer, 120 MiB across 30 layers per call, ~187 µs ideal cold streaming at peak, ignoring optional snapshots. At B=64 this amortizes to 1.875 MiB/token. A wider MoE window with unchanged slices saves **zero** of those transfers.
* In the 512-CTA grid, 16 v-tiles share each value head’s q/k operands and two value heads map to each key head via `vh & 15`. Per 8-token stage the q/k arrays alone occupy 8192 B. Two 16-lane reductions per token imply eight dependent XOR stages (8,4,2,1 twice), plus intervening update math. The next token waits on S. Test a read-only prepass for normalized q/k shared across v-tiles if normalization is duplicated. Store FP32 rounded exactly as current shared inputs. B=64 costs 1 MiB per layer of reusable scratch for q and k together. Preserve q scaling, decay and beta placement. Check added reads against saved work.
* For a logical 16×8 K decomposition, if scalar j reads access `8*lane+j` then 16 lanes hit four banks, repeated across v rows as broadcasts. A transposed shared view `[token][j][lane]` gives distinct banks for those 16 values. Verify vector load widths and actual indexing first. Keep both shuffle trees unchanged. At 8512 B, 64 KiB shared permits seven CTAs. Extra staging beyond ~9362 B/CTA loses that ceiling before rounding.
* Norm already fuses gate, BF16 and Q8_4096. A direct recurrence fusion crosses 16 v-tiles for one 128-wide norm. Moving the epilogue into one CTA would require a new reduction boundary. QKVZ SK4 likewise has independent output CTAs and token tiles, while conv needs history across token tiles and verify saves preconv. Keep the boundaries. No new state spill, full-head shared copy or WY path.

### 6. QSA store, score, select, GQA and merge

`csrc/kernels_iq_sm86.cuh:1957+,2105+,2231+,2908+`, `csrc/kernels_iq_w4.cuh:1995+`, `csrc/engine_iq.cu:2164–2246`.

Store already combines Q/K RMS, 64-dim RoPE, cache writes, index Q quantization and tail handling. Score preloads four heads, streams 128-byte keys, issues four logical K32 steps, applies per-head ReLU before xor 4,8 and causal masking. BT8 costs 72 R. The histogram selector has just one 512-thread CTA/query. Repeated bins may serialize updates if implemented with atomics. Measure clustered scores and threshold ties. At ≤512 valid groups selection is identity. Skip scoring only when **every** query is identity and the consumer sees exactly the same ordered IDs and tail. Score/select/tail together were just 15.37 ms in the full nospec trace.

GQA uses two KV heads, eight query heads per KV head and 16 splits. At 2048 selected tokens each split averages eight 16-token tiles before tail effects. BF16 to FP16 or quantized KV conversion plus shared staging precedes HMMA. Two 16×264 half arrays consume 16,896 B. Each row advances 132 banks in 32-bit words, i.e. four modulo 32. Eight rows at one aligned 16-byte segment cover eight distinct bank quartets. A blanket swizzle could hurt. For a measured fragmented shared read test `ldmatrix.sync.aligned.m8n8.x1.shared.b16` only with the correct fragment map and valid aligned addresses on all lanes (repeat row `lane & 7`). Compare against current LDS, including producer cost.

The high-value test is to remove at least 2379 B before rounding for a third CTA, e.g. stage V in two 128-dim panels with 136-half stride if its lifecycle permits. This saves 4096 B, yielding ~20,128 B and three CTAs at 64 KiB. Preserve softmax order, score scratch and each output dimension’s K traversal. Extra barriers and conversions can erase the win. At T=1 there is no residency payoff. Keep 16 logical splits, empty-split identities, maxima, denominators, gate and Q8 merge. Changing the split count changes FP32 reduction order. GQA + merge took 262.31 ms summed. Even a 1.25× speedup saves ~52 ms at those durations, well below a 4K 5% budget.

### 7. Linear DFlash2, graph boundaries and PLE

`csrc/engine_iq.cu:2058–2084,2671+,2797–2804,2888–2915,2957,2982–2995,3075–3094,3300+`, `csrc/kernels_dflash2.cuh:151,327,381,450,563,604+,716`, `csrc/kernels_iq_sm86.cuh:1905–1947,3293+`.

The five-layer block-8 drafter has a 2048 sliding window and two-stage top-16 head. The digest reports 42 R / 6704 B for draft attention and 54 R / 11200 B for packed Q4_0 top-16 stage 1. It gives no launch widths for these two resource rows. Do not assign occupancy from a similarly named target kernel. Check stage-1 candidate traffic, stage-2 wait, and score ties before fusing. A per-CTA top-16 cannot finalize a vocabulary-wide result without a global join.

T=1 and full T=8 targets have separate dense/sparse graphs. Short verify and the eager override bypass T=8 graph replay. Host acceptance separates verify from commit. Save all required QKVZ/ba, raw index, PLE values and five taps. Replay **only** the accepted prefix via the existing all-30 GDN commit, conv, PLE history, QSA index and drafter context join. Rejected slots must have no future effect. Do not skip replay merely because eight tokens were proposed. The auxiliary context overlap already exists, as do shared-expert and QSA projection overlap and small-B ba overlap.

Trace draft → verify → result available → host decision → commit → next draft. Separate runnable GPU work from blank intervals. A fixed-shape graph experiment should cover only a measured uncaptured segment, with stable scratch, device-visible position and explicit event joins. Never capture through host sampling. For greedy acceptance a device prefix compare can return a compact count and correction token only if output, stop, budget and tie handling are identical. Positive-temperature exact rejection stays unchanged. Even eliminating 0.3 ms would give only 1.021× at 14.51 ms.

PLE lookup at layer 1 hashes current IDs plus two history tokens into 16 UVA rows. Lookup medians 4.1/7.1 µs make early issue a low priority. The 32-CTA dilated conv underfills the card. Only lookup is independent of layer 0. Neither PLE history nor embedding reads may be speculatively advanced. **100% residency here means all experts**. The baseline explicitly uses mapped embedding and PLE, so literal residency of every tensor is outside this configuration.

## Patch A · Layer-local 128/256-row MoE

### Separate the scheduling width from the arithmetic width

| Current fence in `csrc/engine_iq.cu` | Patch |
|---|---|
| :818–822, :880–899 init | Keep `pf_chunk` ≤64, `max_verify_T=8` and WY disabled. Add a separate opt-in window W=128 or 256 only for sm_75, full-hot R1, packed exact prompt, chunk 64. Default off. |
| :1996–2003 forward guard, :595–725 matmul | Retain the old forward and its guard for all existing modes. Extract layer helpers taking b≤64. Assert exact dispatch on each call. No W-wide matmul, non-exact exit, or cuBLAS substitution. |
| :1600, :1613+ C and exact_max_B | Keep both unchanged. Allocate a separate bounded window arena only after placement checks. Size assignment indices and outputs for 8W. |
| :2120–2157 GDN | Run existing serial register recurrence in increasing slice order with committed state carried between calls. No extra causal algorithm is required for a wider routing list. |
| :2291–2360, :2481–2567 | Keep router/top-8 exact per slice. Add an independent full-hot grouped launcher taking the merged assignment list. Leave global `use_wl = !exact_path` and cold DMA branches alone. |
| :2888–2915 prefill | Group successive existing chunk descriptors within one side of 2051. Use their real lengths and absolute positions. No tree, verify or decode here. |

**Dependency proof.** At layer l, each token needs that layer’s preceding GDN or QSA history before its mixer completes. The FFN consumes its own mixed row and top-8 only. Later rows at the same mixer do not depend on earlier rows’ FFN outputs. Thus process mixer slices in order, batch the FFN, then advance one layer. Combining complete forwards after the fact cannot create this reuse.

```cuda
// Proposed orchestration. Views refer to stable device storage.
for (Window w : group_original_chunks(ids, W, 2051)) {
    if (w.rows <= 64) { original_exact_chunk(w); continue; }
    for (Slice s : w) embed_and_norm_exact(s, w.hyper(s));
    for (int l = 0; l < 40; ++l) {
        for (Slice s : w) {
            // s.pos absolute, s.base window-relative, s.rows <= 64
            bind_layer_state(l, s.pos);
            ple_if_layer1_then_attn_hc_and_taps(l, s);
            mixer_exact_and_update_layer_history(l, s);
            combine_and_ffn_hc_exact(l, s);
            retain_residual_mix_q8_and_hc_inputs(w, s);
            shared_expert_exact_to_slice(w, s);  // preserve fork/join
            route_exact_to_slice(w, s);          // preserve slot order
            protect_scratch_before_next_slice(s);
        }
        merge_by_expert_stable_on_device(w);
        routed_gu_then_down_window(w);           // first use plain stile
        join_shared_before_reduce(w);
        for (Slice s : w) reduce8_and_hc_norm_exact(l, s);
    }
    publish_prompt_history_taps_and_cursor_once(w);
    if (w.is_last) lm_head_last_row_exact(w);
}
```

* **State isolation.** Rebind position and scratch per slice, including any device cursor read by kernels. Each layer starts from its window-entry history, not the previous layer’s ending cursor. Keep PLE prev IDs and nine lags in order at layer 1. Preserve grouped QSA key/tail commits per original slice, causal bounds, 64-bit offsets and absolute RoPE positions. Match the original tap delivery order. If a consumer needs all five taps together, retain [5,W,8192] BF16 and consume by slice in order. Never update a global prompt/draft cursor 40 times.
* **Scratch lifetime.** Keep hyper residual, the next norm or its exact Q8_8192, FFN-HC combine inputs, mixed Q8_2048, shared output, IDs, weights and slot indices alive until their last consumer. A stream event must protect both the mixed source and any aliased shared scratch. Start with a per-slice join before reuse, then double-buffer only the conflicting views if the lost overlap is measurable. Count this loss in the patch cost.
* **Stable merge.** For each expert concatenate the existing sorted slice segments with a prefix sum over at most four counts. Compute global expert offsets with a 256-entry scan. Carry `(base+tok,slot,original_weight)` without recomputing router probabilities. Partition only within an expert. One descriptor is `(expert,sorted_begin,min(64,remaining))`. Capacity `8W` entries is safe even for one assignment per descriptor. Use at least 32-bit counters and device-side counts. Avoid a host count readback by launching bounded grids with uniform early exit or persistent loops. Audit every existing helper for local 64-row indexing before reuse.
* **Memory ledger.** At W=256, BF16 hyper 4 MiB, Q8_8192 2.25 MiB, Q8_2048 0.5625 MiB, sorted Q8_512 for 2048 assignments 1.125 MiB, eight FP32 slot vectors/row 16 MiB, FP32 shared result 2 MiB and optional taps 20 MiB give **45.9375 MiB** under these storage assumptions. Add 4 MiB if retaining BF16 normed, 1 MiB if retaining BF16 mixed, plus actual HC inputs, lists, metadata, alignment and stream copies. This is a planning subtotal. A second full scratch set per layer is unnecessary. Use checked size arithmetic and log peak incremental bytes. Never reduce KV capacity or displace one expert. Fall back before state mutation if allocation or eligibility fails.

### Select the consumer by assignment count

For expert counts c, define `U = Σ ceil(c/8)`. Plain GU and down execute 16U and 32U output-tile iterations. The ratio `Σ U_slice / U_merged` predicts avoided iterations at fixed mapping. **It can improve even without changing one MMA instruction.** Calculate this per layer with real routing. A null model for independent uniform top-8 subsets uses marginal `c ~ Binomial(W,1/32)`.

| W | Expected U | Aggregate useful columns 8W/(8U) | Experts with c>8 | Plain iteration ratio vs separate 64s |
|---:|---:|---:|---:|---:|
| 64 | 222.48 | 28.8% | 0.017% | 1.00× |
| 128 | 256.60 | 49.9% | 1.95% | 1.73× |
| 256 | 361.04 | 70.9% | 40.74% | 2.46× |

Uniform routing is illustrative. Fully concentrated routing on the same eight experts gives multiples of eight and no iteration reduction. Real skew, separate partial chunks, list cost and lost overlap can dominate.

1. Replay original lists, then merged plain only. Keep the exact two GU K halves, four-block traversal per half, ordered reunion and Q8 epilogue. Down consumes sorted intermediates and writes the original slot address. Preserve final reduce8 and shared order.
2. Replay GU and down **independently** at c=1,2,4,7,8,9,12,16,17,24,32,48,63,64,65 and 256. Compare plain, pf and a two-group exact specialization. Start with c≤8 plain. Try thresholds 9/17/33 separately per projection. Split >64 into whole descriptors plus a remainder. A plain remainder after pf must have a distinct sorted range and output base. Avoid unprofitable tiny second launches.
3. For GU, compare intermediate partials before SiLU. If pf changes K association or BF16 rounding, keep plain GU and test pf down alone. An exact two-group GU can reuse each decoded weight across two independent accumulator sets within the same K-half loop. At 80 R the extra set may cost a CTA. Benchmark against both baselines. Down must preserve the Q4_K minimum, including the scaled integer sum.
4. Conditional target for merged routing is 1.3–1.8× local, ~1.07–1.17× prompt at f=0.369 and h=0.02. The pf increment can be zero. Demand ≥5% measured end-to-end including all joins. No decode gain is budgeted.

## Patch B · Packed S8TC at fixed arithmetic order

### B1. Full tiles and activation addressing

At `csrc/engine_iq.cu:668–692` dispatch a full-32-token specialization only for packed prefill BT4. B=64 has two full groups, B=32 one. Keep the masked implementation for irregular shapes in the first experiment. BT1/2, verify, the 64r small-K family and the separate HC partial kernels remain untouched. Compare each change independently.

```cuda
// Within the original 128-thread SK4 CTA, full tile only.
float acc[4][4] = {};
for (int blk = wid; blk < 64; blk += 4) { // QKVZ K=2048
    auto a = unpack_q5_original(tile, blk);  // preserve PRMT and folded dm
    #pragma unroll
    for (int bt = 0; bt != 4; ++bt) {
        auto x = load_exact_fragment<Full>(panel, blk, bt, lane);
        auto s = mma_m16n8k32_s8_original(a, x);
        affine_accumulate_original(acc[bt], s, a, x.ds);
    }
}
reduce4_and_store_original(acc); // identical tree, rounding and fences
```

* Hoist row bases and use constant offsets for b0/b1 and ds. Keep the same fragment lane mapping. Check whether ptxas already eliminated predicates. Look for fewer integer address operations and short-lived S32 results before attempting inline PTX. Keep the Q5_K byte permutation. A shift/mask/OR merge is a candidate for compiler-generated LOP3, only where masks and alignment actually permit it. Compare disassembly and exhaustively enumerate all high-bit patterns against the original four words.
* Compare direct Q8_1 with a **lossless** panel `words[blk][bt][half][token8][quarter4]` and `ds[blk][bt][token8]`. A warp with token=gid and quarter=gth reads 32 consecutive words per half. For any alternate operand mapping, construct the inverse using lane-tagged fragments, including the digest’s distinction between operand and output columns. Store half2 metadata bitwise. No new quantization. One 64-row panel is 144 KiB. A separate transform reads and writes 288 KiB per layer (~0.44 µs ideal cold at peak), plus launch cost. Keep original input for ba. Only integrate into the producer after transform-inclusive timing wins.
* Test swapping the grid traversal to adjacent token tiles for one weight panel, `tile=linear/2, group=linear%2` at B=64. This changes locality without changing ownership or K order. Adjacent CTA execution is not guaranteed. Compare L2 sectors and activation hits. A 6 MiB L2 cannot hold the full 18 MiB QKVZ matrix.
* For shared epilogue scalar conflicts test `col_phys = col ^ (row >> 2 & 1)` for each 8-row half, applying the identical inverse to readers. This interleaves parity for row pairs four apart. Reject if it breaks a cheaper vector path. Do not elide barriers between warps. Keep per-warp register consumption ≤96/thread and inspect actual reduction barriers.

### B2. Weight reuse without changing K ownership

If B1 remains weight-load or unpack limited, compare one 64-token CTA against **two** original 32-token CTAs. A BT8 CTA has 32 FP32 accumulators/thread, +16 before transient growth. At 112–128 R expect four CTAs/SM, 16 warps. At 129 R expect three. The new QKVZ grid still has 768 CTAs. One decode per weight instead of two halves logical weight loads to 18 MiB/layer at B=64. IMMA and scale applications remain unchanged. A 2× gain on a subcomponent occupying 30% of time gives only 1.176× before occupancy loss.

```cuda
// Proposed paired token groups. Separate registers, same K progression.
for (int k = wid; k < nblks; k += 4) {
    auto a = original_unpack(tile, k);
    accumulate_four_in_order(a, x0, k, acc0);
    accumulate_four_in_order(a, x1, k, acc1);
}
original_reduce_store(acc0, out0);
__syncthreads();  // required before reusing shared if readers remain
original_reduce_store(acc1, out1);
```

A lower-risk control is two independent warp quartets in one 256-thread CTA sharing a single packed weight stage. Each quartet still owns its original 32 tokens. One stage of four Q5_K tiles costs 1536 B plus two 2048 B reduction buffers if lifetimes overlap. At 96 R this fits two CTAs, 16 warps. Ordinary global loads, shared stores and two synchronization edges per reused stage cost issue slots. This control saves duplicate global requests but still unpacks twice. Drop it if L1/L2 already supply the second panel cheaply.

**Do not switch to SK2 or SK1 by simply changing the loop stride.** That changes floating-point summation. A two-warp control would need separate virtual streams 0/2 and 1/3 and the original final tree. No algebraic folding of `dm*ds.y` into another block. Q6_K needs separate low/high dots. Extend only the full-tile, addressing and locality changes that also win for their own packed formats. Confirm actual packed dispatch before counting any Q8_0 operation.

**Target.** B1 1.03–1.12× on Q5_K, B2 1.10–1.25× if unpack or loads dominate, with possible regression. A 1.20× Q5-only result at f=0.124 gives ~1.021× overall. A transferable 1.15–1.30× at measured f=0.30 gives ~1.041–1.074× before overhead. The prior next-tile lookahead raised BT4 time 1.8–2.3%, BT1 time 7.7–9.2% and reduced decode ~0.9%. Leave it off. Prior streaming hints returned 1.000×. No speculative cache policy, native BF16 tensor path, asynchronous hardware copy or W4A4 substitution is assumed.

## Ranked implementation backlog

Ranks reflect expected wall impact and implementation risk. Ranges describe successful variants, not confidence intervals. Negative or zero results are possible for every item. The local thresholds are proposed stop rules. Apply the common gates below to all five.

| Rank | Change and edit sites under `csrc/` | Conditional speedup | Microbenchmark pass / fail |
|---:|---|---|---|
| 1 | Merge same-layer 128/256 lists into exact plain stile. `engine_iq.cu:1600–1613+,1996–2003,2058–2582,2888–2915`, `kernels_iq_w4.cuh:5184–5337`. Patch A. | 1.30–1.80× routed, 1.07–1.17× prompt including 2% cost | Replay ≥1.25× including list build on weighted real layers before integration. Ship only ≥1.05× prompt with unchanged placement and state. |
| 2 | Full BT4 + Q8 panel and grid ordering. `engine_iq.cu:668–692`, `kernels_iq_w4.cuh:578–634,780–828,882–928`. Patch B1, B2 only after counters. | 1.03–1.25× Q5, ~1.004–1.025× prompt alone. Broad packed target up to 1.074×. | ≥1.05× Q5 inclusive of transform, ≤96 R BT4 or ≤128 R BT8. Require ≥1.20× weighted packed for a 5% claim at 30% share, then confirm wall. |
| 3 | Count-selected pf or two-group exact stile. `engine_iq.cu:2330–2360,2540–2566`, `kernels_iq_w4.cuh:4868+,5341–5529`. Patch A consumer sweep. | 1.10–1.35× eligible buckets. At 10% remaining wall ~1.009–1.027× incremental. | ≥1.10× per selected bucket and ≥1.05× merged routed vs rank 1 including extra launches. Disable each losing projection separately. |
| 4 | Small-count GU shared stride 36 and direct singleton epilogue, down stores and grid cap. `engine_iq.cu:2337–2360`, `kernels_iq_w4.cuh:5184–5337`. | 1.05–1.20× routed implies ~1.011–1.041× linear at f=0.237. | ≥1.08× combined for replayed T1/T8 mixes with unchanged residency ceilings. A 5% linear win needs ~1.2513× on the entire routed interval at fixed acceptance. |
| 5 | 64 KiB shared preference for recurrence and multirow GQA, then V panels if shared-limited. `engine_iq.cu:818+,2147–2151,2227–2242`, `kernels_iq_sm86.cuh:3023–3166`, `kernels_iq_w4.cuh:1995+`. | 1.00–1.20× local screening range. At 10% combined wall ≤1.017×. | ≥1.05× each chosen kernel at matched B and KV mode, verify active CTA change and no increase in whole-layer latency. Reject a policy that hurts T1 or T8. |

### Implementation details for ranks 3–5

```cuda
// Rank 3. Device-side descriptors, no stream synchronization for counts.
int m = min(64, count[e] - start);
if (m > 0) {
    Desc d{e, offset[e] + start, m};
    emit_gu(d, gu_pf_ok && m >= gu_cut);
    emit_down(d, down_pf_ok && m >= down_cut);
}
// All GU lists finish before down reads their common sorted output.
```

```cuda
// Rank 4. B=1 has eight active experts. No device count readback.
int gu_grid = B == 1 ? min(144, 8*16) : 288;
int dn_grid = B == 1 ? min(432, 8*32) : 576;
// Test separately from grid cap. Layout for two K halves per projection.
__shared__ float g[2][8][36], u[2][8][36];
// Store live columns, then all threads reach the existing block barrier.
// m==1: only token warp 0 reads both halves and runs original Q8 epilogue.
// All warps rejoin before persistent scratch is reused.
```

The cap removes idle CTAs only. It cannot remove a single weight load from useful CTAs. Check whether the singleton epilogue is already predicated. If so, omit that change. To attack singleton arithmetic more directly, replay a warp-per-output DP4A control. For each 32-code subgroup distribute eight packed words over eight lanes, sum **integers** within that group, then let its owner perform the same FP32 update in the same kbx order. Retain two GU halves and down correction. This trades tensor throughput and duplicate activation reads against seven empty columns. Compare independently at c=1 and 2. Avoid eight-way packing of unrelated experts into one shared weight operand.

```cuda
// Rank 5. Per 16-token attention tile after the original score calculation.
for (int panel = 0; panel < 2; ++panel) {
    stage_V_16x128_stride136(panel);  // same KV bytes, scales and cast
    __syncthreads();
    update_owned_output_panel(panel, original_softmax_factors);
    __syncthreads();
}
// Compute m, l and rescale factors once per token tile, never once per panel.
```

## Reproducible acceptance protocol

1. **Rebuild the baseline first.** CUDA 12.8.1 sm_75, same driver, clock and 250 W policy, pack, PLE, drafter, prompt IDs, 32 generated tokens, 65,536 INT8 slots and forced packed path. Record stack/local, spills, register count, static shared and grid per instantiation. Inspect IMMA/HMMA, PRMT, LOP3, FFMA, SHFL, BAR, LDS/STS widths and local accesses. Require zero stack/local and spills in hot kernels. Keep changes sm_75-specific and compare the sm_80 build for byte identity.
2. **Capture replay inputs outside timing.** Save per-layer counts and sorted token/slot maps for each original slice, Q8 codes and ds, route weights and cache position. Include skewed and uniform controls. Compare intermediate FP32 bits, signed zero, BF16, both Q8 fields, all eight outputs and post-HC bytes. Probe zero amax, extreme codes, affine nonzero sums, ties and masked tails. Run memcheck, racecheck and synccheck on new indexing and shared paths. Stop on any mismatch.
3. **Isolate timing.** Warm up, alternate A/B and B/A in fresh processes, use at least 30 event samples per replay cell and 10 paired unprofiled requests per main cell. Record median, p95 and paired 95% interval. Use a join event for multi-stream intervals. Require improvement beyond noise and reject a repeatable >1% regression in untargeted modes. For a ≥5% claim require the lower paired throughput-ratio bound ≥1.05. Profile counters separately, including DRAM bytes, L2 sectors, shared excess wavefronts, long/short scoreboard, barrier stalls, eligible warps and tensor issue. Time the entire prefill and each committed decode step independently of kernel sums.
4. **Exercise boundaries.** Test B=1,7,8,9,16,17,31,32,33,63,64 and prompts 65,127,128,129,255,256,257,2050,2051,2052,4096. Compare to default and chunk-1 serial. At 4096 retain 33 dense + 32 sparse inner chunks. Test longer prompts and BF16/INT4 KV controls at matched capacity. Check absolute cache addresses at long contexts and enforce no mixed transition window. Verify full expert residency and report peak allocated VRAM, free margin, and any fallback.
5. **Gate A.** Compare complete greedy token streams, state after each window, graph and eager verify, every accepted length 1–8, short blocks, stop/budget truncation, transition restart and continued generation after rejection. Include fixed-seed temperature/top-k/top-p tests and unchanged rejection distributions and RNG consumption. Report acceptance histograms. Keep the new window off in the serial oracle. The existing stand entry points below supplement the new replay harness.

```bash
tools/verify_sm75_s4_linear.sh build MODEL PLE_GGUF DFLASH
# Configure ENGINE, MODEL, PLE and DFLASH for the stand first.
for mode in nospec dflash2; do
    bash tools/bench_sm75_qsa_ple.sh 4096 int8 "$mode" time
    bash tools/bench_sm75_qsa_ple.sh 4096 int8 "$mode" trace
done
```

**Release decision.** Promote merged plain routing first if it passes. Add pf only for measured winning counts and dense variants only for measured winning shapes. Treat a shortfall against 2211 as an outstanding wall-time budget. A matched reference run needs the same model shards, prompt, context, KV policy, residency, timing boundaries and hardware before assigning that shortfall to any specific llama.cpp kernel.
