# SM75 task graph and execution specs

**qwen4-fast-sm75 · e258c53 · TU102 · CUDA 12.8.1 · 18 open issues**

Start **42, 44, 46, 47 and 41** in parallel. Reserve the first GPU slot for real routing captures. The longest dependent experiment is **merged plain routing → count-selected routing → release**. Freeze the IQ4_NL PLE control while testing kernels. Keep S5 outside v0.1.0.

**Evidence.** IDs and release constraints come from `SM75-OPTIMIZATION-TASKS-BACKLOG.md`. Code anchors refer to `SM75-ENGINE-DIGEST.md` §§3–7 and `SM75-KERNEL-OPTIMIZATION-AUDIT.md` (Patch A, B1/B2, ranks 1–5 and acceptance protocol). Comparison controls come from `README.md` and `SM75-REPACK-RESEARCH.md` §§7–8. KV regression details come from `SM75-KV64-AUDIT.md`. Milestones, consolidation and decision rules for unspecified outcomes below are recommendations. No new timings are claimed.

## 1. Pre-audit triage

| Task | Verdict | Technical disposition |
|---|---|---|
| Q4SM-11 | KEEP | Full residency at 65,536 INT8 slots establishes one control. S5 still needs a capacity, retrieval and offload matrix after S4, including a verified far-offset result. |
| Q4SM-21 | DEFER POST-v0.1.0 | CUDA 13.5.1 produced an IQ3_S stack frame. Isolate the migration until its zero-frame gate passes, then run the two-card toolkit comparison. |
| Q4SM-25 | CLOSE (obsolete) | The export reports no launches of `k_gemm_f16tc_nt`. Exact packed SK4 and FP16 GQA have separate layouts, so this stride sweep cannot validate either hot path. |
| Q4SM-26 | MERGE INTO Q4SM-44 | GDN norm already emits gated BF16 and Q8, and GU already fuses SiLU and Q8. Transfer only the single-owner producer test for a winning lossless panel, preserving other consumers and rounding. |
| Q4SM-27 | DEFER POST-v0.1.0 | Dense/sparse T=1 and full T=8 graphs exist. Reopen implementation only for a measured exposed gap in frequent short verifies or another fixed segment outside host acceptance. |
| Q4SM-28 | DEFER POST-v0.1.0 | Two replicas measure aggregate throughput. Test remote experts only for a capacity shortfall after measuring actual peer connectivity and PLE contention. |
| Q4SM-29 | KEEP | Narrow to regression evidence. Digest §7 and the KV audit cover the address fix and test source, but the supplied material lacks a passing stand receipt for the far row. Close on that evidence without rewriting the kernels. |
| Q4SM-30 | DEFER POST-v0.1.0 | R1 already holds all 10,240 experts. Use a capacity-limited S5 cell with exposed DMA to justify a clean-room LRU experiment. |
| Q4SM-31 | DEFER POST-v0.1.0 | Borrowing memory has no residency benefit in full-hot Patch A. Require a proven idle interval ending before the last prefill head read and a net win after restoration. |
| Q4SM-39 | KEEP | Narrow to research-only TP2 design and exact reconstruction. Hand off prefill to 42–47, LRU to 30, borrowing to 31 and hardware topology/replicas to 28. |

## 2. Tracker relationships

Numbers in the table abbreviate Q4SM IDs. Each ID in a grouped node has its own edge. Each ID in a grouped node has its own edge. Each ID in a grouped node has its own edge. Arrows are **direct hard edges** from prerequisite to dependent. Enter each once. The release fan-in is explicit even where transitively redundant. S4 is an external milestone with no supplied issue ID. No epic or merge destination is a blocker by itself.

```mermaid
flowchart TD
  a["Q4SM-43"] --> b["Q4SM-45"]
  a --> r["Q4SM-48"]
  b --> r
  c["Q4SM-41, Q4SM-42, Q4SM-44"] --> r
  f["Q4SM-46, Q4SM-47"] --> r
  h["Q4SM-29"] --> i["Q4SM-11"]
  s["S4 complete"] --> i
```

| Task | Action | Blocked By | Blocks | Parallelizable With | Target Milestone |
|---|---|---|---|---|---|
| 42 | Capture and replay | — | 48 | 41, 44, 46, 47 | v0.1.0 |
| 43 | Merge plain lists | — | 45, 48 | 42 (capture prep), 44, 47 | v0.1.0 |
| 45 | Select by count | 43 | 48 | 44, 46, 47 | v0.1.0 |
| 44 | Optimize packed dense | — | 48 | 41–43, 46, 47 | v0.1.0 |
| 46 | Optimize small counts | — | 48 | 41, 42, 44, 47 | v0.1.0 |
| 47 | Test shared residency | — | 48 | 41–44, 46 | v0.1.0 |
| 41 | Qualify PLE formats | — | 48 | 42–47 on fixed PLE | v0.1.0 |
| 48 | Verify and release | 41, 42, 43, 44, 45, 46, 47 | — | Independent S5 design | v0.1.0 |
| 29 | Verify and close | — | 11 | 39, 41–47 | post-v0.1.0 |
| 11 | Qualify capacity | 29, S4 | — | 28, 39 | post-v0.1.0 |
| 39 | Design TP2 | — | — | 11, 28, 29 | post-v0.1.0 |
| 21 | Defer toolkit | — | — | 27, 39 | post-v0.1.0 |
| 27 | Defer graph work | — | — | 21, 39 | post-v0.1.0 |
| 28 | Defer replicas | — | — | 11, 39 | post-v0.1.0 |
| 30 | Defer LRU | — | — | 31 lifetime study, 39 | post-v0.1.0 |
| 31 | Defer borrowing | — | — | 30 profiling, 39 | post-v0.1.0 |
| 25 | Close | — | — | — | v0.1.0 |
| 26 | Merge into 44 | — | — | — | v0.1.0 |

**Hard gates.** The export explicitly requires 43 before 45 and completion of all seven predecessors before **starting** 48. Require 29 before 11 as a proposed long-context safety gate. S4 completion is mandatory for 11. Neither 29 nor S5 gates 48. A failed far-offset test is a correctness defect to escalate immediately.

**Soft order.** Obtain 42's weighted replay before integrating 43. Reuse the same inputs for 45/46. The comparator and pf sweep can finish separately, so avoid a whole-ticket 42 → 43 block. Prefer 11's measured offload cells before 30/31. Static placement is a valid comparator for either. Serialize stand timings under GPU lock and rebase shared engine edits one at a time.

**Completion policy (proposed).** A measured no-go closes an experiment with evidence and the baseline retained. If 43 fails, record 45 as inapplicable after documenting its missing baseline. Missing inputs, unrun tests and unresolved parity failures stay open. Carry each decision and its evidence into 48.

## 3. Acceptance contract

Applies to every implementation below. For diagnostics test the control and replay outputs. For design-only work specify these checks for the future prototype. Paths below use **E** = `csrc/engine_iq.cu`, **W** = `csrc/kernels_iq_w4.cuh`, **S** = `csrc/kernels_iq_sm86.cuh`. A trailing + identifies a documented starting point. Unnumbered files have no supplied line anchor.

- **Control.** One 72-SM RTX 6000 24 GB, fixed driver/clocks/250 W, R1 UD-IQ4_XS, matched model, PLE, drafter and prompt hashes, forced packed S8TC, 65,536 INT8 slots, 2K/4K prompts, 32 generated tokens, nospec and linear. Log placement, peak/free VRAM and fallback. Preserve 10,240 resident experts for core tests. Keep B≤64, verify T≤8, exact dispatch, no tree, WY or cuBLAS fallback.
- **Arithmetic.** Gate A requires zero greedy ID differences against serial, exact rejection sampling, identical FP32 association, BF16 and Q8_1 codes/scales/sums. Compare intermediate bytes, state and eight ordered slots. Widen KV/index products before multiplication to `size_t` or `int64_t`. Require zero hot stack, local memory and spills, clean memcheck/racecheck/synccheck and unchanged sm_80 artifacts for sm_75-only edits.
- **Coverage.** Test B=1 through 64 and prompt lengths 65, 127–129, 255–257, 2050–2052, 2116, 4096 against default and chunk-1. At 4K preserve 33 dense and 32 sparse slices. Exercise T=1, captured/eager T=8, shorter eager blocks, accepted lengths 1–8, stop, budget, rejection continuation, transition restart and fixed-seed sampling with identical RNG consumption. Check BF16/INT4 KV controls at matched capacity.
- **Timing.** Capture outside timing. Warm up, alternate AB/BA, ≥30 event samples per replay cell, ≥10 fresh-process pairs per main cell without profiling. Join streams before stopping. Report median, p95 and paired 95% intervals. Weight by actual invocation counts using total baseline time / total candidate time. Measure prompt throughput and committed decode throughput separately at matched acceptance. Profile counters separately.
- **Decision.** Unless stricter below, promote a speed change only when the paired lower throughput bound exceeds 1.00 in its target. Reject any repeatable T=1/T=8 loss or >1% repeatable loss elsewhere. An inconclusive result keeps the original dispatch. A 5% claim requires a lower bound ≥1.05. Save commit, inputs, resource report, traces, parity results and per-cell decision. Abort on any correctness failure.

Existing stand entry points after configuring ENGINE, MODEL, PLE and DFLASH:

```bash
tools/verify_sm75_s4_linear.sh build "$MODEL" "$PLE" "$DFLASH"
for mode in nospec dflash2; do
    bash tools/bench_sm75_qsa_ple.sh 4096 int8 "$mode" time
    bash tools/bench_sm75_qsa_ple.sh 4096 int8 "$mode" trace
done
```

## 4. v0.1.0 issue specs

### Q4SM-42 · Isolate the prefill gap

**Sites and work.** Instrument E:2291–2360, 2888–2915 outside timed runs. Replay W:5184–5337 versus W:5341–5529 directly. For each layer save counts, ordered token/slot maps, weights, Q8 codes and ds. Report `T8 = Σ ceil(c_e/8)`, useful columns `Σ c_e/(8 T8)`, joined routed time/token and exposed stalls. T8 here counts tiles. Sweep M=64/128/256/512 in replay only. Compare 32/64 KiB shared preferences, checking actual pf residency (1→2 CTAs/SM ceiling).

**Pass / stop.** Compare merged plain and pf separately against original slices including list costs. ≥15% less routed time/token qualifies for investigation. Below that, prioritize 44. Require 43's stricter ≥1.25× before integrating plain. Run matched llama.cpp nospec `-ub` 64/128/256/512 with fixed logical batch, both shards, same KV, placement and timing boundaries. Report the residual gap at 64 and actual operator shapes. README lacks the paired R1 cell. If shards or controls are missing, mark comparison blocked. Never infer a kernel cause from 2211 tok/s. Remove capture instrumentation from timed builds.

### Q4SM-43 · Merge exact plain routing across slices

**Sites and work.** E:1600–1613+, 1996–2003, 2058–2582, 2888–2915 and W:5184–5337. Group original slices on one side of position 2051, initially 128 then 256 rows. At each layer run mixers, shared expert and router in slice order with absolute positions. Retain HC inputs, residuals, Q8, taps, weights and shared outputs. Protect aliased scratch by events. Concatenate sorted segments stably with a 256-expert scan, preserving window-relative token, slot and original weight. Run plain GU then down, join shared, reduce eight slots per slice, advance layer. Publish cursor once and run the final head only on the last row.

**Pass / stop.** Use a separate checked arena for 8×window assignments. The audit's 45.94 MiB at 256 is a subtotal. Fall back before mutation for allocation failure, partial residency or ≤64 rows. Preserve GDN register recurrence, PLE history, QSA tail and draft tap order. Require ≥1.25× weighted routed replay including lists and ≥1.05 lower paired bound on 4K prefill including joins. Reject lost residency, state drift or missed gates. Restore original chunk loop and discard the arena.

### Q4SM-44 · Specialize packed SK4 prefill

**Sites and work.** E:657–692, 2116–2119 and W:578–634, 780–828, 882–928. Start with Q5_K QKVZ [12288,2048] at B=32/64. Separately test full BT4 address hoisting, lossless `words[blk][bt][half][token8][quarter4]` plus `ds[blk][bt][token8]`, adjacent B=64 tile pairs and shared column XOR with `((row >> 2) & 1)` on both sides if scalar conflicts exist. Retain input for ba. Fuse panel production only after an inclusive win and a consumer-lifetime check.

**Pass / stop.** Preserve four intra-CTA streams starting at warp ID with stride four, reduction tree, fences, Q5 high bits and affine correction. Verify lane-tagged inverse bytes. No lookahead. Only if counters still implicate unpack/loads, test BT8 against two BT4 CTAs or two quartets sharing staged weights. Require Q5 ≥1.05× including transform, BT4 ≤96 or BT8 ≤128 registers/thread. Recheck each active packed format and require a prompt win. At ~30% wall share require ≥1.20× weighted packed plus measured ≥5% for that claim. Restore masked path for losers. Leave irregular shapes, BT1/2 and verify unchanged.

### Q4SM-45 · Choose plain or pf per projection

**Sites and work.** E:2330–2360, 2540–2566 and W:4868+, 5341–5529. Use 43's full-hot launcher. Leave global `use_wl = !exact_path` untouched. Emit disjoint device ranges of ≤64 per expert, no host count readback. Keep ≤8 plain and sweep thresholds 9/17/33 independently for GU and down. Finish all GU lists before down. Test stride 65→68 only for confirmed quartet conflicts (+768 B, retain two CTAs at 64 KiB). All threads must reach barriers.

**Pass / stop.** Replay counts 1,2,4,7,8,9,12,16,17,24,32,48,63,64,65,256. Compare GU K halves before SiLU, BF16 product and Q8 bytes, Q4_K down minimum term and final slots. Require ≥1.10× per selected bucket, ≥1.05× total routed over 43 with extra launches and a 4K prompt win over 43. Disable losing projections separately. If GU differs, try plain GU with pf down. Otherwise revert to 43.

### Q4SM-46 · Reduce small-count decode work

**Sites and work.** E:2337–2360, 2578–2582 and W:4599–4662, 5184–5337. Independently test B=1 GU/down grids 144/432→128/256, retaining 288/576 otherwise. Test GU stride 32→36 (4640 B total), singleton warp-0 epilogue only if absent, and full barriers before reuse. At c=1,2 try warp-per-output DP4A with integer subgroup sums before ordered FP32 updates. Retain IQ4_XS immediate permutations, two GU halves, Q4_K correction and separate weighted slots.

**Pass / stop.** Replay T=1/T=8 mixes and c=1,2,4,8. Require ≥1.08× combined routed, GU ≤80 registers at 256 threads with (256,3) and outer unroll 1, down ≤64 at 128 threads, preserving 3/8 CTA ceilings respectively. Confirm committed-token improvement in the targeted mode at identical acceptance. Revert each failing variant to plain dispatch.

### Q4SM-47 · Test recurrence and GQA residency

**Sites and work.** E:818+, 2147–2151, 2227–2242, S:3023–3166, 2908+ and W:1995+. Before capture compare default, maximum L1 and maximum shared using `cudaFuncAttributePreferredSharedMemoryCarveout`. Isolate policies by specialization. TU102 has 96 KiB unified, 32 or 64 KiB shared. Check occupancy API and measured active CTAs. Recurrence (8512 B) permits 3→7, INT8 GQA (24224 B) 1→2. Keep eight register state values/thread and both reduction trees.

**Pass / stop.** Only for shared-limited multirow GQA test two V panels of 16×128 at stride 136 halves (~20128 B, target three CTAs). Fence each reuse, compute softmax factors once per tile and retain 16 ordered splits, tails and empty identities. Compare B=1,8,32,64 per KV mode. Require ≥1.05× per selected kernel, measured residency gain, no layer slowdown and prompt improvement. T=1 has only 32 GQA CTAs. Restore original preference/layout on any miss.

### Q4SM-41 · Qualify higher-precision PLE

**Sites and work.** Locate `--ple-gguf` loader in E by option, then E:2058–2074, 2982+, S:1905–1947, 3293+. Validate GGUF type, shape and byte span before mapping. Keep IQ4_NL, add Q8_0 and BF16/F16 typed reads with identical 16-head hash, EOS history, row offsets and BF16 output. Check pinned host capacity (~11.52/21.8/41 GB respectively). Reject unsupported or truncated tables. Use genuine higher-precision inputs.

**Pass / stop.** Compare all heads and boundary rows against host decoding of the same table, including rejected drafts. Time lookup at B=1,8,64. Gate A applies within each format. Across formats compare GSM8K-200, teacher-forced KLD/PPL on identical tokens, acceptance and both speed modes. Label pairwise KL separately from BF16-reference KL. Proposed preset rule: require better GSM8K with no worse reference KLD/PPL and no reproducible speed loss. Otherwise keep IQ4_NL default. Missing Q8_0 blocks the A/B decision. Record optional BF16 capacity skips.

### Q4SM-48 · Release v0.1.0

**Hard start gate.** Verify completion records for 41–47 before any release work. Check `tools/serve.py`, `tools/chat_ui.html`, `.github/workflows/build-release.yml`, `deploy.sh`, `deploy.ps1`, `install.sh` and `README.md`. Align tag, asset names, sm_75 target and SHA-256 verification across build and installers.

**Pass / stop.** Stage candidate assets. Test clean install, tag upgrade and deliberately corrupted download rejection before replacing a working binary. Run the installed binary through Gate A and the benchmark matrix against the accepted build. Exercise `--serve-stdin`, DFlash2 + INT8 KV + PLE, UI streaming, `/v1/chat/completions` including `reasoning_content` and `tool_calls`, `/v1/responses`, `/v1/messages`, `/health` and `/v1/telemetry`. Require every smoke test to pass. Publish changelog, tested one-line Quickstart and verified assets only after success. Repeat from published tag. On failure halt rollout, retain the last validated binary and withdraw defective assets.

## 5. Post-v0.1.0 specs and re-entry criteria

### Q4SM-29 · Attach far-offset evidence

**Sites.** Review E:2164–2246, S:1957+, 2105+, 2231+, W:1995+ and `tests/sm75_kv64_test.cu`. Reuse the existing regression on a reserved GPU.

```bash
nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_75 \
  tests/sm75_kv64_test.cu -o build/sm75_kv64_test
./build/sm75_kv64_test
```

**Pass / stop.** Require BF16 row 4,400,000 (>INT_MAX elements) to land exactly with untouched neighbors. Verify split-KV and GQA split 3 with tail in split 15 against the host reference. Attach test output, zero-frame report and short serial parity. Close if already evidenced on the target build. On error block 11, narrow the failing product and rerun after correction.

### Q4SM-11 · Publish a tested context limit

**Sites.** E `allocate_states_and_scratch`, E:1600–1613+, 2164–2246, 2306–2310, 2420–2536, S:1957+, 2105+, 2231+, 2908+ and W:1995+. After S4 and 29 the agent prepares the protocol and instrumentation. The orchestrator owns stand builds and runs.

**Pass / stop.** Start at 65,536 slots for INT8 and compare INT4/BF16 where feasible. Proposed sweep doubles capacity until the first failure, then brackets the limit. Replay store, selection and split merge at first, middle and last legal rows. Compare resident and constrained placement at equal capacity. Log peak/free memory, hot/cold counts, DMA bytes/token, prefill and decode. Require successful cold and warm runs, correct retrieval at all planted positions and long serial parity with documented free headroom. Stop on OOM, unstable placement or any mismatch. Publish only the last passing point per mode.

### Q4SM-39 · Deliver a clean-room TP2 design

**Scope.** Design document under `docs/research/` only. Map E:2116–2246, 2291–2582 and W:5184–5337 to two 24 GB ranks. Budget per-rank weights, KV, state, scratch, communication and margin. Split gate/up channels 256 each with aligned down K slabs, eight Q heads and one matching KV head per rank. Retain ordered routing, replicated HC/index initially and single residual application. Compare peer and host-staged cases. Do not import third-party cache code.

**Acceptance.** No code or GPU runs in this issue. Require a byte ledger and a future test plan for 4/8/64/512 KiB and multi-MiB peer transfers, all 80 layer/rank expert checks and identical full-request state. Model exposed latency against resident single-card and offload controls. Independent partial sums can change FP32 order. Require ordered continuation or reject the exact design. Do not advance a design without memory fit and a plausible net latency win.

### Deferred experiments

| Task and site | Re-entry, microbenchmark and end-to-end stop |
|---|---|
| **21** · `tools/verify_sm75_s1.py` | Clear IQ3_S stack/local/spills first. Require zero tile errors, full 320/320 and 480 IDs on each GPU/toolkit pairing, 2051/2052, finite logits, unsupported modes and 8 GiB hybrid controls. Compare GSM8K-200, KLD and paired speed. Keep 12.8.1 on any regression. |
| **27** · E:2797–2804, 2982–2995, 3075–3094 | Trace eager versus captured gaps first. Capture only frequent fixed shapes with stable scratch outside host sampling. Require less exposed idle time and lower wall time per accepted token with identical rollback and RNG. Else keep eager short blocks. |
| **28** · E:2260–2360, 2420–2536 | Check topology and bidirectional transfer latency under PLE load. Measure two independent replicas first. Try stationary remote weights only for insufficient VRAM. Require lower single-request latency than matched offload and exact outputs, else retain replicas. |
| **30** · E:2306–2310, 2420–2536 | Replay actual misses at fixed memory. Separate static prefill seeding and decode LRU, fence reuse through last consumer. Report phase hit rates, zero-miss windows, bytes/token and window latency. Require lower exposed traffic and faster committed decode without prefill loss. Restore static placement on stale slots or no win. |
| **31** · E:1600–1613+, 2586–2590, 2888–2915 | Prove non-overlap with live window views and restore before final head use. Measure slots gained, DMA saved and restoration cost against fixed placement. Require byte-identical logits/argmax, clean memcheck and lower prefill wall time including restore. Disable borrowing otherwise. |
