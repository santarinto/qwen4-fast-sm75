<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:5f98bf37e3185d7d2d8a457f9fdb4563e0377af019518faa4f8524e0ef196d76 -->

# Turing long context and packed S8TC study

## What the 4K trace established

[Stand receipt](../../benchmarks/sm75/qsa-ple-s8tc-4k-int8.json) supplied for engine build `95fc832d88b77abe2387ba193ffcd665d9e92f94`, CUDA 12.8.1, driver 620.73.04, Nsight Systems 2025.3.1.90. Quadro RTX 6000, 250 W limit, unlocked SM clock sampled at 1275–1620 MHz under load. Synthetic 4096-token prompt, 32 generated tokens, 65,536-slot INT8 cache, UD-IQ4_XS, UVA token embedding, chunk 64, forced S8TC. All 10,240 experts were resident in both modes. The stand confirmed all four timing and trace commands exited successfully.

| Mode | Ready VRAM (GiB) | Prefill (tok/s, 3 post-warm-up rows) | Decode (tok/s) | Mean accepted |
|---|---:|---:|---:|---:|
| Nospec | 19.35 | 1328.4–1329.3 | 105.5 | — |
| Linear DFlash2 | 19.63 | 1321.1–1324.8 | 142.7–142.9 | 2.067 |

The nospec timeline sums to 3846.7 ms of kernel time: 1392.65 ms packed S8TC (36.2%), with 379.70 ms in the Q5_K BT=4 BF16-output SK4 specialization alone. QSA score/top-k plus index tail commit cost 15.37 ms, INT8 gather/attention 231.50 ms and split merge 30.81 ms. These are sums of GPU kernel durations across the request; they are not elapsed time or exclusive critical path shares. Routed IQ4_XS gate/up and down stile kernels are also large consumers (roughly 842–848 ms and 382–385 ms respectively, across the traces).

Raw MMQ S8TC had zero calls. The packed SK4 family was the largest packed contributor in both the prefill estimate and the reported steady verify window. The latter recorded 3.408 ms across SK4 formats in a 14.51 ms PLE-to-PLE window. Treat those window totals as approximate attribution: the 4096-token prefill has **65** target chunks, because the split at 2051 produces ⌈2051/64⌉ + ⌈2045/64⌉ chunks. A cutoff at the 65th PLE lookup excludes part of the last prefill chunk; consecutive PLE lookups straddle two forwards.

## QSA, KV and PLE audit

- Turing prefill and linear verify split at position 2051 to preserve serial attention selection. For zero-based positions 0–2050 the GQA kernel uses contiguous KV. From position 2051 it consumes up to 512 groups of four plus the live tail (at most three rows); the score scan still considers the available completed groups. KV store prepares index operands, the tail commit maintains incomplete groups, and sparse score/top-k is separate from the payload. T=1, small verify batches and larger prefill batches use distinct scorer launch shapes.
- The first GQA stage partitions the selected rows into 16 splits per query and per KV head on Turing. The kernel resolves sparse group IDs and stages K/V to shared memory before the FP16 Tensor Core contractions. The separate merge combines partial output and online softmax statistics, applies the gate and can emit Q8. The [wide-address audit](SM75-KV64-AUDIT.md) still applies.
- For a single KV head and token, BF16 stores 1024 bytes (both K and V), INT8 stores 512 bytes plus 32 bytes of FP16 scales, and INT4 stores 256 bytes plus 32 bytes of scales. These are logical payload sizes, before fetch granularity and cache effects. BF16 converts to FP16; INT8 converts/scales signed bytes and INT4 extracts and recenters nibbles before scaling. KV mode affects write and read cost, not sparse index precision or selection. A profile can time fused gather/unpack/attention; it cannot time gather separately without instrumentation or counters.
- `k_embed_widen_iq` needs the token row to begin target computation. PLE looks up 16 mapped IQ4_NL rows from token IDs and two history tokens, then downstream projections and gating consume the result before layer 1. Only the lookup is independent of layer 0 output. The nospec trace summed 1.85 ms of embedding widen and 2.74 ms of PLE lookup across the request; steady lookup medians were 4.1 us nospec and 7.1 us DFlash2. The preceding layer-0 kernel alone took about 4 us; it does not measure the full overlap window. Those small lookup times do not justify implementing stream staging from the 4K receipt.
- A later overlap experiment should time from current IDs and committed history readiness to the first PLE consumer. Prefill publishes IDs per chunk; verify consumes drafted IDs and must respect the accepted history after rejection. Moving the lookup to a second stream needs producer/consumer events in eager and captured graphs, and protection against reuse of IDs, history and output scratch. Embedding widen has no comparable same-forward window. Test larger contexts first; if lookup stays small, leave the current stream schedule alone.

## Packed Q5_K S8TC lookahead: rejected

The experiment at `f735ea5` tested `Q4SM_SM75_S8TC_PIPE=0/1` for packed Q5_K SK4 (BT=1 and BT=4) on sm_75. The candidate issued next-tile weight loads before current FP32 scaling, while byte permutation still followed accumulation. The register probe's PRMT/FFMA overlap did not establish that this kernel could hide the additional address and predicate work.

The Quadro RTX 6000 stand used CUDA 12.8.1, driver 620.73.04 and Nsight Systems 2025.3.1.90, with a 250 W limit and unlocked SM clocks sampled at 1275–1620 MHz under load. Both builds used the same synthetic 4096-token prompt, generated 32 tokens, and used UD-IQ4_XS, 65,536 INT8 KV slots, UVA token embedding, chunk 64, and forced S8TC. All 10,240 experts were resident.

| Mode | Metric | Flag 0: mean (range) | Flag 1: mean (range) | Ratio (1/0) |
|---|---|---:|---:|---:|
| Nospec | Prefill tok/s | 1329.3 (1326.2–1330.9) | 1327.0 (1325.7–1328.2) | 0.998 |
| Nospec | Decode tok/s | 105.47 (105.4–105.5) | 104.48 (104.4–104.6) | 0.991 |
| Linear DFlash2 | Prefill tok/s | 1325.4 (1323.4–1327.1) | 1321.3 (1319.8–1322.8) | 0.997 |
| Linear DFlash2 | Decode tok/s | 143.02 (142.9–143.2) | 141.77 (141.7–141.9) | 0.991 |
| Linear DFlash2 | Mean accepted | 2.067 | 2.067 | 1.000 |

Per-run measurements behind this table (both builds, both run orders), the aggregate means/ratios, parity hash, memcheck and STACK/LOCAL checks, and Q5_K SK4 kernel totals are recorded in [qsa-ple-s8tc-pipe-ab.json](../../benchmarks/sm75/qsa-ple-s8tc-pipe-ab.json).

Each timing cell has six post-warm-up measurements across the original and reversed orders. Decode throughput fell by 0.82–0.89% in the reversed repeat, in the same direction as the original run. Generated IDs matched across the tested builds.

Whole-trace totals for BF16-output `k_s8tc_packed_16r_sk4<Q5_K, BT, false>`:

| Mode | BT | Calls per build | Flag 0 (ms) | Flag 1 (ms) | Duration change |
|---|---:|---:|---:|---:|---:|
| Nospec | 4 | 1920 | 380.94 | 387.94 | +1.8% |
| Nospec | 1 | 990 | 40.80 | 43.96 | +7.7% |
| Linear DFlash2 | 4 | 1920 | 379.59 | 388.13 | +2.3% |
| Linear DFlash2 | 1 | 510 | 23.22 | 25.35 | +9.2% |

The reported timeline windows showed the same direction. Before the 65th PLE lookup, BT=4 took 369.58 → 376.19 ms for nospec (+1.8%) and 368.31 → 376.53 ms for DFlash2 (+2.2%), at 1861 calls each. In the subsequent window, BT=1 took 38.27 → 41.24 ms for nospec (+7.7%, 930 calls) and 20.69 → 22.62 ms for DFlash2 (+9.3%, 450 calls). Between PLE lookups 70 and 71, BT=1 took 1.236 → 1.331 ms (+7.7%) and 1.385 → 1.513 ms (+9.2%), respectively, at 30 calls each. These approximate windows have the boundary limitations described above; the whole-trace comparison uses matched call counts.

Both standalone tests exited with zero memcheck errors and produced identical output bytes (23,630 bytes; SHA-256 `51195d1442f7e8883d8ce264fdb5d99cb4fd48ee1dd63b5b8c320eb92c21e5df`). The sm_80 flag builds were byte-identical. Both sm_75 engine builds reported zero stack, local memory and spills across all 693 entries. For BF16 output, BT=4 held at 96 registers and BT=1 went from 50 to 48 registers; shared memory stayed at 2048 bytes.

**Decision:** Remove this lookahead and keep the existing schedule. Passing parity and resource checks did not translate to a speedup: the targeted kernels slowed down at matched call counts, and request throughput fell in both modes. These measurements reject this implementation; they do not isolate the cost of each added instruction. There is also no measured case for adding shared-memory staging solely to use `ldmatrix`: the architecture probe found LDS and LDSM effectively tied on a resident tile.

## Stand protocol

### Long context matrix

Set `ENGINE`, `MODEL`, `PLE` and (for DFlash2) `DFLASH` to the stand executable and matching weights. Use one idle sm_75 GPU; record the engine revision, toolchain, actual clocks, power policy, expert resident counts and ready VRAM for every cell.

```bash
for cap in 4096 16384 65536; do
  for kv in int8 bf16 int4; do
    bash tools/bench_sm75_qsa_ple.sh "$cap" "$kv" nospec time
    bash tools/bench_sm75_qsa_ple.sh "$cap" "$kv" nospec trace
  done
done
for cap in 2050 2051 2052; do
  bash tools/bench_sm75_qsa_ple.sh "$cap" int8 nospec trace
done
```

The script uses 65,536 slots by default, leaves 64 slots for generation at 64K, and runs one warm-up and three measured requests in each timing cell. Report the last three rates and TTFT, plus spread; repeat with fresh processes/reversed format order if noise approaches the differences. If an allocation fails or changes expert placement, report it as a capacity result. For smaller contexts where necessary, rerun all three formats with the same smaller `MAX_SEQ` (8192 for 4K, 32768 for 16K); compare only runs with matched residency and allocation. Do not use timing from a trace process.

In Nsight Systems, use target `k_embed_widen_iq` and graph node/launch correlation to bracket target forwards. For the transition controls compare the last prefill chunk and the first two decode forwards. Report prefill and steady decode separately: KV store and index tail commit, score variants, top-k, fused GQA gather/attention, split merge, token embedding, and PLE lookup (duration and count). Record the full layer-0 overlap window and PLE median and tail durations separately. If fused attention dominates, collect kernel duration, DRAM read bytes, L2 read sectors/hit rate and relevant shared bank conflicts with the installed profiler and report padded/tail work; do not estimate gather-only time from a fused total. Keep traces private; report only aggregate timings and resource counts. A cross-format speed result does not establish model quality; use BF16 and the repo accuracy/KLD checks before changing KV selection.


<!-- /coderabbit-ai-generated:v1 -->