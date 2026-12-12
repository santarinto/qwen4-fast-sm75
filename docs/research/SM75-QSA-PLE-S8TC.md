<!-- coderabbit-ai-generated:v1 -->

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

## Track 2 experiment

Build with `-DQ4SM_SM75_S8TC_PIPE=1` to enable the experiment on sm_75 only. Omit the flag or pass 0 for the baseline. The experiment covers only Q5_K packed SK4 at BT=1 and BT=4. After the last activation subtile has consumed the current weight codes, prepare the next split-K tile's codes before accumulating the current FP32 result. Only four decoded words are carried forward; current tile scales and activation loads keep their original roles. The next read is predicated on another tile remaining in the current warp's K loop. In the standalone CUDA 12.8.1 build, next-tile loads issue before FP32 scaling for BT=4 BF16 output; the byte permutation still follows accumulation. This is a load lookahead with extra address and predicate work, so it needs a timing comparison. No new shared-memory traffic, tile layout or MMA instruction is needed.

The architecture probe establishes overlap for independent PRMT and FFMA, with no engine speedup implied. Q5_K has real byte permutation and code preparation; Q8_0 is already byte packed. The near tie for LDS versus LDSM on an already resident tile provides no case for staging global codes through shared memory and adding a barrier. Reconsider only if a real kernel profile identifies avoidable layout costs. Compile receipts are required before GPU tests; SASS scheduling, eligible warps, register pressure and total duration decide whether the lookahead actually helps.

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

### Flag comparison

Use the same toolkit for both `sm_80` cubins and compare the complete files:

```bash
for flag in 0 1; do
  nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_80 --cubin \
    -DQ4SM_SM75_S8TC_PIPE="$flag" csrc/engine_iq.cu -o "sm80-$flag.cubin"
done
cmp sm80-0.cubin sm80-1.cubin
```

Build both `sm_75` executables with the same compiler and flags:

```bash
for flag in 0 1; do
  nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_75 \
    -DQ4SM_SM75_S8TC_PIPE="$flag" -Xptxas=-v csrc/engine_iq.cu \
    -lcublas -o "iq-pipe-$flag" 2>"ptxas-$flag.log"
  python3 tools/check_ptxas_spills.py "ptxas-$flag.log"
  cuobjdump --dump-resource-usage "iq-pipe-$flag" >"resources-$flag.txt"
  nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_75 \
    -DQ4SM_SM75_S8TC_PIPE="$flag" tests/sm75_s8tc_pipe_test.cu -o "pipe-test-$flag"
  compute-sanitizer --tool memcheck --error-exitcode 1 --log-file "memcheck-$flag.txt" \
    "./pipe-test-$flag" >"output-$flag.bin"
done
cmp output-0.bin output-1.bin
```

Check zero STACK and LOCAL in both resource reports. Run the existing prefill, linear and hybrid parity gates:

```bash
export Q4SM_IQ_MATMUL_MODE=s8tc Q4SM_PF_CHUNK=64
for flag in 0 1; do
  bash tools/verify_sm75_s3_prefill.sh "./iq-pipe-$flag" "$MODEL" "$PLE"
  bash tools/verify_sm75_s4_linear.sh "./iq-pipe-$flag" "$MODEL" "$PLE" "$DFLASH"
  bash tools/verify_sm75_s4_tree.sh "./iq-pipe-$flag" "$MODEL" "$PLE" "$DFLASH"
done
```

Also compare exact generated IDs between builds at matching mode and KV format, including long prompts and a rejection case. For the synthetic INT8 cells, compare the `ALL_*_IDS` lines in the private timing logs. Before any promotion, require the repository quality/KLD gate as applicable and separate timings for prefill and committed decode. The paired build and benchmark are also useful if the candidate loses: they distinguish a scheduling change from a dispatch or residency change.

Start with paired 4K INT8 cells:

```bash
for mode in nospec dflash2; do
  for kind in time trace; do
    for flag in 0 1; do
      ENGINE="./iq-pipe-$flag" bash tools/bench_sm75_qsa_ple.sh 4096 int8 "$mode" "$kind"
    done
  done
done
```

Reverse the flag order in a repeat. Confirm residency and clocks match. Compare the Q5_K SK4 specialization separately for BT=4 prefill and BT=1 target verify; do not aggregate draft, Q8_0, or routed stile kernels into the candidate result. Return total duration/count, timings and acceptance, and register usage for the targeted kernels. If the kernel result moves but request time is within the spread, keep the flag off.
