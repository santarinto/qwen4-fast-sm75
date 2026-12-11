<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:0d8d0c3e33dc051569ba4140a98c0b2825e6907f0a67e963d22eb63a8db1b7ef -->

# Q4SM-19 · CUDA 13 on Quadro RTX 6000: compiler decision and experiments

**Decision:** Do not switch required CI or the stand default to 13.5.1. Its sm_75 **and** sm_80 cubins violate the existing zero-stack gate in the same IQ3_S MoE specialization. Keep 12.8.1 as the reference. A green GPU run cannot clear a failed static gate. A cubin comparison can qualify a compile job; it cannot qualify the linked executable, numerical results, graph capture or throughput.

## What NVIDIA supports

As checked on 2026-12-11, the [toolkit archive](https://developer.nvidia.com/cuda-toolkit-archive) lists **13.5.1**. The [offline compilation notice](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/) removes targets **below** CC 7.5 in 13.0. Its R580 end-of-support discussion concerns those older GPUs. Turing is still a supported offline target: the [13.5 nvcc manual](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#gpu-feature-list) lists compute_75/sm_75, even using sm_75 as the default. No sm_75 compiler deprecation or scheduled removal version was found in these notices. The [NVIDIA architecture lifecycle table](https://docs.nvidia.com/datacenter/tesla/drivers/cuda-toolkit-driver-and-architecture-matrix.html) lists both last toolkit and last driver for Turing as “Ongoing”. This conclusion is specific to code generation; individual libraries and profiling tools have their own hardware matrices.

[PTX ISA 9.5, warp MMA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma) retains target restrictions: use integer m8n8k16 and FP16 m16n8k8 on Turing. A newer assembler does not make Ampere INT8 m16n8k32 or native BF16 tensor math legal on sm_75. Keep BF16 as storage with explicit widening/rounding. The [13.5 Update 1 release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) include a ptxas fix for truncation in parameter/vector stores and a debug compilation fix for sm_80/90; neither implies a speedup for this optimized build.

**Host and deployment.** The x86-64 Linux host compiler tables expand GCC 6–14 to 6–16 and Clang 7–19 to 7–22 (major versions); both qualify Ubuntu 22.04. See the [12.8.1 guide](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-installation-guide-linux/index.html#host-compiler-support-policy) and [13.5 guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html#host-compiler-support-policy). Retain the same distro/libstdc++ when comparing; glibc is a distro qualification, not a blanket ABI guarantee for binaries built on newer hosts. The stand’s historical [12.8 setup](../../benchmarks/sm75/s0_compile_receipt.txt) isolated GCC 14 and older headers; 13.5 supports GCC 16, but this Ubuntu test does not qualify the stand’s native distro/header combination. Re-link against the matching CUDA libraries and verify the actual loaded libcudart/cuBLAS on the stand. The release notes give R580 as the CUDA 13.x minor compatibility floor and R620 for new 13.5 features/platforms. Record the actual driver; the CUDA version printed by nvidia-smi is not the nvcc version.

## Offline experiment

The input is the clean tree at `77d2dc5dff089cbf3aedb99e413555f69a7da540` (fork main, no PR #7 changes). Linux/amd64, no GPU passthrough. Both official Ubuntu 22.04 images reported GCC 11.4.0 and glibc 2.35. Image IDs below are registry manifest digests; nvcc versions are from inside the images.

| nvidia/cuda tag | nvcc | Registry digest (sha256) |
|---|---|---|
| 12.8.1-devel-ubuntu22.04 | 12.8.93 | a99a1860ba8e2916e5c3e73b72ec4c4301653a84586e05bfc9a2aa2d58027e97 |
| 13.5.1-devel-ubuntu22.04 | 13.5.79 | 45a781aa4eba7fee37221327b9f1b07cb1ed4c796c54041ece74c9566e5c3122 |

Reproduce from the repo root. The extra ptxas flag requests diagnostics; it does not set register caps or change optimization level. Keep both architecture logs even if the resource gate fails.

```bash
for v in 12.8.1 13.5.1; do
  mkdir -p "results/$v"
  docker run --rm -v "$PWD:/src:ro" -v "$PWD/results/$v:/out" -w /src \
    "nvidia/cuda:$v-devel-ubuntu22.04" bash -c '
      set -eu
      apt-get update -qq && apt-get install -y -qq python3
      for sm in 75 80; do
        rc=0
        NVCC_APPEND_FLAGS="-Xptxas=-v" bash tools/ci_compile_iq.sh "$sm" "/out/$sm" \
          >"/out/$sm.log" 2>&1 || rc=$?
        echo "$rc" >"/out/$sm.exit"
      done
      nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_75 \
        csrc/engine_iq.cu -lcublas -o /out/qwen4_fast_iq
      ldd /out/qwen4_fast_iq'
done
```

**Isolated hot instructions (sm_75).** The four probe opcode histograms match across toolkits. INT8 K16/K32 use respectively 2/4 `IMMA.8816.S8.S8` with 11/14 registers per thread. FP16 K16 uses 2 `HMMA.1688.F32`, 14 registers. BF16 storage uses 14 registers and integer conversion logic (including 3 PRMT, 6 SEL, shifts and predicates); no BF16 MMA. All four use zero static shared, stack and local bytes. Equal opcode counts do not prove identical scheduling or rounding results. See the paired probe dumps in [static evidence](../../benchmarks/sm75/static/q4sm-19/).

**Result.** Both compilers produced engine cubins on both targets. The script returned 0 for both 12.8.1 runs and 1 for both 13.5.1 runs: the final resource assertion rejected the new stack frame. All numbers below are static, from the same 686 matched engine symbols per architecture. Values are **12.8.1 → 13.5.1**. Registers are per thread; shared is static bytes per CTA. Spill store/load figures are assembler-reported bytes, not traffic per inference.

| Engine measurement | sm_75 | sm_80 |
|---|---:|---:|
| Kernel symbols with nonzero STACK / LOCAL | 0/0 → 1/0 | 0/0 → 1/0 |
| Maximum registers; symbols increasing / decreasing | 244 → 248; 35 / 46 | 247 → 248; 32 / 22 |
| Maximum static shared; symbols changed | 34,416 → 34,416; 0 | 34,416 → 34,416; 0 |
| Compiler warnings (all spill warnings) | 0 → 1 | 0 → 1 |
| IQ3_S expert gate/up prefill registers | 164 → 128 | 166 → 128 |
| Same kernel: stack / local / static shared | 0/0/19,456 → 16/0/19,456 | 0/0/19,456 → 16/0/19,456 |
| Same kernel: spill stores / loads | 0/0 → 16/20 | 0/0 → 28/32 |

The failing kernel is `k_moe_gu_silu_q8_pf<21>` (GGML_TYPE_IQ3_S). LOCAL remains zero even here: check STACK and both spill diagnostics. This 256-thread CTA needs 41,984 registers at 164/thread versus 32,768 at 128/thread before allocation rounding. On a 65,536-register Turing SM the register-only upper bound moves from one to two such CTAs (8 to 16 warps); the compiler bought that possibility at a spill cost. Actual occupancy and runtime remain unmeasured. Serial S1 does not dispatch this batched prefill path, but CI checks **all** instantiated kernels. Do not exempt the symbol. Full [sm_75](../../benchmarks/sm75/static/q4sm-19/sm75-resources.csv) and [sm_80](../../benchmarks/sm75/static/q4sm-19/sm80-resources.csv) per-symbol deltas accompany the ptxas transcripts.

**Whole-engine sm_75 SASS.** IMMA and HMMA site counts are unchanged (7,330 and 96); DP4A (`IDP.4A.S8.S8`) changes from 53,913 to 53,871. Five grouped MoE down specializations fall from 120 to 112 sites each; two IQ1_M K2048 MMVQ variants lose one each. The B=1 IQ3_S MMVQ retains eight DP4A sites, and the Q4_0 16-row split-K packed MMQ retains twelve IMMA sites. These are disassembled instruction locations across instantiated functions, not warp issues per token. [Counts by symbol](../../benchmarks/sm75/static/q4sm-19/sm75-hot-opcodes.csv). The probe PTX version moves from 8.7 to 9.5 with the same sm_75 target.

**Host link:** Both sm_75 executables linked successfully against their image's cuBLAS. This establishes Linux host compilation and linking only; neither executable opened a CUDA context here. A stand with toolkit 13.5.0 is a different compiler build: record its patch version or reproduce with the exact 13.5.1 image above.


## Ranked experiments (order and risk are estimates)

[Report §5.1](../REPORT-sm75.md) models a single short IQ3 nospec stream by scaling the 3090 bandwidth by 672/936 and then applying an estimated 0.60–0.80 efficiency factor. It assumes resident experts. Do not transfer that range to mixed IQ4, prefill, or two GPUs. At B=1 an extra weight read competes directly with the useful bytes/token; at larger B the same tile can serve several tokens. Hence profile the active B=1 path first. A compiled specialization may never launch in S1.

**Measurement commands.** Reserve one idle GPU, fix clocks/power policy and pack, repeat identical unprofiled runs before and after each change; record median and range, prefill separately from decode. Use a Turing-capable Nsight Compute (use the version matched to the executable) and compatible Systems profiler ([GPU support table](https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html#gpu-support)). The commands below use Bash arrays. Start with a timeline to identify active kernels and separate startup, serial prefill and graph replay. Use NCU counters for diagnosis only; replay time is not user-visible latency.

```bash
export CUDA_VISIBLE_DEVICES=0
MODEL=models/qwen4_iq.q4iq
PLE=models/Qwen4-35B-A3B-ngram-IQ4_NL.gguf
run=(./qwen4_fast_iq --model "$MODEL" --ple-gguf "$PLE" --mode nospec
     --ids 248045,846,198,9419,0,248046,198,248045,74455,198
     --kv bf16 --max-seq 4096 --max-new 32 --temp 0 --seed 42 --stop-ids -1)
trace() { nsys profile --cuda-graph-trace=node --force-overwrite=true -t cuda -o "$1" "${run[@]}"; nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_api_sum "$1.nsys-rep"; }
measure() { ncu --graph-profiling node --kernel-name-base demangled -k "regex:$1" --launch-count 16 --metrics "$2" "${run[@]}"; }
trace base
```

| Rank / stage / risk | Change and reason | Bench command and decision metric |
|---|---|---|
| 0 · S2 prerequisite / S3 · medium | Restore zero spills in `k_moe_gu_silu_q8_pf<IQ3_S>` before toolchain promotion. Try processing the eight-token branch as two four-token subtiles; its paired ag/au arrays and inlined IQ3_S unpack compete for registers. Preserve accumulation order within a token; measure lost weight reuse. | Run both static gates first, then `measure k_moe_gu_silu_q8_pf sm__warps_active.avg.pct_of_peak_sustained_active,gpu__time_duration.sum` on IQ3_S B>8 prefill in S3; compare ns/output, check B=63/64/65 and tail against serial. |
| 1 · S2 baseline → S3 · medium | In the [MMVQ loaders](../../csrc/kernels_iq_sm86.cuh), test aligned contiguous loads of packed IQ blocks/scales for neighboring lanes; keep format-specific decode and tail bounds. First establish whether sector waste or codebook lookup dominates. | `measure k_moe_down_t1 dram__bytes_read.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,gpu__time_duration.sum`. Compare DRAM bytes, sectors per identical output tile and kernel ns; confirm decode time falls. |
| 2 · S3 · medium | If it appears in S3 traces, shorten fragment lifetimes or reduce unrolling in the IQ2_XS batched expert kernel (169 → 188 registers, no spills). Use the B=1 IQ3_S gate/up kernel (64 → 64) as a control; it already meets the register-only ceiling for 32 warps. Turing has 65,536 registers and at most 32 resident warps/SM: fewer registers help only across a block residency boundary. Keep spills and STACK/LOCAL zero. | `measure k_moe_gu_silu_q8_pf sm__warps_active.avg.pct_of_peak_sustained_active,gpu__time_duration.sum`. Compare active warps and ns with identical block dimensions; reject slower kernels even if occupancy rises. |
| 3 · S3 · high | Benchmark the DP4A MMVQ dispatch against packed INT8 MMQ at B=1/8/64, including quantization and layout cost. K32 in [the adapter](../../csrc/kernels_iq_sm75.cuh) requires two M halves times two K halves; reuse each B operand and interleave independent accumulators. Use separate starts with the same logical weights prepared in the appropriate raw or packed layout (never pass packed bytes to raw MMVQ). Thin decode tiles can waste MMA lanes; batched prefill can amortize the split. | `trace dispatch` for each forced implementation in an S3 prototype: sum quantize + matmul ns per prompt token, compare end-to-end prefill. B>1 requires the new batched path; merely extending S1's prompt leaves B=1. Run the S2 oracle for every tile variant. |
| 4 · S3 · medium | Sweep shared strides/padding of sA/sB in a new S3 dispatch prototype for k_gemm_f16tc_nt (defined but never launched on main; current tile uses stride 40 for BK=32); keep its two K8 accumulations and FP32 reference. Lane-to-bank collisions can serialize loads; extra padding may instead reduce resident blocks. | `measure k_gemm_f16tc_nt l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,gpu__time_duration.sum` on the prototype’s batched FP16 path; compare conflicts/CTA, shared bytes and ns at fixed shape. |
| 5 · S3/S4 · high | Fuse a measured adjacent quantize/consumer pair in forward_target_body with a single owner per output; keep existing fused expert gate/up/SiLU where already present. Avoid an intermediate write/read and a launch; watch longer register lifetimes and rounding boundaries. | `trace fusion`: compare kernel count and summed duration per decoded token, then DRAM traffic with `measure 'k_moe_.*' dram__bytes_read.sum,dram__bytes_write.sum`; repeat full logits checks. |
| 6 · S4 · medium | S1 already captures dense/sparse T=1. Measure gaps on replay before expanding capture to admitted verification lengths; dimension scratch to largest captured B and check stop/rollback. | `trace graphs` with eager and captured prototype at identical inputs; compare cudaGraphLaunch count, GPU idle intervals and wall time per accepted token. For speculative modes record acceptance as well as latency. |
| 7 · S5 · high | First compare independent single-card replicas. Only for capacity pressure prototype routing remote expert work to the second card; keep weight blobs stationary, batch activation transfers. Check topology/P2P; budget both legs of host staging without P2P, plus contention with PLE. Two 672 GB/s cards do not double single-request bandwidth. | `nvidia-smi topo -m`; run `(CUDA_VISIBLE_DEVICES=0 "${run[@]}") & (CUDA_VISIBLE_DEVICES=1 "${run[@]}") & wait` for replica throughput. For a split prototype expose both devices and run `trace split`; count D2H/H2D bytes and transfer time per token, expert hit fraction and single-request latency against resident and forced-offload baselines. |

## Stand acceptance sequence

1. Reserve each card; inventory index, compute capability, driver, free VRAM, power/clocks, PCIe width/speed, memlock and NUMA. Build **linked** executables from identical sources with each toolkit (same nvcc flags as the [S2 protocol](https://github.com/santarinto/qwen4-fast-sm75/blob/5e116c055acfd6a4a80326a3366c48da31a986c1/docs/SM75-S2.md)); record binary and library versions/hashes. Use the PR #7 harness at that revision or its merged equivalent for both compilers: run `bash tools/check_sm75_build.sh build-isa` there to build the tile executable independently of the engine resource failure. The pinned PR has identical csrc to the offline input.
2. In each build, on each card separately, run `CUDA_VISIBLE_DEVICES=$card build-isa/sm75-tile-test`. Require sm=75, pass=true, zero failures for INT8 K16/K32, FP16 K8 split and BF16 roundtrip. Retain four labeled JSONs.
3. Per card and toolkit, run the **full** [S1 harness](../SM75-S1.md#verification-protocol) with the recorded pack, PLE, tokenizer and prompts, SHA and a unique output file. Require all 320 reset/fresh comparisons and cross-build equality of all 480 IDs, including the 2050/2052 prompts. Repeat the 2051/2052 prefix recomputations, ten-row finite logits/argmax check, CLI/stdin rejection and forced 8 GiB hybrid-versus-resident dump regression in [the S1 receipts](../../benchmarks/sm75/README.md).
4. On one reserved card run the pinned S2 GSM8K-200 and teacher-forced logits protocol for both compilers. Compare individual answers to the 195/200 S1 baseline; check shapes, finite logits, top-1 changes and masked KLD on identical corpus IDs. Obtain matching Ampere and BF16 reference dumps before claiming Gate B. Full speculative Gate A requires supported hardware/modes; Turing S1 repeatability is a different check.
5. Before moving a fork-wide toolchain pin, repeat existing compile/resource gates for sm_86/89 and compare sm_90 to its [documented baseline failure](../../benchmarks/sm75/s1-sm90-baseline-4553ca0.json); a successful sm_80 compile alone cannot qualify release targets.
6. Alternate toolkit order on each idle card for at least five unprofiled warm comparisons of the fixed S1 workload. Keep per-prompt prefill and decode distributions, memory peaks and clocks. Investigate consistent regressions before promotion. Run the candidate-specific profiler experiments above only once the corresponding S-stage path exists. No new GPU timing is claimed here.


<!-- /coderabbit-ai-generated:v1 -->