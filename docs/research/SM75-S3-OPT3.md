<!-- coderabbit-ai-generated:v1 -->

# Turing batched prefill and dense IQ matmul selection

On sm_75, nospec prefill processes up to 64 consecutive prompt tokens per target forward. Set `Q4SM_PF_CHUNK=1` for the serial oracle; integers through 64 are valid. Prompt length is limited by the configured context, not the chunk size. For example, 129 tokens use 64 + 64 + 1 rows. A chunk ends at token 2051 before switching from dense to sparse attention. Decode still captures single-token graphs. Verification, tree speculation and DFlash remain unavailable.

Activations and phase scratch use the configured chunk capacity. Split-KV partials reserve 16 splits per token so the attention reduction follows the serial order. GDN verification saves need only one row. Turing uses the existing convolution and GDN recurrence; WY and the larger cuBLAS prefill branch require BF16 operations outside this port.

## Compare the matmul implementations

Set `Q4SM_IQ_MATMUL_MODE` before engine startup. It affects Turing dense projections; routed expert kernels keep their own dispatch.

| Mode | Weight layout and compute |
| --- | --- |
| auto (default) | Keep the existing VRAM policy for packed weights. Unpacked exact-path multiplies use DP4A. |
| dp4a | Keep GGML weights in their original layout. MMVQ handles eight Q8_1 rows at a time; partial tiles use single-row kernels. |
| s8tc | Repack eligible formats such as IQ4_XS during load. For IQ3_S and IQ2_XS, the eight-row MMQ kernel packs signed INT8 operands in registers. IQ2_XS retains a distinct scale for each half of the 32-weight group. |

No measured crossover or new automatic threshold is assumed.

## Quadro RTX 6000 stand

Reserve one idle device and set `CUDA_VISIBLE_DEVICES` to its index. From the repository root, use CUDA 12.8, Compute Sanitizer, Python with NumPy, and set `MODEL` and `PLE_GGUF` to the target Q4IQ and corresponding PLE weights. Keep raw engine logs private.

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:2c542edd58f540101969720b5c5db149ef8446aa2f4b1693f4f1c98797fc5d08 -->

```bash
set -euo pipefail
mkdir -p build/s3
nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_75 -Xptxas=-v \
  csrc/engine_iq.cu -lcublas -o build/s3/engine 2>build/s3/ptxas.log
python3 tools/check_ptxas_spills.py build/s3/ptxas.log
for mode in auto dp4a s8tc; do
  Q4SM_IQ_MATMUL_MODE="$mode" bash tools/verify_sm75_s3_prefill.sh \
    build/s3/engine "$MODEL" "$PLE_GGUF" | tee "build/s3/prefill-$mode.txt"
done
bash tools/bench_sm75_dp4a_vs_s8tc.sh build/s3/matmul
for format in IQ3_S IQ4_XS IQ2_XS; do
  tc_family=k_ggml_mmq_s8tc_
  if [[ $format == IQ4_XS ]]; then tc_family=k_s8tc_packed_; fi
  for batch in 8 16 32 64; do
    for out_type in f32 bf16; do
      for family in k_ggml_mmvq_ "$tc_family"; do
        launches=$((batch / 8))
        if [[ $family == k_s8tc_packed_ ]]; then launches=1; fi
        ncu --kernel-name-base demangled --kernel-name "regex:${family}" \
          --metrics gpu__time_duration.sum,sm__warps_active.avg.pct_of_peak_sustained_active \
          --launch-count "$launches" build/s3/matmul/bench "$format" "$batch" "$out_type"
      done
    done
  done
done
```

Each profiler invocation captures the matching launches for one matmul at the selected format, batch size and output type, using the same first shape (N=8192, K=256) for both kernel families. The standalone benchmark also accepts partial filters, such as `bench IQ4_XS 32` to run both output types at B=32.

The prefill verifier compares eight greedy output IDs per prompt for lengths 1, 7, 8, 16, 63, 64, 65, 129, 2050, 2051, 2052 and 2116. Logit comparisons are limited to the eight short prompts, so the two FP16 dumps still need about 335 MiB of temporary space. The throughput CSV includes every prompt. Memcheck repeats batched generation on the short prompts and the 2116-token prompt, which includes a full sparse chunk.

The microbenchmark uses synthetic wire-format weights and exactly quantizable BF16 inputs. It checks FP32 output against an independently decoded host dot product and checks BF16 output at BF16 precision. CUDA events measure 50 repetitions of activation quantization plus production matmul for each output type, excluding weight packing, copies and reference calculation. Compare unprofiled CSV rows at the same format, N, K, B and `out_type`.

<!-- /coderabbit-ai-generated:v1 -->
