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

```bash
set -euo pipefail
mkdir -p build/s3
nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_75 -Xptxas=-v \
  csrc/engine_iq.cu -lcublas -o build/s3/engine 2>build/s3/ptxas.log
python3 tools/check_ptxas_spills.py build/s3/ptxas.log
bash tools/verify_sm75_s3_prefill.sh build/s3/engine "$MODEL" "$PLE_GGUF" | tee build/s3/prefill.txt
bash tools/bench_sm75_dp4a_vs_s8tc.sh build/s3/matmul
for family in k_ggml_mmvq_ k_ggml_mmq_s8tc_ k_s8tc_packed_; do
  ncu --kernel-name-base demangled --kernel-name "regex:${family}" \
    --metrics gpu__time_duration.sum,sm__warps_active.avg.pct_of_peak_sustained_active \
    --launch-count 20 build/s3/matmul/bench
done
```

The prefill verifier compares all FP16 logits and eight greedy output IDs per prompt at lengths 1, 7, 8, 16, 63, 64, 65 and 129, reports unsanitized prefill tok/s, and repeats batched generation under memcheck. It needs temporary disk space for both logits dumps (about 335 MiB).

The microbenchmark uses synthetic wire-format weights and exactly quantizable BF16 inputs. It checks every FP32 output against an independently decoded host dot product. CUDA events measure 50 repetitions of activation quantization plus production matmul, excluding weight packing, copies and reference calculation. Compare the CSV rows at the same format, N, K and batch size; use the unprofiled run for timing.
