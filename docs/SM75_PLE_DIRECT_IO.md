# sm_75 PLE direct-I/O mode

The default PLE path remains the existing resident zero-copy UVA load. Direct I/O is an opt-in Linux path for large PLE GGUF tables that should stay on NVMe instead of being faulted into pinned host RAM.

## Select a mode

```sh
# Existing behavior: load the validated PLE tensor into mapped/pinned host RAM
./qwen4_fast_iq --ple-io resident --ple-gguf /data/Qwen4-35B-A3B-engram-BF16.gguf_file ...

# Bounded O_DIRECT row cache; all other options and model inputs are unchanged
./qwen4_fast_iq --ple-io direct --ple-cache-mb 256 --ple-prefetch-threads 4 \
  --ple-gguf /data/Qwen4-35B-A3B-engram-BF16.gguf_file ...
```

Equivalent environment defaults are `Q4SM_PLE_IO=resident|direct`, `Q4SM_PLE_CACHE_MB=256`, and `Q4SM_PLE_PREFETCH_THREADS=4`; explicit CLI arguments override them. Cache sizes are accepted from 1 to 65536 MiB and worker counts from 1 to 32. Unsupported filesystems automatically use buffered `pread` rather than failing startup. Direct mode is Linux-only; Windows continues using its existing resident/mapped path.

## Design and trade-offs

- The existing GGUF parser and dictionary bounds checks still run before either mode is selected. The resident implementation is unchanged and remains the compatibility/control path.
- In direct mode the GPU computes the usual hash row IDs (including the existing tree/speculation context rules). Only the at-most `batch × 16` row IDs cross back to the host. This keeps rank0 as the sole PLE owner in TP2; rank1 continues to receive the same PLE embedding transfer as before.
- A bounded direct-mapped raw-row cache avoids touching the full table. Distinct row misses are fetched in parallel by a bounded worker pool, then packed into a small mapped host staging batch. The compact typed CUDA gather decodes the same IQ4_NL, Q8_0, BF16, or F16 bytes into the existing BF16 PLE activation format.
- Every O_DIRECT request uses a block-aligned file offset, length, and `posix_memalign` buffer. Rows crossing sector boundaries are read as a covering aligned span; partial final-sector reads are accepted only if they contain the requested row. Open-time or runtime `EINVAL` falls back to buffered reads.
- Direct mode avoids the large up-front PLE memory commitment and substantially lowers startup I/O, at the cost of demand-time random NVMe reads, a host synchronization after row hashing, a bounded cache (plus a small staging buffer), and the cache's slot metadata. Choose resident mode when RAM headroom and startup-time loading are acceptable.

## Benchmark on the aiserver

Use the same model, tokenizer, prompt IDs, decode mode, and GPU placement for resident/direct A/B runs, both 1-GPU and `--tp2` (rank0 owns the PLE). Include at least:

1. cold and warm startup/first-token latency and peak host RSS / pinned memory;
2. prefill tok/s and decode tok/s for short prompts and long-context prompts, with DFlash2 both disabled and enabled where supported;
3. output-token parity against resident mode on deterministic prompts, including a prompt exercising the PLE history/EOS boundary;
4. `iostat -x`/NVMe utilization, CPU worker utilization, cache-size sweeps (64/256/512 MiB), and prefetch-worker sweeps (1/4/8);
5. O_DIRECT and buffered-fallback behavior on the actual NVMe filesystem, followed by the full run on both GPUs without NVLink.

Do not infer throughput benefits from host unit tests; the direct path adds a host-visible synchronization and must be measured with the real storage and prompt workload.
