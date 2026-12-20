# sm_75 PLE direct-I/O mode

Application note for the `sm_75` fork ([README](../README.md)). The default PLE path remains the resident zero-copy UVA load. Direct I/O is an opt-in **Linux-only** path for large PLE GGUF tables that should stay on disk instead of being loaded into host RAM. It has been tested on `sm_75` (Quadro RTX 6000) in single-GPU and TP2 configurations; other hardware/OS combinations are not validated.

## Select a mode

| Option | Default | Values / environment | Notes |
|---|---:|---|---|
| `--ple-io` | `resident` | `resident` or `direct`; env `Q4SM_PLE_IO` | CLI overrides the environment. Invalid values are rejected. |
| `--ple-cache-mb` | `256` | `1..65536` MiB; env `Q4SM_PLE_CACHE_MB` | Direct mode only. Budget includes row bytes, slot metadata and per-slot epoch markers. Out-of-range env values are ignored (default remains). |
| `--ple-prefetch-threads` | `4` | `1..32`; env `Q4SM_PLE_PREFETCH_THREADS` | Direct mode only. Out-of-range env values are ignored (default remains). |

```sh
# Existing/default behavior: load the validated PLE tensor into zero-copy UVA RAM
./qwen4_fast_iq --ple-io resident --ple-gguf /data/Qwen4-35B-A3B-engram-BF16.gguf_file ...

# Opt-in bounded row cache; all other options and model inputs are unchanged
./qwen4_fast_iq --ple-io direct --ple-cache-mb 256 --ple-prefetch-threads 4 \
  --ple-gguf /data/Qwen4-35B-A3B-engram-BF16.gguf_file ...
```

`resident` is the default and is recommended when host RAM is sufficient. `direct` is not supported on Windows; use `resident` there. `direct` runs PLE inference through eager forwards instead of CUDA Graphs on the tested path (resident keeps its existing graph-capture path). The two I/O backends below are **automatic**, not separate user-selectable modes.

## I/O backends and logs

In `direct` mode the reader attempts `O_DIRECT` on the validated GGUF file. If the open fails (for example on filesystems that do not support `O_DIRECT`), or if any later direct read fails, it falls back to buffered `pread` on a descriptor reopened from the same validated inode via `/proc/self/fd` (never from the mutable path) and permanently switches that process to buffered I/O. The validated file identity (`st_dev`/`st_ino`) is bound at startup; keep the GGUF artifact immutable for the process lifetime.

How to see the actual backend from startup logs:

- `PLE BF16 direct-I/O enabled (... 4 prefetch workers, O_DIRECT)` — `O_DIRECT` was selected.
- `PLE BF16 direct-I/O enabled (... 4 prefetch workers, buffered fallback)` — `O_DIRECT` was unavailable at open.
- `[PLE] O_DIRECT unavailable (<reason>); using buffered pread fallback` — open failed and buffered `pread` was selected.
- `[PLE] O_DIRECT read rejected; switched to buffered pread fallback` — runtime switch after a direct read failure.
- `PLE_DIRECT_STATS hits=... misses=... io_bytes=... cache_data_bytes=...` — emitted at clean shutdown when rows were fetched.

The cache is bounded; misses are deduplicated and fetched concurrently by the prefetch worker pool, then decoded into the same BF16 PLE activation format as resident mode.

## Design and trade-offs

- The existing GGUF parser and dictionary bounds checks still run before either mode is selected. The resident implementation is unchanged and remains the compatibility/control path.
- Direct mode binds the reader to the same validated file identity (`st_dev`/`st_ino`) that the loader parsed before closing the validation handle. A replaced pathname is rejected rather than serving rows from another layout.
- In direct mode the GPU computes the usual hash row IDs (including the existing tree/speculation context rules). Only the at-most `batch × 16` row IDs cross back to the host. In TP2, rank 0 is the sole PLE owner and rank 1 receives the same PLE embedding transfer as before. Rank 1 waits for rank 0's completed host row fetch before entering the PLE exchange (host gate), so a slow first fetch does not trip the bounded GPU exchange timeout; fetch errors/cancellation wake both ranks with an error exit.
- A bounded direct-mapped raw-row cache avoids touching the full table. Cache size counts row data, slot metadata and per-slot epoch markers inside `--ple-cache-mb`.
- Every `O_DIRECT` request uses a block-aligned file offset, length, and `posix_memalign` buffer. Rows crossing sector boundaries are read as a covering aligned span; partial final-sector reads are accepted only if they contain the requested row. Fallback buffered reads use the validated inode; if that retry also fails, the batch fails closed without publishing partial rows.
- Direct mode uses eager forwards instead of CUDA graph capture, because the lookup needs a host-visible row-id result and host read before the compact GPU gather. Resident mode retains its existing graph-capture path unchanged. Single-GPU, PP2 and TP2 callers fall back to their eager forward paths in direct mode, including TP2's per-rank T1 step.
- Direct mode avoids the large up-front host-RAM allocation and startup PLE load, at the cost of demand-time random reads, a host synchronization after row hashing, eager per-forward launch overhead, and the bounded cache/staging buffers. Lower **process RSS** does not by itself prove lower total system memory usage: OS page cache and other processes may still occupy RAM. Choose resident mode when host RAM is sufficient and predictable startup is preferred.

## Measured on `sm_75` TP2 (tested SHA `899d2a6`)

Matched test configuration: **2× Quadro RTX 6000 (24 GiB, `sm_75`)** in TP2, **Qwen4 Q8_0** base pack (`qwen4_q8_0.q4iq`), **BF16 PLE GGUF** (`Qwen4-35B-A3B-engram-BF16.gguf_file`, 38.15 GiB, 160,003,584 rows), greedy `--mode nospec`, `--temp 0 --seed 42`, `--kv int8`, `--max-seq 65536`, `--max_new 32`, `--embed-uva`, prefix cache off, fresh process per run, empty in-process row cache. Direct defaults: `256 MiB` cache / `4` workers. Driver 620.73.04, CUDA toolkit 13.5 (nvcc V13.5.37). Resident runs CUDA Graphs; direct runs eager forwards. Startup resident warm is n=2 and cold n=1; request metrics are medians of matched runs (n=3 fresh processes per mode).

| Measurement | Resident (default) | Direct (actual backend) | Notes |
|---|---:|---:|---|
| Peak process RSS | 42,042 MiB | ~3,637 MiB | ~37.5 GiB lower process RSS for direct; not a total-system-memory claim. |
| Startup | 29.9 s warm PLE OS cache; 239.9 s cold PLE OS cache | ~10.3 s (`O_DIRECT`); ~10.5 s (buffered, cold PLE OS cache) | Direct startup does not preload the PLE table. |
| 4K-prompt first-token latency | 3.13 s | 119 s with `O_DIRECT`; 3.22 s with buffered `pread` and warm PLE OS page cache; 115 s with buffered `pread` and cold PLE OS page cache | Cold buffered was established with per-file `posix_fadvise(DONTNEED)` (fincore 0 B resident), not a system-wide cache drop. |

These values are specific to this hardware, model/PLE files, prompt, cache state and build; they are not universal speedup claims or a release qualification. The large `O_DIRECT` gap cannot be attributed solely to disk versus RAM: resident uses CUDA Graphs while direct runs eager. Warm-cache buffered `pread` stayed close to resident on TTFT/prefill, while cold states were dominated by demand I/O. The PLE table's `O_DIRECT` reads bypass the OS page cache; buffered `pread` can benefit when the PLE file is already cached, but that cache is not guaranteed and is outside the process RSS figure.

## Benchmarking checklist

Use the same model, tokenizer, prompt IDs, decode mode, topology and GPU placement for resident/direct A/B runs (single GPU or `--tp2`; rank 0 owns the PLE). Record at least:

1. cold and warm startup/first-token latency and peak process RSS (do not label process RSS as total system memory);
2. prefill tok/s and decode tok/s for short prompts and long-context prompts, with DFlash2 disabled and enabled where supported;
3. output-token parity against resident mode on deterministic prompts, including independent request contexts;
4. `iostat -x`/NVMe utilization, CPU worker utilization, and cache-size/worker sweeps;
5. the actual backend from startup logs (`O_DIRECT` vs buffered fallback) and the OS page-cache state separately from the in-process row cache.

Do not infer throughput benefits from host unit tests, and do not present buffered-pread timings as `O_DIRECT` evidence.
