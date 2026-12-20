# qwen4-fast-sm75

A fork of [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast) (Apache-2.0), optimized for **NVIDIA Turing `sm_75`** inference: GeForce RTX 20xx, Quadro RTX and TITAN RTX. The verified target is **Qwen4-35B-A3B** on 1× or 2× Quadro RTX 6000 (24 GiB). Upstream attribution and license are retained.

## Quick choice

Topology, decoding and PLE loading are **independent settings**:

- **Topology:** single GPU (default), two-GPU tensor parallel (`--tp2`), or the experimental two-GPU pipeline prototype (`--pp2`, `--ids-file` only).
- **Decoding:** `--mode nospec` (baseline), `--mode dflash2` with `--dflash` (DFlash2 speculative decoding), or the experimental single-GPU `--mode hybrid` path.
- **PLE loading:** `--ple-io resident` (default; recommended when host RAM is sufficient) or Linux-only `--ple-io direct` (opt-in; lower process RSS, demand reads, no CUDA Graphs on the tested path).

| Goal | Topology | Decoding | PLE | Notes |
|---|---|---|---|---|
| One GPU, baseline/accuracy | no topology flag | `--mode nospec` | `resident` (default) | One visible GPU; no drafter needed. |
| One GPU, speculative speed | no topology flag | `--mode dflash2 --dflash FILE` | `resident` | Needs drafter; speculative speed depends on prompt acceptance. |
| Two GPUs, tensor parallel | `--tp2` | `--mode nospec` or `--mode dflash2 --dflash FILE` | `resident` | 2 visible `sm_75` GPUs, `--kv int8`, `--max-seq 65536`. `tools/serve.py` can auto-select TP2 on 2× `sm_75`. |
| Two GPUs, pipeline prototype | `--pp2` | `--mode nospec` or `--mode dflash2 --dflash FILE` | `resident` | Experimental; `--ids-file` only, greedy `--temp 0`, `--embed-uva`, `--kv int8`, `--max-seq 65536`. |
| Host RAM is tight (Linux) | any supported topology above | any supported decoding above | `--ple-io direct` | Opt-in bounded row cache; uses eager forwards (no CUDA Graphs on tested path). See trade-offs below. |

### GPU topology

- **Single GPU (default):** omit `--tp2` and `--pp2`. Best for one-card machines and single-GPU sm_75 bring-up. Models that do not fit in 24 GiB VRAM can use UVA host-memory offload (see [docs/BENCHMARKS-SM75.md](docs/BENCHMARKS-SM75.md)); runtime support is focused on `sm_75`.
- **TP2 — tensor parallel (`--tp2`):** shards one model across 2 visible `sm_75` GPUs. Requires `--kv int8`, `--max-seq 65536`, two visible CUDA devices and resolvable GPU NUMA nodes. Supports `--serve-stdin` (persistent serving, cancellation and sampling) as well as `--ids-file`. `--tp2` and `--pp2` are mutually exclusive. `tools/serve.py --tp2` requires exactly 2 visible `sm_75` GPUs; with `--track auto` on 2× `sm_75` it auto-selects TP2 when a supported IQ pack is present, preferring `ud_q6_k` → `q8_0` → `ud_iq4_xs` → `iq3_xxs` when compatible (and `--track ud_q6_k`/`q8_0` require TP2). On TP2, `--mode hybrid` is rejected by the engine CLI and normalized to `dflash2` by `tools/serve.py`. TP2 tuning env vars: `Q4SM_TP2_Q6_STILE` defaults to `gu+dn` on TP2 (`0|gu|gu+dn` overrides); `Q4SM_TP2_Q8_STILE` is opt-in (`0|gu|gu+dn`); see [docs/SM75_Q6K_STILE_SPEC.md](docs/SM75_Q6K_STILE_SPEC.md).
- **PP2 — pipeline prototype (`--pp2`):** experimental two-stage (20+20 layers) sm_75 prototype behind `--pp2`; `--pp2-overlap` requires `--pp2`. Requires 2 visible `sm_75` GPUs, `--embed-uva`, `--kv int8`, `--max-seq 65536`, `--ids-file`, greedy `--temp 0`, no `--serve-stdin`, no sampling, no `--cvec`, and no profiling/logits dumps. `--mode hybrid` is unsupported. Prefer single GPU or TP2 for production-like use.

### Experimental

- **GLM-5.3-Flash** — [two-GPU prototype](exp/glm53-sm75/README.md). In the separate [P1 benchmark of standalone `strata-poly`](exp/glm53-sm75/README.md#p1-expert-placement-on-standalone-strata-poly), Profiled Freeze improved decode by **20–22%** over vanilla Freeze at equal GPU slot counts with identical forced continuations. Dynamic was faster on warm repeats. Each Freeze mode reproduced its own predictions, but the two modes disagreed.

### Decoding modes

- **`--mode nospec`:** autoregressive baseline without a drafter. On `sm_75` the raw engine requires `--mode nospec` explicitly unless `--serve-stdin` is used and `--mode` is omitted (then default is `nospec`). Without `--serve-stdin`, an omitted `--mode` becomes `both`, which `sm_75` rejects. `tools/serve.py` has its own default `--mode hybrid`, but normalizes it to `dflash2` under `--tp2`. Works with single GPU, TP2 and PP2. Use for determinism/accuracy comparisons and when speculative acceptance is low.
- **`--mode dflash2 --dflash <drafter.q4iq>`:** DFlash2 speculative decoding; requires the drafter pack. Works with single GPU, TP2 and PP2 (`--serve-stdin` supported on single GPU/TP2; PP2 uses `--ids-file`). On `sm_75`, verify width is capped at 8 rows and TreeSpec is disabled; saved sm_75 panel records use `--no-tree`. Trade-off: drafter memory and acceptance that is prompt-dependent, so it is not guaranteed faster on every prompt. TP2/PP2 reject `--dflash` when `--mode nospec` is selected.
- **`--mode hybrid --dflash <drafter.q4iq>`:** accepted by the single-GPU `sm_75` engine CLI (requires `--dflash`) and by `tools/serve.py`; uses DFlash2 plus suffix/prompt lookup with TreeSpec disabled. **Experimental on `sm_75`:** no saved sm_75 throughput record for hybrid, and TP2/PP2 reject it. Prefer explicit `nospec` or `dflash2` until validated for the workload.
- **TreeSpec / adaptive tree verify:** **not supported on `sm_75`**. The engine forces `use_tree = false` on `sm_75`; `--df-conf > 0` and `--profile-step` are rejected; `--tree-*`/`--suffix-n` flags do not enable TreeSpec support on `sm_75`. Do not select `--mode hybrid` expecting TreeSpec on Turing.
- **`--mode both` / `hybrid-both`:** inherited upstream comparison modes; **rejected on `sm_75`**. Use explicit `nospec`/`dflash2` runs instead.

### PLE loading (`--ple-io`)

PLE is the model's large embedding table (`Qwen4-35B-A3B-engram-*.gguf`), independent of topology and decoding.

- **`--ple-io resident` (default):** loads/validates the full PLE table into zero-copy UVA host RAM at startup. Recommended whenever host RAM is sufficient. Keeps the existing CUDA Graph capture path and avoids per-token demand I/O. Cost: the full PLE table stays in host RAM (38.15 GiB for the tested BF16 file; exact size varies by quant).
- **`--ple-io direct` (opt-in, Linux only):** keeps the PLE table on disk and fetches only requested rows through a bounded direct-mapped row cache. Flags: `--ple-cache-mb` default `256` (range 1–65536) and `--ple-prefetch-threads` default `4` (range 1–32); the cache budget includes row data plus slot metadata/epoch markers. Environment overrides: `Q4SM_PLE_IO=resident|direct`, `Q4SM_PLE_CACHE_MB`, and `Q4SM_PLE_PREFETCH_THREADS`; explicit CLI flags override environment values. Direct mode runs PLE inference with **eager forwards rather than CUDA Graphs** on the tested path. In TP2, rank 0 owns the PLE reader and rank 1 waits for rank 0's completed row fetch before the PLE exchange; direct is not supported on Windows (use the default resident path).
- **I/O backend is automatic, not a CLI mode.** `direct` first opens the validated GGUF with `O_DIRECT`; if that open or a later direct read fails, it falls back to buffered `pread` on the same validated inode (and permanently switches to buffered for that process). Startup logs end with `O_DIRECT` or `buffered fallback` (for example `PLE BF16 direct-I/O enabled (... 4 prefetch workers, O_DIRECT)` / `, buffered fallback`), and an unavailable backend logs `[PLE] O_DIRECT unavailable (...)`; a runtime switch logs `[PLE] O_DIRECT read rejected; switched to buffered pread fallback`. Clean shutdown prints `PLE_DIRECT_STATS` when rows were fetched. The PLE file must remain the same validated file for the process lifetime.
- **Memory/performance caveat:** direct lowers **peak process RSS** (about 37.5 GiB lower for the tested BF16 PLE table), not necessarily total system memory; OS page cache can still consume RAM, and cold I/O can be much slower. See measured trade-offs below and details in [docs/SM75_PLE_DIRECT_IO.md](docs/SM75_PLE_DIRECT_IO.md).

## Verified command examples

```bash
# Single GPU, resident PLE, nospec (explicit --mode is required on sm_75 without --serve-stdin)
CUDA_VISIBLE_DEVICES=0 ./qwen4_fast_iq \
  --model /path/qwen4_ud_iq4xs.q4iq \
  --ple-gguf /path/Qwen4-35B-A3B-engram-BF16.gguf_file \
  --embed-uva --kv int8 --max-seq 65536 --mode nospec \
  --stop-ids -1 --max-new 32 --ids 9707,1879

# 2x sm_75 TP2, resident PLE, DFlash2
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 ./qwen4_fast_iq \
  --model /path/qwen4_q8_0.q4iq \
  --ple-gguf /path/Qwen4-35B-A3B-engram-BF16.gguf_file \
  --dflash /path/dflash2_q4.q4iq \
  --tp2 --mode dflash2 --kv int8 --max-seq 65536 --embed-uva \
  --serve-stdin

# Opt-in direct PLE loading (Linux; add to the topology/decoding command above)
./qwen4_fast_iq ... --ple-io direct --ple-cache-mb 256 --ple-prefetch-threads 4

# HTTP server (TP2 auto-detected on 2x sm_75 when compatible; --mode defaults to hybrid and is normalized to dflash2 for TP2)
python3 tools/serve.py --track ud_q6_k --tp2 --mode dflash2 --prefix-cache-slots 4
```

Prefix cache is off by default (`--prefix-cache-slots 0`) and is opt-in for repeated coding-agent sessions; see [docs/PREFIX_CACHE_SM75.md](docs/PREFIX_CACHE_SM75.md). `tools/serve.py` does not expose `--ple-io`; pass `Q4SM_PLE_IO=direct` in its environment (and `Q4SM_PLE_CACHE_MB`/`Q4SM_PLE_PREFETCH_THREADS` if desired) or use `--engine-cmd`.

## Measured evidence

- **Matched TP2 PLE result (tested SHA `899d2a6`):** 2× Quadro RTX 6000 (24 GiB, `sm_75`), Qwen4 Q8_0 base pack + BF16 PLE GGUF (`38.15 GiB`, 160,003,584 rows), TP2, greedy `--mode nospec`, INT8 KV, `--max-seq 65536`, `max_new=32`, `--embed-uva`; direct defaults `256 MiB` cache / `4` workers; fresh process per run, prefix cache off. **Peak process RSS:** 42,042 MiB resident vs ~3,637 MiB direct (**~37.5 GiB lower process RSS**, not total system memory). **4K first-token latency:** `3.13 s` resident vs `119 s` O_DIRECT; buffered `pread` was `3.22 s` with warm OS page cache vs `115 s` with cold PLE page cache (per-file eviction, no system-wide cache drop). Resident uses CUDA Graphs; direct runs eager, so the gap is not solely storage. These are hardware/workload/cache-state-specific measurements, not universal throughput claims; see [docs/SM75_PLE_DIRECT_IO.md](docs/SM75_PLE_DIRECT_IO.md).
- **Broader sm_75 benchmarks:** single-GPU quant sweeps, 2× TP2 panel runs, llama.cpp baselines, quality suites and saved JSON records are in [docs/BENCHMARKS-SM75.md](docs/BENCHMARKS-SM75.md) and [benchmarks/sm75/README.md](benchmarks/sm75/README.md). Figures inherited from upstream docs/web are not sm_75 measurements.
- **Status:** Qwen4-35B-A3B on `sm_75` (single GPU and 2× TP2) is the supported target. GLM-5.3-Flash has an isolated prototype under [exp/glm53-sm75](exp/glm53-sm75/README.md) (not part of the main engine); HY4-Flash and DeepSeek-V4.1-Flash are reference/planned only on `sm_75` and have no sm_75 engine bring-up here.

## Documentation

- [PLE direct-I/O details and measured trade-offs](docs/SM75_PLE_DIRECT_IO.md)
- [sm_75 benchmark records and methodology](docs/BENCHMARKS-SM75.md)
- [Saved sm_75 records](benchmarks/sm75/README.md)
- [sm_75 build checks and remaining validation work](docs/SM75_BUILD.md)
- [IQ prefix cache (sm_75 serving)](docs/PREFIX_CACHE_SM75.md)
- [TP2 Q6_K stile specification](docs/SM75_Q6K_STILE_SPEC.md)
- [VRAM fit calculator for `.q4iq` packs](tools/iq_pack_budget.py)
- [Upstream README](docs/UPSTREAM_README.md), [upstream benchmarks](docs/BENCHMARKS.md), [historical engineering report](BENCHMARK_REPORT.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md), [safety and security](docs/SAFETY.md)

## License

Apache License 2.0, inherited from upstream. Thanks to chenwainuo and the upstream contributors for the original engines, kernels, documentation and benchmark work.
