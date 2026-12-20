# qwen4-fast-sm75

A fork of [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast), licensed under the [Apache License 2.0](LICENSE). Thanks to **chenwainuo** for the original inference engines, kernels, documentation, and benchmark work. Upstream attribution and the license are retained.

## Models

This fork optimizes the inference engine for **NVIDIA Turing (compute capability sm_75)**: GeForce RTX 20xx, Quadro RTX, and TITAN RTX GPUs — single card first, multi-GPU next.

### Supported now

- **Qwen4-35B-A3B on sm_75 (1× Quadro RTX 6000)** — nospec + linear DFlash2 decoding. Hot-resident packs fit fully in VRAM (UD-IQ2_XS, GSQ-RCO-IQ3_XXS, UD-IQ4_XS; Cyber-Q4_K_M is a different fine-tune, also hot-resident). Heavy packs (UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K) run with UVA RAM offload of cold experts. UD-IQ4_XS is the characterized 24 GiB candidate default; GSQ-RCO-IQ3_XXS remains the ≤16 GiB option.
- **Qwen4-35B-A3B on sm_75 (2× Quadro RTX 6000, NVLink / TP2)** — TP2 nospec + linear DFlash2 decoding. `tools/serve.py` auto-detects 2× sm_75 GPUs and selects TP2 (explicit `--tp2` is also supported), with persistent `--tp2 --serve-stdin` serving, cooperative `SIGUSR1` cancellation, and `--allow-sampling` sampling support. First 2× TP2 results and 2× llama.cpp reference numbers are below and in [BENCHMARKS-SM75.md](docs/BENCHMARKS-SM75.md).

### Experimental

- **GLM-5.3-Flash** — [two-GPU prototype](exp/glm53-sm75/README.md). In the separate [P1 benchmark of standalone `strata-poly`](exp/glm53-sm75/README.md#p1-expert-placement-on-standalone-strata-poly), Profiled Freeze improved decode by **20–22%** over vanilla Freeze at equal GPU slot counts with identical forced continuations. Dynamic was faster on warm repeats. Each Freeze mode reproduced its own predictions, but the two modes disagreed.

### Planned

- **HY4-Flash** — planned sm_75 target; no sm_75 bring-up in this engine yet (reference numbers in [BENCHMARKS-SM75.md](docs/BENCHMARKS-SM75.md)). **DeepSeek-V4.1-Flash** (UD-IQ1_S/IQ1_M) is likewise reference-only for now: measured with llama.cpp on 2× RTX 6000 (see the benchmarks doc), no sm_75 bring-up yet.

Apart from the explicitly linked Turing measurements below, benchmark figures in the inherited documentation and web dashboard are **upstream results** (Ampere or newer, or Apple Silicon/Metal) and must not be used as sm_75 claims. The original upstream README is preserved in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).

## Measured results — 1× Quadro RTX 6000

All qwen4-fast-sm75 numbers below were measured on a single Quadro RTX 6000 (sm_75). This is bring-up and research evidence, not a release qualification.

| Quant | Baseline (Prefill / Decode, tok/s) | Ours nospec (Prefill / Decode) | Ours DFlash2 (Prefill / Decode) |
|---|---:|---:|---:|
| UD-IQ2_XS (12.286 GiB, 1× VRAM) | 1876.3 / 69.0 (llama.cpp 1×) | 1081.2 / 100.8 | 1078.1 / 130.1 (**+89%**) |
| GSQ-RCO-IQ3_XXS (14.008 GiB, 1× VRAM) | — TBD | 1064.1 / 103.1 | 1058.9 / 199.1 (**+93%**) |
| UD-IQ4_XS (19.170 GiB, 1× VRAM; panel protocol) | 1372.5 / 77.1 (llama.cpp 1×, MTP 102.8) | 1819.4 / 111.5 | 1753.1 / 189.9 (**+85%**) |
| Cyber-Q4_K_M (20.362 GiB, 1× VRAM, fine-tune) | 2095.2 / 67.5 (llama.cpp 1×) | 882.1 / 90.4 | 878.3 / 193.3 (**+186%**) |
| UD-Q4_K_XL (23.143 GiB, 1× RAM offload) | 1408.5 / 53.2 (llama.cpp 1×) | 595.5 / 61.3 | 544.7 / 63.6 (**+20%**) |
| UD-Q5_K_XL (25.820 GiB, 1× RAM offload) | 1037.4 / 47.1 (llama.cpp 1×) | 253.0 / 32.1 | 246.2 / 40.3 (**−14%**) |
| UD-Q6_K (26.883 GiB, 1× RAM offload) | 902.4 / 42.8 (llama.cpp 1×) | 213.4 / 28.2 | 205.9 / 32.2 (**−25%**) |
| Uncensored-Q8_0 (fine-tune) | 461.6 / 33.2 (llama.cpp 1×) | — | — |

Prefill/Decode are tok/s means across the 2K and 4K cells (32 generated tokens, INT8 KV; each column's prefill is from its own mode's runs). The percentage in the DFlash2 column is DFlash2 decode vs the paired baseline decode where a baseline is shown, and vs our nospec decode where the baseline is TBD. Baseline: llama.cpp on 1× RTX 6000 at the matched protocol where measured ([record](benchmarks/sm75/q4sm38-llamacpp-baseline.json)). The llama.cpp cells use length-matched synthetic prompts (same prompt lengths, different token ids per engine), so the percentages — especially the DFlash2 ones, which hinge on draft acceptance for the specific prompt — are prompt-dependent estimates, not universal constants. The GSQ row remains TBD (no IQ3_XXS llama.cpp cell in the record), and Strata is blocked on this host (see the benchmarks doc). Uncensored-Q8_0 has only the llama.cpp baseline here; layer-sharded GGUF packing support merged in PR #37, but no measured Qwen4 engine run for that fine-tune is available yet. Older cross-engine landscape figures (different quants/contexts/GPU counts) have moved to [docs/BENCHMARKS-SM75.md](docs/BENCHMARKS-SM75.md), together with the full per-context tables, acceptance/residency details, the exact speed protocol, and the quality suites (GSM8K-200, KLD, repeatability, Gate A parity) with links to every JSON record.

The UD-IQ4_XS row above is the exception: it reports the `panel-engine_rc5-v1` protocol below, not the synthetic-cell protocol of the other rows; its percentage is DFlash2 decode (189.9 tok/s, accept 2.79) vs llama.cpp MTP decode (102.8 tok/s, accept 2.62) on the same panel.

## Measured results — 2× Quadro RTX 6000 (NVLink / TP2)

Baseline cells are the saved 2× llama.cpp / project-maya records at the matched synthetic 2K/4K protocol ([record](benchmarks/sm75/q4sm38-llamacpp-baseline.json)). Ours cells are real 2× NVLink TP2 DFlash2 measurements where available (short3 panel `panel-engine_rc5-v1`: 14 Spec-Bench prompts, 42 measured responses per configuration, `max_new=128`, greedy, INT8 KV, BF16 PLE; saved [Stage B.1.1 record](benchmarks/sm75/q4sm51-tp2-stage-b1-1.json) and [Q8_0 TP2 stile record](benchmarks/sm75/q4sm51-q8-tp2-stile.json)). Baseline and Ours columns use different protocols; do not read them as head-to-head speedup ratios. `TBD` marks rows with no 2× engine measurement yet.

| Model / quant | Baseline (Prefill / Decode, tok/s) | Ours TP2 DFlash2 (Prefill / Decode / E2E, tok/s) |
|---|---:|---:|
| Qwen4 UD-Q4_K_XL (heavy offload) | 2510.2 / 67.6 (llama.cpp 2×) | TBD |
| Qwen4 UD-Q5_K_XL (heavy offload) | 2476.0 / 67.1 (llama.cpp 2×) | TBD |
| Qwen4 UD-Q6_K (heavy offload) | 2486.2 / 66.6 (llama.cpp 2×) | 1191.0 → 1358.3 / 186.3 → 199.9 / 443.0 → 482.6 (`0` → default `gu+dn`) |
| Qwen4 Q8_0 (base pack, PR #36) | — (2× baseline row is the Uncensored-Q8_0 fine-tune) | 1264.7 → 1383.9 / 183.0 → 188.2 / 443.5 → 462.9 (base → `gu+dn`) |
| Qwen4 Uncensored-Q8_0 (fine-tune) | 2403.5 / 65.5 (llama.cpp 2×) | TBD |
| GLM-5.3-Flash-Q2_K_S | 108.8 / 10.7 (llama.cpp 2×) | TBD |
| GLM-5.3-Flash Maya-M-IQ2_S | 387.3 / 25.7 (project-maya 2×) | TBD |
| HY4-Flash-IQ2_S | 463.6 / 35.5 (project-maya 2×) | TBD |
| DeepSeek-V4.1-Flash UD-IQ1_S | 91.8 / 8.9 (llama.cpp 2×) | TBD |
| DeepSeek-V4.1-Flash UD-IQ1_M | 90.1 / 8.5 (llama.cpp 2×) | TBD |

Baseline Prefill/Decode are tok/s means across the 2K and 4K cells (32 generated tokens, llama.cpp `-ctk q8_0 -ctv q8_0`, 1 warm-up + 3 measured runs); HY4-IQ2_S and Maya-M-IQ2_S were measured with project-maya v1.1.85. Ours cells: UD-Q6_K and Q8_0 TP2 numbers are from the short3 panel (`panel-engine_rc5-v1`, 14 prompts × 3 rounds = 42 measured responses, `max_new=128`, greedy, INT8 KV, BF16 PLE, DFlash2). The Q8_0 row is the base `Qwen4-35B-A3B-Q8_0` pack, not the Uncensored-Q8_0 fine-tune; arrows show `Q4SM_TP2_Q8_STILE=0` (base) → `gu+dn` from PR #36: prefill 1264.7 → 1383.9 tok/s (+9.4%), decode 183.0 → 188.2 tok/s (+2.8%), E2E 443.5 → 462.9 tok/s (+4.4%), avg_accept 2.8638 unchanged ([saved record](benchmarks/sm75/q4sm51-q8-tp2-stile.json)). The UD-Q6_K row is PR #40 on the same panel and protocol: arrows show `Q4SM_TP2_Q6_STILE=0` (base) → `gu+dn` — prefill 1191.0 → 1358.3 tok/s (+14.1%), decode 186.3 → 199.9 tok/s (+7.3%), E2E 443.0 → 482.6 tok/s (+8.9%), avg_accept 2.9911 unchanged ([saved record](benchmarks/sm75/q4sm51-q6-tp2-stile.json)); Q6_K stile `gu+dn` is enabled by default on TP2 after the PR #40 follow-up and can be disabled with `Q4SM_TP2_Q6_STILE=0` (`gu` and `gu+dn` remain explicit overrides). The UD-IQ4_XS control (1778.5 / 220.0 / 552.5 prefill / decode / E2E) is from PR #34 Stage B.1.1 on the same short3 panel ([saved record](benchmarks/sm75/q4sm51-tp2-stage-b1-1.json)); `TBD` rows have no 2× engine measurement yet.

## Per-quant panel results (panel-engine_rc5-v1)

Protocol `panel-engine_rc5-v1`: 1× Quadro RTX 6000 24 GB (sm_75), 14 Spec-Bench prompts (7 task types × 2; 33–1202 prompt tokens, 3899 tokens per round), 4 rounds (round 0 warmup + 3 measured), `max_new=128`, greedy `temperature=0`, INT8 KV at context 65536, primary metric **ratio-of-sums** over the 42 measured requests per cell. The [JSON](benchmarks/sm75/panel-engine_rc5-v1.json) stores, per cell, the median of the 14 per-prompt medians (secondary metric), plus all per-cell records. Engines: **qwen4-fast-sm75 `main`** at `ebc0d9b4fbd74a686493a2fc62e443db758a38f1` (nospec and linear DFlash2 `--no-tree`, PLE BF16 zero-copy UVA); **llama.cpp `4e3b93a`** (`4e3b93a467824eeff8a2e254e3c090c5d1762b53`, 1.2.0-dev; no-MTP and `--spec-type draft-mtp`). Same prompts and token-id rounds for both engines.

| Quant | Ours DFlash2 decode, tok/s | Ours nospec decode, tok/s | Ours nospec prefill, tok/s | Ours DFlash2 accept | Ours experts in VRAM, % (nospec / DFlash2) | llama.cpp MTP decode, tok/s | llama.cpp no-MTP decode, tok/s | llama.cpp no-MTP prefill, tok/s | llama.cpp MTP accept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UD-IQ2_XS | 194.3 | 106.1 | 1547.2 | 3.041 | 100.0 / 100.0 | 96.8 | 72.7 | 1082.3 | 2.728 |
| UD-IQ4_XS | 189.9 | 111.5 | 1819.4 | 2.792 | 100.0 / 100.0 | 102.8 | 77.1 | 1372.5 | 2.624 |
| Cyber-Q4_K_M | 160.8 | 93.8 | 1066.8 | 2.955 | 100.0 / 100.0 | — | 74.4 | 1263.4 | — |
| UD-Q4_K_XL | 69.8 | 62.1 | 448.1 | 2.967 | 91.4 / 89.2 | 57.5 | 57.2 | 577.6 | 2.342 |
| UD-Q5_K_XL | 32.5 | 35.0 | 174.6 | 3.079 | 80.6 / 78.6 | 48.5 | 48.5 | 391.7 | 2.359 |
| UD-Q6_K | 30.1 | 29.6 | 153.0 | 2.991 | 76.9 / 75.1 | 46.0 | 47.1 | 332.6 | 2.396 |
| Q8_0 | — | — | — | — | — | 30.8 | 30.2 | 145.4 | 2.337 |

Prefill/Decode values are ratio-of-sums tok/s on this panel; the JSON stores, per cell, the median of the 14 per-prompt medians (secondary metric). The prefill columns show qwen4-fast-sm75 nospec prefill and llama.cpp no-MTP prefill (DFlash2 and MTP prefill are in the JSON). Accept is the mean accepted tokens per verify step reported by each harness (DFlash2 for qwen4-fast-sm75, draft-MTP for llama.cpp). Experts in VRAM are the qwen4-fast-sm75 resident routed experts as a percentage of the total, given for nospec / DFlash2. `Q8_0` is the Uncensored-Q8_0 fine-tune; layer-sharded GGUF packing support merged in PR #37, but no qwen4-fast-sm75 benchmark row for this fine-tune is available yet (the 2× Q8_0 TP2 results above use the base Q8_0 pack). `Cyber-Q4_K_M` has no MTP layers, so llama.cpp MTP is unavailable.

## Reference Hardware / Test Bench

- 2× Quadro RTX 6000 (24 GB VRAM each, sm_75); saved runs include single-card sweeps and 2× NVLink TP2 panel runs.
- **System RAM:** upgrading to 256 GB (additional DIMMs on hand, to be installed alongside the NVLink bridge).

## Current work

- Next single-card work follows the ranked internal experiment list, with the standalone probes in [benchmarks/sm75_arch_probe/](benchmarks/sm75_arch_probe/).
- Preserve the project's speculative parity, accuracy, and memory verification requirements throughout implementation (see [AGENTS.md](AGENTS.md)).

### Opt-in prefix cache (sm_75 serving)

`tools/serve.py` leaves the IQ prefix cache **off by default** (effective `slots=0`; no implicit enable for TP2/DFlash2). To opt in explicitly, use the tested example:

```bash
python3 tools/serve.py --track ud_q6_k --tp2 --mode dflash2 --prefix-cache-slots 4
```

The cache reuses the prefilled prefix across requests in **one growing coding-agent session**, reducing time-to-first-token (TTFT) — not decode time. Requests that miss the cached prefix get no benefit. It does **not** snapshot or share QSA attention KV globally: interleaved independent sessions, divergent branches and cold prompts do not get general prefix-cache hits, and saving checkpoints may add latency on misses. Four slots use about 304 MiB of pinned host RAM for a TP2 pair (about 73 MiB per full-state slot). Delta-prompt IPC remains enabled by default and is independent of this flag. Enable `--prefix-cache-slots` explicitly in the home orchestrator profile later if desired; it is not enabled implicitly by the defaults.

## Documentation

- [sm_75 benchmark records and methodology (full tables, protocol, quality suites)](docs/BENCHMARKS-SM75.md)
- [S0 compile-only build checks and remaining runtime work](docs/SM75_BUILD.md)
- [VRAM fit calculator for .q4iq packs](tools/iq_pack_budget.py)
- [Saved sm_75 run records](benchmarks/sm75/)
- [Archived upstream README](docs/UPSTREAM_README.md)
- [Upstream benchmark methodology and results](docs/BENCHMARKS.md)
- [Historical upstream engineering report](BENCHMARK_REPORT.md)
- [Architecture, build commands, and verification gates](AGENTS.md)
- [Upstream troubleshooting](docs/TROUBLESHOOTING.md)
- [Safety and security](docs/SAFETY.md)

## License

[Apache License 2.0](LICENSE), inherited from upstream. Thank you to chenwainuo and the upstream contributors.
