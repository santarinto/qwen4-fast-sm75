# qwen4-fast-sm75

A fork of [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast), licensed under the [Apache License 2.0](LICENSE). Thanks to **chenwainuo** for the original inference engines, kernels, documentation, and benchmark work. Upstream attribution and the license are retained.

## Models

This fork optimizes the inference engine for **NVIDIA Turing (compute capability sm_75)**: GeForce RTX 20xx, Quadro RTX, and TITAN RTX GPUs — single card first, multi-GPU next.

### Supported now

- **Qwen4-35B-A3B on sm_75 (1× Quadro RTX 6000)** — nospec + linear DFlash2 decoding. Hot-resident packs fit fully in VRAM (UD-IQ2_XS, GSQ-RCO-IQ3_XXS, UD-IQ4_XS; Cyber-Q4_K_M is a different fine-tune, also hot-resident). Heavy packs (UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K) run with UVA RAM offload of cold experts. UD-IQ4_XS is the characterized 24 GiB candidate default ([study](docs/research/SM75-REPACK-IQ4XS.md)); GSQ-RCO-IQ3_XXS remains the ≤16 GiB option.

### Planned

- **2× GPU / NVLink** — heavy quantizations fully resident across two cards (measured 2× llama.cpp reference numbers: [BENCHMARKS-SM75.md](docs/BENCHMARKS-SM75.md)).
- **GLM-5.3-Flash** and **HY4-Flash** — planned sm_75 targets; no sm_75 bring-up in this engine yet (reference numbers in [BENCHMARKS-SM75.md](docs/BENCHMARKS-SM75.md)). **DeepSeek-V4.1-Flash** (UD-IQ1_S/IQ1_M) is likewise reference-only for now: measured with llama.cpp on 2× RTX 6000 (see the benchmarks doc), no sm_75 bring-up yet.

Apart from the explicitly linked Turing measurements below, benchmark figures in the inherited documentation and web dashboard are **upstream results** (Ampere or newer, or Apple Silicon/Metal) and must not be used as sm_75 claims. The original upstream README is preserved in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).

## Measured results — 1× Quadro RTX 6000

All qwen4-fast-sm75 numbers below were measured on a single Quadro RTX 6000 (sm_75). This is bring-up and research evidence, not a release qualification.

| Quant | Baseline before (Strata/llama.cpp, same quant) | Ours before (nospec) | Ours after (DFlash2) |
|---|---:|---:|---:|
| UD-IQ2_XS (12.286 GiB, 1× VRAM) | Prefill 1876.3 · Decode 69.0 (llama.cpp 1×) | Prefill 1081.2 · Decode 100.8 | Prefill 1078.1 · Decode 130.1 (**+89% / 1.89× vs llama.cpp**) |
| GSQ-RCO-IQ3_XXS (14.008 GiB, 1× VRAM) | — TBD | Prefill 1064.1 · Decode 103.1 | Prefill 1058.9 · Decode 199.1 (**+93% / 1.93×**) |
| UD-IQ4_XS (19.170 GiB, 1× VRAM) | Prefill 2211.2 · Decode 72.1 (llama.cpp 1×) | Prefill 1345.8 · Decode 105.6 | Prefill 1338.7 · Decode 138.4 (**+92% / 1.92× vs llama.cpp**) |
| Cyber-Q4_K_M (20.362 GiB, 1× VRAM, fine-tune) | Prefill 2095.2 · Decode 67.5 (llama.cpp 1×) | Prefill 882.1 · Decode 90.4 | Prefill 878.3 · Decode 193.3 (**+186% / 2.86× vs llama.cpp**) |
| UD-Q4_K_XL (23.143 GiB, 1× RAM offload) | Prefill 1408.5 · Decode 53.2 (llama.cpp 1×) | Prefill 595.5 · Decode 61.3 | Prefill 544.7 · Decode 63.6 (**+20% / 1.20× vs llama.cpp**) |
| UD-Q5_K_XL (25.820 GiB, 1× RAM offload) | Prefill 1037.4 · Decode 47.1 (llama.cpp 1×) | Prefill 253.0 · Decode 32.1 | Prefill 246.2 · Decode 40.3 (**−14% / 0.86× vs llama.cpp**) |
| UD-Q6_K (26.883 GiB, 1× RAM offload) | Prefill 902.4 · Decode 42.8 (llama.cpp 1×) | Prefill 213.4 · Decode 28.2 | Prefill 205.9 · Decode 32.2 (**−25% / 0.75× vs llama.cpp**) |
| Uncensored-Q8_0 (fine-tune) | Prefill 461.6 · Decode 33.2 (llama.cpp 1×) | — pack failed | — pack failed |

Prefill/Decode are tok/s means across the 2K and 4K cells (32 generated tokens, INT8 KV; each column's prefill is from its own mode's runs; the speedup in Ours after is DFlash2 decode vs the paired llama.cpp decode where a baseline is shown, and vs our nospec decode where the baseline is still TBD — Uncensored-Q8_0 has a llama.cpp baseline but no measured run of ours). Baseline: llama.cpp on 1× RTX 6000 at the matched protocol where measured ([record](benchmarks/sm75/q4sm38-llamacpp-baseline.json)); the GSQ row remains TBD (no IQ3_XXS llama.cpp cell in the record), and Strata is blocked on this host (see the benchmarks doc). Older cross-engine landscape figures (different quants/contexts/GPU counts) have moved to [docs/BENCHMARKS-SM75.md](docs/BENCHMARKS-SM75.md), together with the full per-context tables, acceptance/residency details, the exact speed protocol, and the quality suites (GSM8K-200, KLD, repeatability, Gate A parity) with links to every JSON record.

## Reference Hardware / Test Bench

- 2× Quadro RTX 6000 (24 GB VRAM each, sm_75); current measured runs use a single Quadro RTX 6000, and multi-GPU is next.
- **System RAM:** upgrading to 256 GB (additional DIMMs on hand, to be installed alongside the NVLink bridge).

## Current work

- Next single-card work follows the ranked experiments in [docs/research/SM75-ARCH-OPPORTUNITIES.md](docs/research/SM75-ARCH-OPPORTUNITIES.md), with the standalone probes in [benchmarks/sm75_arch_probe/](benchmarks/sm75_arch_probe/).
- Preserve the project's speculative parity, accuracy, and memory verification requirements throughout implementation (see [AGENTS.md](AGENTS.md)).

## Documentation

- [sm_75 benchmark records and methodology (full tables, protocol, quality suites)](docs/BENCHMARKS-SM75.md)
- [S0 compile-only build checks and remaining runtime work](docs/SM75_BUILD.md)
- [Turing sm_75 port research and staged plan](docs/REPORT-sm75.md)
- [Turing architecture opportunities audit (ranked experiments + stand protocol)](docs/research/SM75-ARCH-OPPORTUNITIES.md)
- [Q4SM-32: IQ4_XS repack study for sm_75 — recipes, measured fit/speed/quality](docs/research/SM75-REPACK-IQ4XS.md)
- [Turing QSA/PLE and packed S8TC study, incl. the rejected Q5_K lookahead A/B](docs/research/SM75-QSA-PLE-S8TC.md)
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
