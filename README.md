# qwen4-fast-sm75

A fork of [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast), licensed under the [Apache License 2.0](LICENSE). Thanks to **chenwainuo** for the original inference engines, kernels, documentation, and benchmark work. Upstream attribution and the license are retained.

## Focus and Target Models

This fork optimizes the inference engine for **NVIDIA Turing (compute capability sm_75)**: GeForce RTX 20xx, Quadro RTX, and TITAN RTX GPUs. The work covers Turing kernels, quantization-recipe selection for 24 GiB cards, and long-context serving on a single card first; multi-GPU support (including NVLink) is the next step after the single-card path.

Priority target models, in order:

1. **Qwen4 (Qwen4-35B-A3B)** — active. We select quantization recipes for sm_75 and publish measured per-quantization sm_75 speeds with saved run records in [benchmarks/sm75/](benchmarks/sm75/), compared against official/upstream figures where the hardware and protocol allow a meaningful contrast.
2. **GLM-5.3-Flash** — planned target for sm_75 optimization. No sm_75 bring-up or measurements yet.
3. **HY4-Flash** — planned target for sm_75 optimization. No sm_75 bring-up or measurements yet.

Apart from the explicitly linked Turing measurements below, benchmark figures in the inherited documentation and web dashboard are **upstream results**. NVIDIA upstream results were obtained on **Ampere or newer architectures**; separate Apple Silicon results use Metal. Those upstream results have not been verified on Turing and must not be used as sm_75 performance or compatibility claims.

The original upstream README, including its feature descriptions, benchmark tables, and setup instructions, is preserved in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md). Promotional media has been removed and relative links adjusted. Those setup instructions describe supported upstream hardware, not the Turing port.

## Progress and Measured sm_75 Results

All qwen4-fast-sm75 numbers below were measured on a single Quadro RTX 6000 (sm_75) and link to their saved run records. (The cross-engine comparison further down also quotes llama.cpp and Strata measurements on 2× RTX 6000 and an external single-GPU post, labelled by source; those are not this fork's saved records.) This is bring-up and research evidence, not a release qualification.

| Stage | Result (record) |
|---|---|
| S1 first end-to-end decode (`4553ca0`, nospec B=1, BF16 KV, temp=0) | **104.2 tok/s** decode, 10-token prompt / 32 output tokens ([record](benchmarks/sm75/s1-first-decode-4553ca0.json)) |
| S1 repeatability suite (`4553ca0`) | 480 output IDs over 5 prompts; 320 reset/fresh-process comparisons, zero mismatches ([record](benchmarks/sm75/s1-nospec-4553ca0.json)) |
| S1 GSM8K-200 baseline (`0c0bf6a`) | **195/200 (97.5 %)**, greedy, thinking off ([record](benchmarks/sm75/s1-review-0c0bf6a.json)) |
| Linear DFlash2 verify on sm_75 (Phase 1) and suffix/hybrid decoding (Phase 2a) | Merged to `main` (PR #13, PR #15). Saved paired runs show nospec vs DFlash2 token equality; full hardware parity and sanitizer checks remain open in the phase guides. No throughput numbers are claimed here because no paired speed record for hybrid is saved under `benchmarks/sm75/` yet. |

Quantization comparison on sm_75 (Q4SM-32, paired greedy runs, BF16 KV at max_seq 4096 unless noted; [pack/fit record](benchmarks/sm75/q4sm32-pack-and-fit.json), [speed record](benchmarks/sm75/q4sm32-speed-paired.json), [GSM8K record](benchmarks/sm75/q4sm32-gsm8k200.json), [KLD record](benchmarks/sm75/q4sm32-kld-pairwise.json)):

| Metric | GSQ-RCO-IQ3_XXS (current) | UD-IQ4_XS (candidate) |
|---|---:|---:|
| `.q4iq` file size | 14.008 GiB | 19.170 GiB |
| Routed experts in VRAM | 11.277 GiB (3.01 bpw) | 16.250 GiB (4.33 bpw) |
| Fit @65536 INT8 KV | 15.15 GiB used, 100 % experts resident | 19.35 GiB used, 100 % experts resident |
| Decode @2116-token prompt (nospec) | 102.7 tok/s | 105.3 tok/s (+2.5 %) |
| Prefill @2116 tokens | 1068 tok/s | 1348 tok/s (+26 %) |
| DFlash2 decode @2116 tokens | 184.4 tok/s | 201.7 tok/s (+9.4 %, avg. accept 2.91 both) |
| GSM8K-200 | 195/200 | 197/200 |

Quality/KLD notes from the same records: pairwise KL(current ‖ candidate) is 0.054 (assistant) / 0.206 (WikiText-2) with candidate perplexity closer to the BF16 reference on both tracks. Against BF16 itself, only the current pack has a saved measurement (mean KLD 0.054 / 0.184 in [benchmarks/quality/kld_vs_bf16.json](benchmarks/quality/kld_vs_bf16.json)); a BF16-reference KLD for UD-IQ4_XS is still pending a BF16-capable stand. Gate A parity (nospec vs DFlash2 token equality) held with 0 mismatches for both packs in the paired runs.

For scale only — different hardware and protocol, not a head-to-head: upstream measured UD-IQ4_XS hybrid decoding on an **RTX 3090 (Ampere sm_86, 24 GB)** at 380.6 tok/s short decode and 5,913 tok/s 4K prefill (64K context, INT8 KV; see [docs/BENCHMARKS.md](docs/BENCHMARKS.md), section 2.1). The sm_75 figures above use single-card nospec/linear-DFlash2 greedy protocols (verify width capped at 8 rows on sm_75), so the two sets describe different operating points.

### Cross-engine Qwen4-35B-A3B comparison on Turing (sm_75)

Different GPU counts, quantizations, context lengths, and protocols — treat this as a landscape summary, not a head-to-head ranking. Prefill contexts are named per row; "short" means a short prompt as reported by the source. Our UD-IQ4_XS rows are this fork's saved records (linked below); the baseline rows are prior/external measurements supplied with their sources and are **not** saved run records in this repository.

**Baseline engine vs qwen4-fast-sm75 (1× Quadro RTX 6000, UD-IQ4_XS)** — our ranges span the saved protocols (nospec decode 105.4–105.8 tok/s @2K–4K, DFlash2 decode 143.0 tok/s @4K INT8 to 201.7 tok/s @2116 BF16, prefill 1,328–1,363 tok/s @2K–4K nospec). Differences are ours ÷ baseline at the labelled operating points.

| Baseline | Metric | Baseline value | qwen4-fast-sm75 value | Difference (ours vs baseline) |
|---|---|---:|---:|---:|
| llama.cpp, 2× RTX 6000 (48 GB), UD-Q4_K_M (35 GB), prior local bench Dec 5 2026 | Prefill | 1,235 tok/s (@32K); 1,101 tok/s (@100K) | 1,328–1,363 tok/s (@4K–2K) | **+8..+10% (1.08×–1.10×)** vs @32K — different context lengths |
| | Decode (nospec) | ~72 tok/s (short); 66.8 tok/s (@32K) | 105.4–105.8 tok/s (@4K–2K) | **+46..+47% (1.46×–1.47×)** vs short; **+58% (1.58×)** vs @32K |
| | Decode (our DFlash2 vs their decode) | ~72 tok/s (short) | 143.0 tok/s (@4K INT8) – 201.7 tok/s (@2116 BF16) | **+99..+180% (1.99×–2.80×)** |
| Strata Balanced, 2× RTX 6000, `--gpu 0,1`, prior local bench Dec 8 2026 | Prefill | — (not measured) | 1,328–1,363 tok/s (@4K–2K) | — |
| | Decode (nospec) | 80 tok/s (short); 58.6 tok/s (@32K) | 105.4–105.8 tok/s (@4K–2K) | **+32% (1.32×)** vs short; **+80..+81% (1.80×–1.81×)** vs @32K |
| | Decode (our DFlash2 vs their decode) | 80 tok/s (short) | 143.0–201.7 tok/s (@4K–@2116 protocols) | **+79..+152% (1.79×–2.52×)** |
| Strata Ultra, 2× RTX 6000, `--gpu 0,1`, prior local bench Dec 8 2026 | Prefill | — (not measured) | 1,328–1,363 tok/s (@4K–2K) | — |
| | Decode (nospec) | 62 tok/s (short); 38 tok/s (@32K) | 105.4–105.8 tok/s (@4K–2K) | **+70..+71% (1.70×–1.71×)** vs short; **+177..+178% (2.77×–2.78×)** vs @32K |
| | Decode (our DFlash2 vs their decode) | 62 tok/s (short) | 143.0–201.7 tok/s (@4K–@2116 protocols) | **+131..+225% (2.31×–3.25×)** |
| External community measurement ([post](https://x.com/amphibians_o/status/2130661656552522126)), 1× RTX 6000, UD-Q4_K_M (36 GB), 99% RAM expert cache, `--prefill 8192` | Prefill | 1,909 tok/s (@8K); 2,170 tok/s (@32K); 2,086 tok/s (@64K); 1,159 tok/s (@--prefill 512) | 1,328–1,363 tok/s (@4K–2K) | **−29..−30% (0.70×–0.71×)** vs @8K; **−37..−39% (0.61×–0.63×)** vs @32K; **+15..+18% (1.15×–1.18×)** vs @--prefill 512 |
| | Decode (nospec) | 99.0 tok/s (short); 96.1 tok/s (@32K) | 105.4–105.8 tok/s (@4K–2K) | **+6..+7% (1.06×–1.07×)** vs short; **+10% (1.10×)** vs @32K |
| | Decode (our DFlash2 vs their decode) | 99.0 tok/s (short) | 143.0–201.7 tok/s (@4K–@2116 protocols) | **+44..+104% (1.44×–2.04×)** |
| project-maya (AJ branch) | Decode | N/A | N/A | N/A — requires AVX-512 for Qwen4 CPU experts; fails to start on a Xeon E5-2690 v4 host |

Our saved records behind the qwen4-fast-sm75 column: [2116-token BF16 paired record](benchmarks/sm75/q4sm32-speed-paired.json), [4K INT8 record](benchmarks/sm75/qsa-ple-s8tc-4k-int8.json), [pack/fit record](benchmarks/sm75/q4sm32-pack-and-fit.json), and the [Q4SM-33 sweep record](benchmarks/sm75/q4sm33-quant-sweep.json) below. Context lengths (ours @2K–4K/@2116 vs baselines @32K and up, except where labelled short), quantizations (ours UD-IQ4_XS vs UD-Q4_K_M / Strata presets), KV formats, and GPU counts (ours 1×24 GB vs 2×48 GB for llama.cpp/Strata) differ per row; the percentages compare only the labelled operating points.

Next step toward a 1-to-1 comparison: measure our engine with UD-IQ4_XS at 32K tokens (INT8 KV, 1× RTX 6000) and llama.cpp with UD-Q4_K_M on 1× RTX 6000, using the same prompt and generated-token budget in both engines.

#### Single-GPU multi-quant sweep on sm_75 (Q4SM-33, INT8 KV)

Fresh unified runs on 1× Quadro RTX 6000 for four hot-resident `.q4iq` packs: synthetic 2048- and 4096-token prompts, 32 generated tokens, INT8 KV at max_seq 65536, chunk 64, forced S8TC, greedy; means of the three post-warm-up rows per cell ([record](benchmarks/sm75/q4sm33-quant-sweep.json)). Prefill columns show the nospec-run aggregates (DFlash2-run prefill rows are in the record). All packs kept 10,240/10,240 experts resident (100 % expert residency) in every cell. DFlash2 acceptance on these synthetic prompts is context-dependent and is shown per cell.

| Pack (`.q4iq` file) | Prefill @2K | Prefill @4K | Decode nospec @2K | Decode nospec @4K | Decode DFlash2 @2K | Decode DFlash2 @4K | DFlash2 vs nospec decode (@2K / @4K) |
|---|---:|---:|---:|---:|---:|---:|---:|
| UD-IQ2_XS (12.286 GiB) | 1091.0 | 1071.3 | 100.9 | 100.7 | 120.4 (accept 1.82) | 139.8 (accept 2.21) | +19% (1.19×) / +39% (1.39×) |
| GSQ-RCO-IQ3_XXS (14.008 GiB) | 1075.4 | 1052.8 | 103.2 | 102.9 | 152.1 (accept 2.38) | 246.1 (accept 3.88) | +47% (1.47×) / +139% (2.39×) |
| UD-IQ4_XS (19.170 GiB) | 1363.4 | 1328.2 | 105.8 | 105.4 | 133.8 (accept 1.94) | 143.0 (accept 2.07) | +26% (1.26×) / +36% (1.36×) |
| Cyber-Q4_K_M (20.362 GiB; different fine-tune) | 889.2 | 875.1 | 90.4 | 90.5 | 213.1 (accept 3.88) | 173.5 (accept 3.10) | +136% (2.36×) / +92% (1.92×) |

Not in this hot-resident sweep: UD-IQ2_M (not included in this sweep; no pack was prepared for these runs) and UD-Q5_K_M (synthetic Q5_K experts estimate 20.625 GiB, only ~95.8 % resident at 4096 INT8 on a 24 GB card). See the record for per-row values and ready VRAM.

#### Single-GPU heavy-quant offload baseline on sm_75 (Q4SM-35, 1× RTX 6000 + UVA RAM offload)

Baseline measurements taken **before** any 2× GPU / NVLink optimization: same protocol as the Q4SM-33 sweep (synthetic 2048/4096-token prompts, 32 generated tokens, INT8 KV at max_seq 65536, chunk 64, forced S8TC, greedy; means of three post-warm-up rows; prefill columns show nospec-run aggregates), but for heavy quantizations whose experts no longer fit entirely in VRAM — the cold experts are offloaded to UVA RAM ([record](benchmarks/sm75/q4sm35-heavy-quant-offload.json)).

| Pack (`.q4iq` file) | Expert residency (nospec) | Prefill @2K | Prefill @4K | Decode nospec @2K | Decode nospec @4K | Decode DFlash2 @2K | Decode DFlash2 @4K | DFlash2 vs nospec (@2K / @4K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UD-Q4_K_XL (23.143 GiB) | 91.7 % | 600.6 | 590.4 | 61.6 | 61.0 | 58.9 (accept 2.07) | 68.3 (accept 2.38) | −4% (0.96×) / +12% (1.12×) |
| UD-Q5_K_XL (25.820 GiB) | 80.8 % | 253.2 | 252.7 | 31.5 | 32.7 | 50.8 (accept 3.44) | 29.7 (accept 2.07) | +61% (1.61×) / −9% (0.91×) |
| UD-Q6_K (26.883 GiB) | 77.2 % | 215.4 | 211.4 | 28.1 | 28.3 | 28.6 (accept 2.38) | 35.8 (accept 2.58) | +2% (1.02×) / +27% (1.27×) |
| Uncensored-Q8_0 (fine-tune) | — | — | — | — | — | — | — | Not measured: pack failed (see record) |

The residency cliff is the baseline to beat with 2× GPU / NVLink: once roughly a fifth of the experts spill to UVA RAM, prefill falls ~2.4× (UD-Q5_K_XL) to ~2.8× (UD-Q6_K) vs UD-Q4_K_XL and decode roughly halves. Uncensored-Q8_0 is a different fine-tune; its GGUF is split by layers across two shards, which the single-file packer cannot consume (`KeyError` on a blk.18 tensor, rc=1 in the record), so it has no measured row here.

## Reference Hardware / Test Bench

- 2× Quadro RTX 6000 (24 GB VRAM each, sm_75); current measured runs use a single Quadro RTX 6000, and multi-GPU is next.
- **System RAM:** upgrading to 256 GB (additional DIMMs on hand, to be installed alongside the NVLink bridge).

## Current work

- Qwen4 on sm_75: UD-IQ4_XS is characterized (fit, speed, quality) as the 24 GiB candidate default in [docs/research/SM75-REPACK-IQ4XS.md](docs/research/SM75-REPACK-IQ4XS.md); the GSQ-IQ3 mixed pack remains the regression baseline and the ≤16 GiB option.
- Next single-card work follows the ranked experiments in [docs/research/SM75-ARCH-OPPORTUNITIES.md](docs/research/SM75-ARCH-OPPORTUNITIES.md), with the standalone probes in [benchmarks/sm75_arch_probe/](benchmarks/sm75_arch_probe/).
- GLM-5.3-Flash and HY4-Flash sm_75 bring-up (planned targets above).
- Preserve the project's speculative parity, accuracy, and memory verification requirements throughout implementation (see [AGENTS.md](AGENTS.md)).
- Evaluate multi-GPU options separately after establishing a viable Turing path.

## Documentation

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
