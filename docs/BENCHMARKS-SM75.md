# sm_75 benchmark records and methodology

Full speed and quality records behind the compact summary in [README.md](../README.md). Hardware for the saved runs below is a single **Quadro RTX 6000 (sm_75, 23040 MiB)** unless a row says otherwise. Every measured number here links to a saved JSON record in [benchmarks/sm75/](../benchmarks/sm75/); figures without a record are labelled as supplied prior/external summaries.

## Speed protocol (Q4SM-33 / Q4SM-35 sweeps)

Identical protocol for the hot-resident sweep (Q4SM-33) and the heavy-quant offload sweep (Q4SM-35):

- Greedy (`temp=0`), INT8 KV at `max_seq 65536`, 32 generated tokens, `--stop-ids -1`, `--embed-uva`, matmul mode `s8tc`, prefill chunk 64.
- Synthetic prompts of 2048 and 4096 tokens (`id[i] = 198 + 31*i % 8192`); one warm-up plus three measured requests per cell; reported rates are means of the three post-warm-up rows. Prefill columns show nospec-run aggregates (DFlash2-run prefill rows are in the records).
- Modes: `nospec` and linear DFlash2 (`--no-tree`) with the same drafter pack (`dflash2_q4.q4iq`, RadixArk/Qwen4-35B-A3B-Dflash2, sha256 `315ed661c82d1be9ca05885bb631689ac075f2e732137939a26d355168d4d208`).
- Engine built for sm_75 with CUDA 12.8.1, driver 620.73.04; STACK/LOCAL=0 across 693 entries, zero ptxas spills. Power limit 250 W, clocks unlocked (sampled 1275–1620 MHz under load). These are historical Q4SM-33/35 sweep records; the fork's current single toolchain is CUDA 13.5.1.
- Q4SM-33 engine commit: `d9cc1ed856c099d61021d447bec24556a8b440e2`. Q4SM-35 engine commit: `61e86ec82ccd046cbb833f1eba08a3c255575895`.
- DFlash2 acceptance (`avg_accept`) on these synthetic prompts is context-dependent; compare it within a cell, not across contexts.

Earlier records used different protocols and are labelled as such where they appear: Q4SM-32 paired runs used BF16 KV at `max_seq 4096` with board prompts plus a synthetic 2116-token prompt; the 4K INT8 receipt used the same 4096-token synthetic prompt family at `max_seq 65536`.

## Hot-resident multi-quant sweep (Q4SM-33, INT8 KV)

Fresh unified runs on 1× Quadro RTX 6000 for four hot-resident `.q4iq` packs ([record](../benchmarks/sm75/q4sm33-quant-sweep.json)). All packs kept 10,240/10,240 experts resident (100 % expert residency) in every cell.

| Pack (`.q4iq` file) | Prefill @2K | Prefill @4K | Decode nospec @2K | Decode nospec @4K | Decode DFlash2 @2K | Decode DFlash2 @4K | DFlash2 vs nospec decode (@2K / @4K) |
|---|---:|---:|---:|---:|---:|---:|---:|
| UD-IQ2_XS (12.286 GiB) | 1091.0 | 1071.3 | 100.9 | 100.7 | 120.4 (accept 1.82) | 139.8 (accept 2.21) | +19% (1.19×) / +39% (1.39×) |
| GSQ-RCO-IQ3_XXS (14.008 GiB) | 1075.4 | 1052.8 | 103.2 | 102.9 | 152.1 (accept 2.38) | 246.1 (accept 3.88) | +47% (1.47×) / +139% (2.39×) |
| UD-IQ4_XS (19.170 GiB) | 1363.4 | 1328.2 | 105.8 | 105.4 | 133.8 (accept 1.94) | 143.0 (accept 2.07) | +26% (1.26×) / +36% (1.36×) |
| Cyber-Q4_K_M (20.362 GiB; different fine-tune) | 889.2 | 875.1 | 90.4 | 90.5 | 213.1 (accept 3.88) | 173.5 (accept 3.10) | +136% (2.36×) / +92% (1.92×) |

Not in this hot-resident sweep: UD-IQ2_M (not included in this sweep; no pack was prepared for these runs) and UD-Q5_K_M (synthetic Q5_K experts estimate 20.625 GiB, only ~95.8 % resident at 4096 INT8 on a 24 GB card). See the record for per-row values and ready VRAM.

## Heavy-quant offload baseline (Q4SM-35, 1× RTX 6000 + UVA RAM offload)

Baseline measurements taken **before** any 2× GPU / NVLink optimization, same protocol as above, but for heavy quantizations whose experts no longer fit entirely in VRAM — the cold experts are offloaded to UVA RAM ([record](../benchmarks/sm75/q4sm35-heavy-quant-offload.json)).

| Pack (`.q4iq` file) | Expert residency (nospec) | Prefill @2K | Prefill @4K | Decode nospec @2K | Decode nospec @4K | Decode DFlash2 @2K | Decode DFlash2 @4K | DFlash2 vs nospec (@2K / @4K) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UD-Q4_K_XL (23.143 GiB) | 91.7 % | 600.6 | 590.4 | 61.6 | 61.0 | 58.9 (accept 2.07) | 68.3 (accept 2.38) | −4% (0.96×) / +12% (1.12×) |
| UD-Q5_K_XL (25.820 GiB) | 80.8 % | 253.2 | 252.7 | 31.5 | 32.7 | 50.8 (accept 3.44) | 29.7 (accept 2.07) | +61% (1.61×) / −9% (0.91×) |
| UD-Q6_K (26.883 GiB) | 77.2 % | 215.4 | 211.4 | 28.1 | 28.3 | 28.6 (accept 2.38) | 35.8 (accept 2.58) | +2% (1.02×) / +27% (1.27×) |
| Uncensored-Q8_0 (fine-tune) | — | — | — | — | — | — | — | Not measured: pack failed (see record) |

The residency cliff is the baseline to beat with 2× GPU / NVLink: once roughly a fifth of the experts spill to UVA RAM, prefill falls ~2.4× (UD-Q5_K_XL) to ~2.8× (UD-Q6_K) vs UD-Q4_K_XL and decode roughly halves. Uncensored-Q8_0 is a different fine-tune; its GGUF is split by layers across two shards, which the single-file packer cannot consume (`KeyError` on a blk.18 tensor, rc=1 in the record), so it has no measured row here. In DFlash2 cells the expert residency is 1.2–1.4 percentage points lower than the nospec values above (90.3 % / 79.6 % / 76.0 %); per-cell residency and ready VRAM are in the record.

## llama.cpp baseline at the matched protocol (Q4SM-38)

llama.cpp 1.1.1-dev commit `4066b9d` via llama-server + `/completion` (`cache_prompt=false`, `-c 65536`, `-ctk q8_0 -ctv q8_0`, `-fa on`, `-fitt 1024` on one GPU / `1024,1024` on two, `--numa distribute`, single sequence), greedy, 32 generated tokens, 1 warm-up + 3 measured runs; cells below are means of the three measured runs ([record](../benchmarks/sm75/q4sm38-llamacpp-baseline.json)). Prompt token ids differ by engine (llama-server generates its own synthetic prompts; our engine uses generated ids), so compare by prompt length, not prompt text. Our engine's numbers at the same contexts are in the Q4SM-33/Q4SM-35 sections above.

1× Quadro RTX 6000 (tok/s):

| Quant | Prefill @2K | Prefill @4K | Decode @2K | Decode @4K |
|---|---:|---:|---:|---:|
| UD-IQ2_XS | 1852.3 | 1900.3 | 69.6 | 68.4 |
| UD-IQ4_XS | 2172.9 | 2249.4 | 72.8 | 71.5 |
| Cyber-Q4_K_M | 2037.9 | 2152.6 | 67.8 | 67.3 |
| UD-Q4_K_XL | 1367.4 | 1449.6 | 53.2 | 53.2 |
| UD-Q5_K_XL | 1010.3 | 1064.5 | 47.3 | 46.8 |
| UD-Q6_K | 876.5 | 928.3 | 43.0 | 42.6 |
| Uncensored-Q8_0 | 440.9 | 482.3 | 33.4 | 33.0 |
| GLM-5.3-Flash-Q2_K_S | 58.1 | 92.1 | 8.1 | 8.2 |

2× Quadro RTX 6000 (tok/s):

| Quant | Prefill @2K | Prefill @4K | Decode @2K | Decode @4K |
|---|---:|---:|---:|---:|
| UD-Q4_K_XL | 2356.4 | 2663.9 | 68.4 | 66.9 |
| UD-Q5_K_XL | 2305.9 | 2646.1 | 67.2 | 67.1 |
| UD-Q6_K | 2335.1 | 2637.2 | 67.2 | 66.1 |
| Uncensored-Q8_0 | 2218.0 | 2589.0 | 65.6 | 65.5 |
| GLM-5.3-Flash-Q2_K_S | 100.0 | 117.7 | 10.7 | 10.7 |
| DeepSeek-V4.1-Flash-UD-IQ1_S | 89.7 | 93.9 | 8.9 | 8.9 |
| DeepSeek-V4.1-Flash-UD-IQ1_M | 87.2 | 92.9 | 8.2 | 8.7 |
| HY4-IQ2_S (project-maya) | 389.1 | 538.1 | 35.3 | 35.8 |
| Maya-M-IQ2_S (project-maya) | 353.1 | 421.6 | 23.9 | 27.6 |

The HY4 and Maya-M rows were measured with project-maya v1.1.85 (TTFT-based prefill) on 2× RTX 6000; all other rows in both tables are llama.cpp. GLM-5.3-Flash-Q2_K_S 1× prefill @2K runs were widely spread (13.8 / 80.1 / 80.4 tok/s); the 1× table shows their recorded mean (58.1 tok/s), with per-run rows in the record.

Skipped / blocked cells (from the same record):

- DeepSeek-V4.1-Flash Maya pack: **blocked** — no DeepSeek Maya pack on disk (only fixtures and vLLM profiles); the Maya-XS-v2-IQ1_S GGUF is present but llama.cpp does not load it. The official UD-IQ1_S/UD-IQ1_M GGUF sets were measured with llama.cpp on 2× instead (rows above).
- Strata Balanced / Ultra (1×): **blocked** — a pack without `native_experts.txt` is read as canonical Q2_0, whose CPU kernel requires AVX-512; the Xeon E5-2690 v4 provides AVX2 only.
- GLM-5.3-Flash Maya-M (Strata): **blocked** — `native_experts.txt` is present, but the engine refused to run: "native experts: expert geometry is not whole blocks".

## Quantization comparison Q4SM-32 (@2116, BF16 KV)

Paired greedy runs, BF16 KV at max_seq 4096 unless noted ([pack/fit record](../benchmarks/sm75/q4sm32-pack-and-fit.json), [speed record](../benchmarks/sm75/q4sm32-speed-paired.json), [GSM8K record](../benchmarks/sm75/q4sm32-gsm8k200.json), [KLD record](../benchmarks/sm75/q4sm32-kld-pairwise.json)):

| Metric | GSQ-RCO-IQ3_XXS (current) | UD-IQ4_XS (candidate) |
|---|---:|---:|
| `.q4iq` file size | 14.008 GiB | 19.170 GiB |
| Routed experts in VRAM | 11.277 GiB (3.01 bpw) | 16.250 GiB (4.33 bpw) |
| Fit @65536 INT8 KV | 15.15 GiB used, 100 % experts resident | 19.35 GiB used, 100 % experts resident |
| Decode @2116-token prompt (nospec) | 102.7 tok/s | 105.3 tok/s (+2.5 %) |
| Prefill @2116 tokens | 1068 tok/s | 1348 tok/s (+26 %) |
| DFlash2 decode @2116 tokens | 184.4 tok/s | 201.7 tok/s (+9.4 %, avg. accept 2.91 both) |
| GSM8K-200 | 195/200 | 197/200 |

For scale only — different hardware and protocol, not a head-to-head: upstream measured UD-IQ4_XS hybrid decoding on an **RTX 3090 (Ampere sm_86, 24 GB)** at 380.6 tok/s short decode and 5,913 tok/s 4K prefill (64K context, INT8 KV; see [BENCHMARKS.md](BENCHMARKS.md), section 2.1). The sm_75 figures above use single-card nospec/linear-DFlash2 greedy protocols (verify width capped at 8 rows on sm_75), so the two sets describe different operating points.

## Earlier bring-up records (S1)

| Stage | Result (record) |
|---|---|
| S1 first end-to-end decode (`4553ca0`, nospec B=1, BF16 KV, temp=0) | **104.2 tok/s** decode, 10-token prompt / 32 output tokens ([record](../benchmarks/sm75/s1-first-decode-4553ca0.json)) |
| S1 repeatability suite (`4553ca0`) | 480 output IDs over 5 prompts; 320 reset/fresh-process comparisons, zero mismatches ([record](../benchmarks/sm75/s1-nospec-4553ca0.json)) |
| S1 GSM8K-200 baseline (`0c0bf6a`) | **195/200 (97.5 %)**, greedy, thinking off ([record](../benchmarks/sm75/s1-review-0c0bf6a.json)) |
| Linear DFlash2 verify on sm_75 (Phase 1) and suffix/hybrid decoding (Phase 2a) | Merged to `main` (PR #13, PR #15). Saved paired runs show nospec vs DFlash2 token equality; full hardware parity and sanitizer checks remain open in the phase guides. No throughput numbers are claimed here because no paired speed record for hybrid is saved under `benchmarks/sm75/` yet. |

## Quality suites

- **GSM8K-200** (greedy, thinking off): GSQ-RCO-IQ3_XXS **195/200** ([S1 baseline](../benchmarks/sm75/s1-review-0c0bf6a.json)); UD-IQ4_XS **197/200** vs GSQ 195/200 in the paired Q4SM-32 runs ([record](../benchmarks/sm75/q4sm32-gsm8k200.json)).
- **KLD / perplexity (dual-track)**: pairwise KL(current ‖ candidate) is 0.054 (assistant) / 0.206 (WikiText-2) with candidate perplexity closer to the BF16 reference on both tracks ([record](../benchmarks/sm75/q4sm32-kld-pairwise.json)). Against BF16 itself, only the current pack has a saved measurement (mean KLD 0.054 / 0.184 in [kld_vs_bf16.json](../benchmarks/quality/kld_vs_bf16.json)); a BF16-reference KLD for UD-IQ4_XS is still pending a BF16-capable stand.
- **Repeatability suite**: 480 output IDs over 5 prompts; 320 reset/fresh-process comparisons, zero mismatches ([record](../benchmarks/sm75/s1-nospec-4553ca0.json)).
- **Gate A parity**: nospec vs DFlash2 token equality held with 0 mismatches for both packs in the Q4SM-32 paired runs (`gate_a_token_equality` in [q4sm32-speed-paired.json](../benchmarks/sm75/q4sm32-speed-paired.json)); the strict 0-diff speculative parity gate applies to every engine change (see [AGENTS.md](../AGENTS.md)).

## Cross-engine landscape (previous comparison, different protocols)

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

Our saved records behind the qwen4-fast-sm75 column: [2116-token BF16 paired record](../benchmarks/sm75/q4sm32-speed-paired.json), [4K INT8 record](../benchmarks/sm75/qsa-ple-s8tc-4k-int8.json), [pack/fit record](../benchmarks/sm75/q4sm32-pack-and-fit.json), and the [Q4SM-33 sweep record](../benchmarks/sm75/q4sm33-quant-sweep.json). Context lengths (ours @2K–4K/@2116 vs baselines @32K and up, except where labelled short), quantizations (ours UD-IQ4_XS vs UD-Q4_K_M / Strata presets), KV formats, and GPU counts (ours 1×24 GB vs 2×48 GB for llama.cpp/Strata) differ per row; the percentages compare only the labelled operating points.

Next step toward a 1-to-1 comparison: measure our engine with UD-IQ4_XS at 32K tokens (INT8 KV, 1× RTX 6000) and llama.cpp with UD-Q4_K_M on 1× RTX 6000, using the same prompt and generated-token budget in both engines.
