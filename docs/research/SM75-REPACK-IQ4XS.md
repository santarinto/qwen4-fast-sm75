# Q4SM-32: repacking the model for sm_75 around IQ4_XS (24 GiB / 48 GiB)

All numbers measured on one reserved Quadro RTX 6000 (sm_75, CUDA
12.8.1) under the stand GPU lock; paired protocol in §5–§6.

## TL;DR

- The current stand recipe (`GSQ-RCO-IQ3_XXS`, 14.008 GiB `.q4iq`) is a
  mixed ~3.0 bpw pack, not uniform IQ3_XXS: experts range over
  IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_S per layer (§2).
- A fatter IQ4_XS-centric pack fits one 24 GiB card with all experts
  resident: `UD-IQ4_XS` packed by the stock `tools/pack_gguf_iq.py`
  (byte-exact, no re-quantization) is 19.170 GiB on disk, 16.250 GiB of
  experts (4.33 bpw effective), 100 % resident at 64K context (§3–§4).
- Measured on one Quadro RTX 6000 (paired, 3 reps): R1 is faster
  where it counts — prefill **+26 %** and verify decode **+9 %** at
  2116-token prompts (dp4a isolation: s8tc = 2.27× prefill, +41 %
  verify on the same pack), B=1 decode +3 %, Gate A 0 mismatches.
- Quality: GSM8K-200 **197/200 vs 195/200** baseline; pairwise
  KL(CUR‖R1) 0.054 assistant / 0.206 wikitext with R1 perplexity
  closer to the repo BF16 reference on both tracks (§6). A
  BF16-reference KLD for R1 remains pending a BF16-capable stand
  (same open item as Q4SM-8).
- Two 24 GiB cards do **not** make a 48 GiB single model today: the IQ
  engine is single-device (`init` reads device 0, one weight set, one
  KV pool). The honest 2×24 modes are two replicas (throughput) or a
  future layer/expert split in `csrc/` (§7). A Q6_K-uniform recipe
  (24.6 GiB experts) is the natural 48 GiB target *once that split
  exists*; on one card today it runs ~73–78 % resident at ≤64K with
  the rest in pinned host RAM via the *static* UVA placement (Q6_K is
  not in the hybrid-offload type set, so there is no DMA staging).

## 1. How packing works today (no re-quantization in this repo)

`tools/pack_gguf_iq.py` converts a GGUF into the flat `.q4iq` container
byte-for-byte: every quantized tensor keeps its GGUF type and bytes
(IQ1_M…IQ4_XS, Q4_K…Q6_K, Q8_0). The only transformations are structural:
embeddings and a few projections are dequantized to BF16
(`token_embd`, `output_hc.{down,up}`, `ple.{key,value}_proj`,
`ple.conv1d`, indexer QK), all `blk.40.*` (MTP) tensors are dropped,
and each layer's 256 experts become contiguous `[gate|up|down]` blobs
with a `moe.meta` record (`gate_type, down_type, …`). There is **no IQ
quantizer** in the repo (`tools/pack_weights.py` targets the Blackwell
NVFP4 safetensors path), so a "recipe" = the choice of source GGUF and
its per-tensor type assignment (e.g. Unsloth UD mixes), packed as-is.

What the sm_75 engine then does with those types at load
(`csrc/engine_iq.cu`, `csrc/kernels_iq_w4.cuh`, read-only here):

| Path | Eligible types | VRAM cost |
|---|---|---|
| Dense s8tc-packed tiles (16×32) | Q8_0 (544 B) · Q4_0 (288 B) · IQ4_XS (288 B) · Q4_K (320 B) · Q5_K (384 B) · Q6_K (448 B) per 512 weights | tile bytes above (IQ4_XS: +5.9 % vs raw 272 B/512) |
| Dense raw (DP4A / register-packed MMQ on sm_75) | everything else (IQ3_S, IQ2_XS, …) | raw file bytes |
| Experts "stile" host repack | IQ4_XS, Q4_K, IQ3_XXS, IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS | **in-place, same size as raw blobs** |
| Experts hybrid s8tc | stile types + IQ1_M | same size |

Placement order in `init` is dense slabs → drafter → KV/states/scratch →
resident experts fill the remaining free VRAM (384 MiB reserve,
224 MiB on cards below 10 GiB). Experts that do not fit stay in host
RAM, with two distinct fallbacks: in *hybrid* mode they are staged
into VRAM buffers on demand during decode (two DMA queues), while
the *static* fallback reads them zero-copy from pinned host RAM
(UVA). `embed_tokens` (BF16, 0.947 GiB)
goes to UVA when `file_bytes + 5 GiB > card_bytes`, which flips exactly
between the current pack (14.0 GiB file → embed in VRAM) and UD-IQ4_XS
(19.2 GiB file → embed in UVA).

sm_75 pinned limits for this study: prefill chunk 64, linear DFlash2
verify T=8 (no WY/tree/hybrid, per Q4SM-10 Phase 1). Verify at B=8 is
one of the two paths where IQ4_XS s8tc won big in the Q4SM-24 matmul
microbenchmark (dense tiles: 4.2× at B=64, 1.75× at B=8 averaged over
shapes, vs ~1.05–1.21× for IQ3_S/IQ2_XS register-packed MMQ).

## 2. Current recipe anatomy (baseline, measured from the pack header)

`GSQ-RCO-IQ3_XXS` as packed for the sm_75 stand (`.q4iq`, 14.008 GiB):

- Routed experts: **11.277 GiB, 3.01 bpw effective**. Per-layer
  (gate/…/down) types are mixed: early layers use IQ2_XXS/IQ1_M/IQ2_XS
  gates with IQ3_S/IQ2_XS/IQ3_XXS downs; from layer 15 on most layers
  are IQ3_S/IQ3_S. No layer is uniformly IQ4_XS.
- File bytes by type (experts included): IQ3_S 5.773 GiB, IQ2_S
  2.330, IQ2_XXS 1.146, BF16 1.065 (embed 0.947), IQ2_XS 0.969,
  IQ3_XXS 0.885, Q8_0 0.459, Q6_K 0.446 (incl. lm_head 0.389), Q5_K
  0.365, IQ4_XS 0.191, IQ1_M 0.174, Q4_K 0.119, F32 0.085 (norms etc.;
  the remaining ~0.001 GiB is I64 metadata, the 512 KiB header reserve
  and alignment padding).
- VRAM slabs at load (auto mode): dense raw 0.202 GiB + s8tc-packed
  1.675 GiB + embed on GPU 0.947 GiB; lm_head Q6_K.
- Stand baselines already on record: GSM8K-200 **195/200** (nospec,
  greedy, PR #9/#12 protocol, also the S1 baseline), batched-prefill
  ≈1060 tok/s and serial decode ≈108–127 tok/s in the S3 verifier.

## 3. Candidate recipes

All sizes below are computed with the included calculator
(`tools/iq_pack_budget.py`, mirrors the placement rules in §1;
usable VRAM 21.99 GiB = free VRAM `cudaMemGetInfo` reports on this
card, tier rules use the 22.5 GiB card total, reserve 384 MiB,
drafter allowances 165 MiB slab + 108 MiB compact DF2 lm-head where
noted; the hybrid-offload staging reserve (~0.1 GiB, only when expert
offload engages) is not modelled — pass it via `--scratch-mib`).
KV+index per token: BF16 20480+330 B, INT8 10880+330 B, INT4 5760+330 B.

### R1 — UD-IQ4_XS (packed and measured here) ★

Source: Unsloth `Qwen4-35B-A3B-GGUF`, `UD-IQ4_XS` shard 1 (19.11 GiB),
packed with stock `tools/pack_gguf_iq.py` in 23 s. The result is
20,583,333,184 B — byte-size identical to the upstream pre-packed
`qwen4_ud_iq4xs.q4iq`, and the header slabs reproduce the RTX 3090
engine log exactly (dense 0.16 raw + 1.90 packed GiB, experts
16.25 GiB).

Anatomy: every layer gate/up = IQ4_XS, down = Q4_K; dense is already
fat (gdn.qkvz Q5_K, lm_head Q6_K, attn.q/o and gdn.out Q8_0, hc.up
Q6_K, shared expert Q8_0).

- Experts **16.250 GiB (4.33 bpw)**, dense raw 0.156 + packed 1.902 GiB,
  embed → UVA. Weights in VRAM ≈ 18.31 GiB before KV/scratch.
- Fit on 1×24 GiB: **100 % experts resident at 4K/16K/64K** (BF16 and
  INT8 KV) and at 256K INT8/INT4; 256K BF16 drops to ~87 % with the
  drafter allowances above (rest host-resident, hybrid-staged).
  Measured smoke @4K BF16: Ready 18.74/21.99 GiB, 10240/10240 resident.
- This is the recipe carried into the speed/quality comparison (§5–§6).

### R2 — Uniform IQ4_XS (analytic)

Every quantized tensor IQ4_XS (experts + dense + lm_head): experts
15.938 GiB (4.25 bpw), dense packed 1.186 + raw 0.156 GiB, embed UVA.
1.03 GiB lighter than R1 in VRAM weights; every dense tensor takes the packed
s8tc path (no Q5_K/Q6_K/Q8_0 tiles to fall back on). Attractive only
if a uniform-IQ4_XS GGUF appears — R1 dominates it by being both
available today and denser where UD chose Q4_K/Q5_K/Q6_K/Q8_0.
**Verdict: fits 1×24 with more headroom than R1; no reason to prefer
it over R1 unless R1's mixed downs regress quality (they should not).**

### R3 — Uniform Q4_K ("UD-Q4_K_XL"-class, analytic)

Experts 16.875 GiB (4.50 bpw), dense packed (Q4_K tiles) 1.318 +
raw 0.156 GiB — 18.35 GiB of weights, essentially identical to R1's
18.31 GiB, so the fit verdict at 64K is the same.
Repo BF16-reference KLD for Unsloth UD-Q4_K_M is the best measured
(`benchmarks/quality/kld_vs_bf16.json`, labels `Unsloth_UD_Q4_K_M`:
assistant 0.021 / wikitext 0.061 mean vs GSQ-IQ3 0.054 / 0.184). Those
numbers are for UD-Q4_K_M specifically — not for UD-Q4_K_XL or for
uniform Q4_K as defined here, whose quality is **unmeasured** in this
repo. On dispatch there is
no expected disadvantage: Q4_K dense tensors take the same packed
s8tc tile path as IQ4_XS (§1 table), and Q4_K experts take the same
stile/s8tc MoE path as IQ4_XS (`gtype_supports_moe_stile` covers
both). Speed on sm_75 is nevertheless **unmeasured** — no Q4_K pack
was run on the stand in this study. **Verdict: quality-first
alternative on UD-Q4_K_M evidence only; uniform-R3 quality and any
speed claim must wait for a stand run with an actual Q4_K pack.**

### R4 — Uniform Q6_K (the 48 GiB direction, analytic)

Experts 24.609 GiB (6.56 bpw) + dense packed 1.845 + raw 0.156 GiB
≈ 26.6 GiB of weights — comfortably inside a single 48 GiB device at
64K, but the IQ engine cannot span 2×24 GiB for one request today
(§7). On one 24 GiB card it would run ~73–78 % experts resident at
≤64K (58–73 % at 256K); Q6_K is in neither the stile nor the
hybrid-offload type sets, so the cold remainder sits in static
zero-copy UVA host RAM on the PCIe path. Q8_0-uniform (31.875 GiB
experts) is the
ceiling of the same argument. **Verdict: needs a multi-GPU split in
`csrc/` first; do not pack R4 for sm_75 until that exists.**

## 4. Packaging receipt (R1)

```
# source (shard 1 only; PLE table reuses the stand ngram-IQ4_NL.gguf,
# byte-size 11,520,258,240 == UD shard 2)
python3 tools/pack_gguf_iq.py \
  --gguf Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --out qwen4_ud_iq4xs.q4iq      # 834 tensors, 20,583,333,184 B, ~23 s
python3 tools/iq_pack_budget.py qwen4_ud_iq4xs.q4iq   # §3 table
```

No packer changes were needed: shard 1 carries the `qwen4exp.ple.*`
KV the packer requires, `blk.40.*` (MTP) is stripped by the existing
loop, and the Q5_K `token_embd` dequantizes to BF16 via the existing
converter. Disk footprint of the study (GGUF 20.5 GB + pack 20.6 GB +
logit dumps 6.5 GB) stayed under the ~60 GB budget.

## 5. Speed (paired runs, measured)

Protocol: same engine binary (sm_75, CUDA 12.8.1, zero spills in the
ptxas log), same card, greedy (`temp=0`), BF16 KV, max_seq 4096, the
three S1 board prompts (10/17/16 tokens) + one synthetic 2116-token
prompt, max_new 33; 3 paired repetitions of nospec and linear
DFlash2 per pack, plus `Q4SM_IQ_MATMUL_MODE=dp4a` isolation runs for
R1. All runs under the stand-wide GPU lock. Greedy decode is
deterministic: the 2116-token prompt's decode rate repeats to
±0.1 tok/s across repetitions. Each cell is the mean over the 3
repetitions; percentages are ratios of prompt-averaged means.
Saved run records for the whole study (packaging/fit, this section's
paired speed runs, and the §6 quality results):
`benchmarks/sm75/q4sm32-pack-and-fit.json`,
`benchmarks/sm75/q4sm32-speed-paired.json`,
`benchmarks/sm75/q4sm32-gsm8k200.json`, and
`benchmarks/sm75/q4sm32-kld-pairwise.json`. The exact prompt inputs
are recorded in those files: the three board prompts are the token-id
lists from `tests/sm75_s1_prompts.json` (10/17/16 tokens, ids listed
verbatim in the speed record) plus the synthetic 2116-token prompt
(`198 + (31*i + 2116) % 8192`); GSM8K prompts are the first 200 rows
of the pinned test split; the KLD corpus is
`benchmarks/quality/kld_v2.ids` (per-sequence token counts listed in
the KLD record).

| Prompt | Mode | CUR decode | R1 decode | Δ | CUR prefill | R1 prefill | Δ |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10 tok | nospec | 103.1 | 106.7 | +3.5 % | 507 | 607 | +20 % |
| 17 tok | nospec | 108.3 | 111.3 | +2.8 % | 689 | 764 | +11 % |
| 16 tok | nospec | 108.3 | 111.3 | +2.8 % | 722 | 838 | +16 % |
| 2116 tok | nospec | 102.7 | 105.3 | +2.5 % | 1068 | 1348 | **+26 %** |
| 10 tok | dflash2 | 296.0 | 287.8 | −2.8 % | 501 | 596 | +19 % |
| 17 tok | dflash2 | 274.7 | 347.3 | +26 % | 627 | 704 | +12 % |
| 16 tok | dflash2 | 214.6 | 229.9 | +7.1 % | 713 | 830 | +16 % |
| 2116 tok | dflash2 | 184.4 | 201.7 | +9.4 % | 1063 | 1335 | **+26 %** |

(tok/s; prefill on the short prompts includes fixed launch overhead,
so the 2116-token rows are the clean prefill/verify measures. DFlash2
acceptance is pack-dependent — prompt 0: CUR 5.33 vs R1 4.57 tokens/
step, prompt 1: CUR 4.57 vs R1 5.33, prompts 2/3 (16/2116 tok):
3.56/2.91 both —
so per-prompt verify rates are confounded by acceptance; the
2116-token row has identical acceptance on both packs.)

Mean over the four prompts: nospec decode +2.9 %, nospec prefill
+19 %, dflash2 decode +10 %, dflash2 prefill +19 % for R1 over CUR.

Isolating the mechanism (R1, same pack, dp4a instead of s8tc):
2116-token prefill 595 tok/s (dp4a) vs 1348 (s8tc) = **2.27×**;
2116-token verify decode 143.0 vs 201.7 tok/s = **+41 %**; B=1 decode
101.6 vs 105.3 tok/s = +3.6 % (as expected, single-token decode does
not use the batched tile path). So the fatter pack is *not* slower
anywhere that matters, and its prefill/verify advantage is the s8tc
tile path finally being fed IQ4_XS everywhere it counts. The small
B=1 decode gain (+3 %) despite +44 % expert bytes says single-token
decode on sm_75 is launch/latency-bound rather than expert-bandwidth
bound at this size.

Gate A: in all 6 paired runs (3 per pack) the dflash2 token ids equal
the nospec ids on every prompt — **0 mismatches** for both packs.

Fit probe (@65536 INT8 KV, nospec *without* drafter, load + 4 tokens):
CUR Ready 15.15 GiB, R1 Ready **19.35 GiB**, both 10240/10240 experts
resident — the calculator's no-allowance prediction (19.37 GiB)
matches to 0.02 GiB.

## 6. Quality (measured)

Saved run records: `benchmarks/sm75/q4sm32-gsm8k200.json` and
`benchmarks/sm75/q4sm32-kld-pairwise.json`.

- GSM8K-200 (PR #9/#12 protocol: CUSTOM, nospec, greedy, thinking off,
  max_new 512, BF16 KV, max_seq 4096, pinned subset from the stand
  quality inputs): **CUR 195/200 (97.5 %)**, **R1 197/200 (98.5 %)**,
  reproduced identically on a second full rerun. CUR's wrong set
  {12, 30, 87, 119, 159} is exactly the PR #12 wrong set, which
  cross-validates the subset; the comparator's own
  `s1_comparison` stays `inconclusive` only because the raw pinned
  test JSONL was not passed via `--gsm-test-jsonl`. R1 fixes
  {12, 30, 159}, breaks {147}, and shares the two hard problems
  {87, 119} with CUR. Average decode during the suite: CUR
  108.2 tok/s, R1 111.3 tok/s.
- Teacher-forced logits on the `benchmarks/quality/kld_v2` corpus
  (6503 tokens, 5961 evaluated positions), dumped from both packs on
  sm_75 with the S2 protocol (`record-dump` provenance recorded for
  both) and compared with `tools/eval_kld.py compare`. There is no
  BF16 dump in this repo, so the comparison is **pairwise**
  KL(CUR ‖ R1) plus top-1/top-5 agreement and PPL delta — a
  recipe-delta KLD, not a BF16-reference KLD. An R1-vs-BF16 dump
  remains future work for a BF16-capable stand (same status as in
  Q4SM-8). Repo anchor (`benchmarks/quality/kld_vs_bf16.json`, same
  corpus): GSQ-RCO-IQ3_XXS vs BF16 mean KLD 0.054 (assistant) /
  0.184 (wikitext), BF16 PPL 1.9962 / 9.0927.

| Track | n | KL(CUR‖R1) mean | median | p99 | CUR PPL | R1 PPL | ΔPPL | Top1 | Top5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| assistant_chat | 1873 | 0.0539 | 0.00055 | 0.641 | 1.9552 | 1.9866 | +0.0314 | 95.46 % | 99.73 % |
| wikitext2_raw | 4088 | 0.2057 | 0.0675 | 2.464 | 9.3039 | 9.1025 | **−0.2014** | 82.36 % | 97.77 % |
| combined | 5961 | — | — | — | 5.6990 | 5.6423 | −0.0567 | 86.48 % | 98.39 % |

Reading: the two recipes differ from each other by about as much as
CUR differs from BF16 (0.054/0.206 vs 0.054/0.184) — unsurprising for
two independent ~3–4.3 bpw quantizations. Directionally, R1's
perplexity sits closer to the BF16 reference on *both* tracks
(wikitext 9.1025 vs BF16 9.0927, CUR 9.3039 here / 9.375 in the repo;
assistant 1.9866 vs BF16 1.9962, CUR 1.9552 here / 1.9698 in the repo),
which is consistent with R1 being the closer quant to BF16 — but
pairwise KL alone cannot prove ordering, hence the GSM8K check and
the explicit "BF16 KLD pending" status.
- Gate A: 0 mismatches on all board prompts (§5).

## 7. The 2×24 GiB question (honest verdict)

The IQ engine today: one process, one CUDA device (`init` queries and
loads device 0), one KV/state allocation. Splitting layers or experts
across two cards would require new device-placement, cross-device
transfer (host-staged: no NVLink/P2P on this stand) and graph-capture
work in `csrc/` — explicitly out of scope for this study, and the
parallel Q4SM-10 Phase 2 work owns those files. What 2×24 GiB *does*
buy today without engine changes:

- **Two replicas** (two processes, one per card): 2× request
  throughput, each still capped at a 1×24 recipe (R1 fits).
- One R1 instance + one CUR/INT4-long-context instance, etc.

If/when a split lands, R4 (Q6_K-uniform, ~26.6 GiB weights) is the
first recipe that *needs* it; R1/R2/R3 never will.

## 8. Startup cost and the pre-packed s8tc disk-cache idea

Load-to-Ready (§5 logs): R1 dense 1.4–1.6 s in *both* auto and dp4a
mode (H2D dominates; the GPU repack kernels cost ≤0.2 s), PLE table
4.0–4.4 s (same for every recipe, host RAM), experts R1 9.0–9.8 s vs
CUR 7.0–7.3 s (the 5 GiB H2D delta plus the same stile permutation
both packs always pay). Total Ready latency ≈15 s for R1 vs ≈13 s
for CUR.

A hypothetical on-disk cache of s8tc-packed dense tiles would save
only the GPU repack kernels (≤0.2 s measured bound). A pre-stiled
experts file would save the host permutation inside the ~9 s experts
load but adds a second ~16 GiB artifact plus invalidation keyed on
pack SHA, and the engine would need a format flag to accept it
(a `csrc/` change). **Verdict: not worth it at a ~15 s load that is
already dominated by PCIe transfers and the PLE host load.**

## 9. Recommendation

Adopt **R1 (UD-IQ4_XS)** as the sm_75 default recipe for 24 GiB cards:
it packs with the stock tool in ~23 s (no quantizer needed), fits
100 % resident to 64K, is faster in prefill (+26 %) and verify
(+9–41 % depending on baseline), equal-or-better in B=1 decode, and
scores higher on GSM8K (197 vs 195) with perplexity closer to BF16
on both KLD tracks. Keep CUR (`GSQ-RCO-IQ3_XXS`) for ≤16 GiB cards
and as the regression baseline.

Follow-ups worth filing (none done here, by design):

1. BF16-reference KLD for R1 on a BF16-capable stand (closes the
   Q4SM-8 pending item for this recipe).
2. A `csrc/` multi-GPU split before anyone packs R4/Q6_K for 2×24.
3. Optional: accept a pre-stiled/pre-packed cache flag in the loader
   only if startup time ever becomes a user-visible problem (§8
   says it is not one today).
4. Wire `tools/test_iq_pack_budget.py` into CI (one line; workflows
   were out of scope for this change).

## Appendix: reproduction

```bash
# fit calculator (CPU only, header-only read of the .q4iq)
python3 tools/iq_pack_budget.py qwen4_ud_iq4xs.q4iq --vram-gib 21.99 --card-gib 22.5 \
  --dflash-mib 165 --dflash-lm-mib 108
python3 tools/test_iq_pack_budget.py

# engine: nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_75 \
#   csrc/engine_iq.cu -lcublas -o engine_sm75     (CUDA 12.8.1)
# speed (per pack, 3 reps; prompts = tests/sm75_s1_prompts.json ids
# plus one synthetic 2116-token line, --max-new 33 --temp 0):
#   engine_sm75 --mode nospec   --model PACK --ple-gguf PLE --kv bf16 \
#     --max-seq 4096 --max-new 33 --ids-file ids.txt
#   engine_sm75 --mode dflash2  --dflash DF  --model PACK ... (same)
#   Q4SM_IQ_MATMUL_MODE=dp4a engine_sm75 ...     (isolation runs)
# quality: docs/SM75-S2.md protocol commands with --model swapped per
# pack (GSM8K via tools/eval_accuracy.py CUSTOM; dumps via
# --dump-logits on benchmarks/quality/kld_v2.ids, then
# tools/eval_kld.py record-dump + compare with --ref <CUR dump>).
```
