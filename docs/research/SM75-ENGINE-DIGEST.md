# sm_75 engine digest: architecture and hot CUDA kernels

Source revision: `e258c535dd9943aa3a3cdafe05bb8e9771f89feb` (all `file:line`
references are to this revision). Companion document:
`docs/research/SM75-REPACK-RESEARCH.md` (offline layout research).
This digest describes the code as it is; it does not propose changes.

## 0. Target hardware

| Property | Value |
|---|---|
| GPU | NVIDIA Turing TU102, Quadro RTX 6000, 24 GiB GDDR6 |
| Compute capability | sm_75 (7.5) |
| SMs | 72 |
| DRAM bandwidth | 672 GB/s |
| L1/shared per SM | 96 KiB unified (max 48 KiB static shared per block by default) |
| Registers per SM | 65 536 (256 per thread max; occupancy is register- and shared-limited) |
| Tensor cores | Volta/Turing HMMA/IMMA generations: `m16n8k8.f16`, `m8n8k16.s8` (no `wgmma`, no TMA, no FP8 TC, no `mma.sync...s8` K=32 native) |
| Toolchain for measured runs | CUDA 12.8.1, driver 620.73.04 |

The sm_75 MMA surface used by the engine is a thin adapter
(`csrc/kernels_iq_sm75.cuh:11-59`): `m16n8k32.s8` is decomposed into
2× `m8n8k16` (two M halves share B), and `m16n8k16.f16` into
2× `m16n8k8.f16`. There is no native BF16 MMA on Turing; the BF16
adapter traps (`kernels_iq_sm75.cuh:61-66`) and the engine routes
around it (see §3.3).

## 1. Model geometry and pack anatomy

### 1.1 Constants (`csrc/model_format_iq.hpp:111-167`)

| Constant | Value | Meaning |
|---|---|---|
| `NUM_LAYERS` | 40 | transformer layers |
| `HIDDEN_SIZE` | 2048 | residual width |
| `HC_COUNT` / `HC_DIM` / `HC_LOW_RANK` | 4 / 8192 / 256 | hyper-connection streams: 4 × 2048 = 8192, low-rank injector rank |
| `VOCAB_SIZE` | 248320 | embedding / lm_head rows |
| `NUM_EXPERTS` / `TOP_K` / `MOE_INTER` | 256 / 8 / 512 | routed experts per layer, active per token, expert intermediate |
| GDN layers | 30 (`l % 4 != 3`) | gated delta-net recurrence layers |
| `GDN_NUM_K_HEADS` / `GDN_NUM_V_HEADS` / `GDN_HEAD_DIM` | 16 / 32 / 128 | key/value heads, head dim |
| `GDN_QKV_DIM` / `GDN_V_DIM` | 8192 / 4096 | post-conv QKV width / value width |
| `GDN_CONV_K` | 4 | depthwise causal conv kernel |
| QSA layers | 10 (`l % 4 == 3`: 3,7,…,39) | sparse-attention layers |
| `ATTN_Q_HEADS` / `ATTN_KV_HEADS` / `ATTN_HEAD_DIM` | 16 / 2 / 256 | GQA 16:2, head dim 256 |
| `ATTN_Q_OUT_DIM` / `ATTN_KV_DIM` | 8192 / 512 | Q‖gate = 16×256×2, K=V=2×256 |
| `ATTN_ROPE_DIM` | 64 | rotary dims per head |
| Indexer | 4 heads × 128, `QSA_TOP_K = 2048` | group-4 scoring; budget = 512 groups × 4 + tail |
| PLE | 2048 in-dim, 16 heads × 128, conv K=4 | per-layer embedding injected at layer 1 only |
| `PLE_N_ROWS` | 160003584 | rows of the bigram/trigram hash table (16 heads × per-head vocab) |
| DFlash2 drafter | 5 layers, taps {20,24,28,32,36}, block 8, sliding window 2048, inter 6144 | draft model (§5.7) |
| `RMS_NORM_EPS` / `ROPE_THETA` | 1e-6 / 1e7 | |

Layer pattern repeats every 4: three GDN layers then one QSA layer
(`l % 4 == 3`). Every layer has both hyper-connections (attention-HC
before the mixer, FFN-HC before MoE), a router, 256 routed experts and
one shared expert.

### 1.2 UD-IQ4_XS pack contents (exact GGML types)

Source GGUF tensor types (verified from the UD-IQ4_XS GGUF header;
`N×K` below is the C row-major shape after reversing GGUF `(ne0,ne1,…)`):

| Tensor role (×40 layers unless noted) | GGML type | N×K | Pack handling |
|---|---|---|---|
| `token_embd` (global) | Q5_K (13) | 248320×2048 | dequantized to **BF16** `embed_tokens` (0.95 GiB); forced to UVA on 24 GiB |
| `output` (lm_head, global) | Q6_K (14) | 248320×2048 | kept raw; s8tc-packed at load (or compact Q4_0 repack for the drafter LM head) |
| `output_hc_down/up` (global) | Q8_0 (8) | 256×8192 / 8192×256 | dequantized to BF16 |
| `output_hc_norm` | F32 | 8192 | raw |
| `blk.1.ple_key/value` | BF16 | 8192×2048 / 2048×2048 | kept BF16 |
| `blk.1.ple_conv1d` | F16 (1) | 8192×4 | dequantized to BF16 |
| `blk.1.ple_norm_*` (3) | F32 | 8192 | raw |
| `ple.multipliers/offsets/vocab_sizes` (global, from GGUF KV) | I64 | 3 / 16 / 16 | raw |
| `hc_*_norm` (attn+ffn per layer) | F32 | 8192 | raw |
| `hc_*_down_inject` | Q8_0 | 260×8192 | raw (fused injector, rank 260) |
| `hc_*_up` | Q6_K | 8192×256 | raw |
| GDN `attn_qkv_gate` (`gdn.qkvz`) | Q5_K | 12288×2048 | raw; s8tc-packed at load |
| GDN `ssm_beta_alpha` (`gdn.ba`) | Q8_0 | 64×2048 | raw |
| GDN `ssm_conv1d` | F32 | 8192×4 | raw |
| GDN `ssm_a`, `ssm_dt.bias` | F32 | 32 | raw |
| GDN `ssm_norm` | F32 | 128 | raw |
| GDN `ssm_out` | Q8_0 | 2048×4096 | raw |
| QSA `attn_q` | Q8_0 | 8192×2048 | raw |
| QSA `attn_k`, `attn_v` | Q8_0 | 512×2048 | raw |
| QSA `attn_output` | Q8_0 | 2048×4096 | raw |
| QSA `attn_q_norm`, `attn_k_norm` | F32 | 256 | raw |
| QSA `indexer.q_proj` + `k_proj` | BF16 | 512×2048 + 128×2048 | concatenated, dequantized to one BF16 `[640,2048]` (`attn.idx_qk`) |
| QSA `indexer.q_norm`, `k_norm` | F32 | 128 | raw |
| `ffn_gate_inp` (router) | F32 | 256×2048 | raw |
| `ffn_gate_inp_shexp` | F32 | 2048 | raw (scalar gate) |
| Shared expert `ffn_gate/up_shexp` | Q8_0 | 512×2048 | raw |
| Shared expert `ffn_down_shexp` | Q8_0 | 2048×512 | raw |
| Routed `ffn_gate_exps`, `ffn_up_exps` | **IQ4_XS (23)** | 512×2048 per expert | byte-exact into per-expert blobs |
| Routed `ffn_down_exps` | **Q4_K (12)** | 2048×512 per expert | byte-exact into per-expert blobs |

Packer rules (`tools/pack_gguf_iq.py:357-483`): quantized tensors are
copied byte-exact except the listed BF16 conversions (embed, output-HC
down/up, PLE key/value/conv, indexer concat). The MTP layer
(`blk.40.*`) is stripped entirely — for Unsloth-layout GGUFs that is
exactly shard 2, which is why shard 1 alone packs correctly. The
packed trunk is one flat file: 32 B header + 184 B tensor entries,
every tensor 64 B-aligned (`csrc/model_format_iq.hpp:89-109`).

Routed experts are regrouped per expert into contiguous blobs
`[gate_e | up_e | down_e]` (`tools/pack_gguf_iq.py:445-475`):

- gate_e: 512×2048 IQ4_XS = 4096 blocks × 136 B = 557056 B
- up_e: identical layout/size
- down_e: 2048×512 Q4_K = 4096 blocks × 144 B = 589824 B
- blob entry `ggml_type` is the *gate* type; the companion
  `L{l}.moe.meta` I64 tensor stores `[gate_type, down_type,
  gate_sz/512, down_sz/2048, up_off, dn_off, blob_sz]`, so the down
  type (Q4_K) is recoverable per layer.

UD-IQ4_XS pack accounting (19.170 GiB file): expert blobs 16.250 GiB
(gate+up IQ4_XS ≈10.6 GiB + down Q4_K ≈5.6 GiB, all under the blob
entry's IQ4_XS type label), BF16 1.019 GiB (embed 0.95 GiB of it),
Q8_0 0.816, Q6_K 0.517, Q5_K 0.483, F32 0.085 GiB. On the card the
engine further splits dense tensors into a raw slab (0.156 GiB) and a
coalesced 16×32 s8tc-packed slab (1.902 GiB for this pack), and places
expert blobs hot in VRAM or cold in zero-copy UVA pinned RAM
(`csrc/engine_iq.cu:905-926`, placement by free VRAM).

### 1.3 State tensors (per run, device)

| State | Shape | Notes |
|---|---|---|
| GDN recurrence | 30 × [32,128,128] F32 (2 MiB/layer) | loaded/stored once per forward call (§5.4) |
| GDN conv | 30 × [3,8192] F32 | last 3 pre-conv values per channel |
| QSA KV cache | 10 layers × [max_seq, 2, 256] per K/V | BF16/INT8/INT4 by `kv_mode`; see §7 for offsets |
| QSA index keys | 10 × [max_groups,128] S8 + scales | group-4 compressed keys, group = 4 tokens |
| PLE conv state | [9,8192] BF16 | dilated conv history (lags 1..9 in steps) |
| PLE prev tokens | [2] I64 | t-2, t-1 for n-gram hashing |
| DFlash2 ctx | sliding KV window 2048, taps [5,B,8192] BF16 | draft context (§5.7) |

## 2. Type system and block layouts

GGML type IDs, block sizes and byte sizes are the tables in
`csrc/model_format_iq.hpp:11-87` (e.g. IQ4_XS: 256 values/block,
136 B = 128 code bytes + FP16 d + 16 high-scale bits + 4 low-scale
bytes; Q4_K: 144 B; Q5_K: 176 B; Q6_K: 210 B; Q8_0: 32 values, 34 B).

Two derived GPU layouts matter everywhere below:

1. **Dense s8tc tiles** (16 rows × 32 K per tile, `k_repack_to_s8tc`,
   `csrc/kernels_iq_w4.cuh:417-492`): per lane `gid = lane>>2` (row in
   16-row tile), `gth = lane&3` (which of 4 byte-lanes), words
   `a0..a3` hold rows `gid`/`gid+8` × K-halves. Scales are folded at
   repack time into compact FP16 (`dm[16]` half2 pairs for K-types,
   `d[16]` for Q8_0/Q4_0/IQ4_XS). Tile sizes: Q8_0 544 B, Q4_0 288 B,
   IQ4_XS 288 B, Q4_K 320 B, Q5_K 384 B, Q6_K 448 B
   (`csrc/kernels_iq_w4.cuh:355-384`).
2. **Routed stile tiles** (per 256-block): codes are transposed so one
   warp loads `q[sub8][lane]` as two `uint2` (rows `gid`, `gid+8`) —
   `repack_*_matrix_to_stile_host` (`csrc/kernels_iq_w4.cuh:129-353`)
   runs once at load; scales stay per-row fields (`d/sh/sl` for
   IQ4_XS, `dm/sc0..2` for Q4_K) and are unfolded per subgroup at
   runtime (§5.2).

Activations between dense ops are Q8_1 blocks: 32 FP32 values →
32 int8 codes + `ds = half2(d, d·Σx)` where `d = amax/127`
(`block_q8_1`, produced inline by norm/gate kernels). The `ds.y`
(scaled sum) is what makes the affine-minimum correction exact
without materializing dequantized activations.

## 3. Forward map (`csrc/engine_iq.cu`)

### 3.1 Modes and guards that shape everything on sm_75

- Device check sets `is_sm75` (`csrc/engine_iq.cu:818`); sm_75 also
  forces `disable_wy = true` (:822).
- Prefill chunk: sm_75 forces `pf_chunk = 64` and env
  `Q4SM_PF_CHUNK` is clamped to 1..64, else exit (:880-891). Other
  tiers use 512–4096 (:876-879), unreachable here.
- Verify width: `max_verify_T = 8` on sm_75 (:881).
- Matmul mode env `Q4SM_IQ_MATMUL_MODE` (`auto|dp4a|s8tc`, :892-899):
  `dp4a` clears `use_s8tc_packed`; `s8tc` sets
  `force_sm75_mmq = use_s8tc_packed = true`; `auto` leaves the
  VRAM-tier default (packed on ≥7 GiB cards, :870).
- `forward_target_body` hard guard (:1997-2000): on sm_75,
  `1 ≤ B ≤ (is_verify ? 8 : pf_chunk) ≤ 64` and no tree spec, else
  exit. `exact_path = is_verify || B ≤ 64` (:2003) is therefore
  **always true on sm_75** — every sm_75 run takes the exact path.
- `matmul_iq` dispatch (:595-797): BF16/F32 weights → MMV kernels
  (sm_75 BF16 branch at :606-616 is 1-row/block FP32 MMA-free);
  s8tc-packed dense → `k_s8tc_packed_*` when `use_exact` (:668-692,
  BT=1 for B≤8, BT=2 for B≤16, BT=4 above); unpacked quantized →
  raw MMVQ in ≤8-row slices (:695-720, on sm_75 sub-8 slices collapse
  to rows=1 at :714); anything else on sm_75 exits at :722-725
  ("Unsupported sm_75 matmul outside exact dispatch") *before* the
  cuBLAS prefill fallthrough (:727+) that other architectures use for
  B>64. BF16-only activations on sm_75 are quantized to Q8_1 first
  (:657-665, shapes/stream checked).

### 3.2 Per-layer order in `forward_target_body` (:1996-2591)

```
embed_widen -> hyper [B,8192]; grouped RMSNorm -> Q8_8192          (:2008-2010)
for l in 0..39:
  if l == 1: PLE lookup+proj+gate+conv, then re-norm (§5.8)          (:2058-2074)
  attn HC: down_inj (260x8192) -> SiLU inj; up (8192x256) mix -> Q8_2048
                                                              (:2077-2078, :2015-2052)
  tap capture if l in {20,24,28,32,36} and drafter present         (:2081-2084)
  if l % 4 != 3:  # GDN
     qkvz = W_qkvz(12288x2048) @ mixed; ba = W_ba(64x2048) @ mixed  (:2116-2119)
     conv1d+SiLU (len-4 depthwise, state in regs)                  (:2135-2137)
     recurrence (8-token chunks, state in regs)                    (:2147-2151)
     norm*σ(z) -> BF16 + Q8_4096                                   (:2153)
     out = W_out(2048x4096) @ core                                 (:2154-2157)
  else:             # QSA
     q/k/v/idx_qk projections                                      (:2164-2175)
     RoPE + KV store + idx tail                                    (:2177-2189)
     if sparse: idx score -> top-512 groups                        (:2193-2224)
     GQA-8 attention, 16 splits on sm_75                           (:2227-2242)
     merge + gate σ -> attn_out + Q8_4096                          (:2241-2242)
     out = W_o @ attn_out                                          (:2243-2246)
  HC combine (residual add + next norm + Q8_8192)                  (:2250-2253)
  FFN HC: down_inj/up mix -> mixed + Q8_2048                       (:2256-2257)
  shared expert (may overlap on stream_aux, :2260-2288):
     sh_gate scalar dot; sh_g/sh_u (dual s8tc launch); SiLU·up -> Q8_512;
     sh_d @ act
  router @ mixed -> topk8 + grouping (fused b8 kernel when exact)  (:2291-2319)
  routed MoE (§5.2-5.3)                                           (:2321-2567)
  reduce8(shared+routed) -> HC combine + next-layer norm           (:2578-2582)
lm_head (only last prefill token, or all verify rows)              (:2586-2590)
```

Parallelism inside the layer: `stream_aux` overlaps `gdn.ba` with
`gdn.qkvz` (B≤16), QSA K/V/indexer projections with Q, the shared
expert with router+MoE, and DFlash context commit with the GDN commit
— all joined by events (`csrc/engine_iq.cu:2109-2115, 2161-2169,
2260-2288, 2988-2995`). `stream_copy` handles cold-expert DMA staging
in the hybrid path (:2306-2310, :2420-2536).

### 3.3 The three entry shapes

- **Prefill** (`prefill()`, :2895-2915): token ids are copied in
  chunks of `prefill_rows()` (:2888-2893), which on sm_75 additionally
  clamps the boundary at position 2051 so no chunk straddles the
  dense→sparse transition. `sparse = (p+B > 2051)`. Each chunk is one
  eager `forward_target_body(B≤64, is_verify=false)`; lm_head runs
  only on the last chunk with B rows → last token only (:2588).
  Positions ≥2051 use sparse QSA (top-512 groups + ≤3 tail tokens);
  before that, attention is dense over the contiguous prefix.
- **Nospec decode** (T=1): one `forward_target_body(1, …)` per token,
  launched from a captured CUDA graph `graph_t1_dense|_sparse`
  selected by `cur_pos > 2051` (:2957). Embed/PLE/GDN state updates
  are in-place at position `cur_pos`.
- **DFlash2 linear verify** (`generate_spec`, :3075+): the drafter
  proposes an 8-token block (`dflash2_draft_body`, :2671+281±
  graphs); the target verifies with `forward_target_body(T=8,
  is_verify=true)` — captured graph `graph_t8_dense|_sparse` unless
  `Q4SM_SM75_EAGER_VERIFY=1` or T<8, in which case eager
  (`verify_linear_sm75`, :3086-3094; capture at :2797-2804). Verify
  writes per-row outputs without committing GDN/conv/PLE/KV state;
  acceptance (greedy compare or rejection sampling via
  `csrc/sampling.cuh`) counts the accepted prefix `n_acc`, then
  `commit_verify_state_body` (:2982+) replays/commits exactly that
  prefix: all-30-layer GDN state commit, conv commit, PLE conv+prev
  commit, QSA index commit (+ KV compact commit on the tree path),
  and the drafter-context commit overlapped on `stream_aux`.

### 3.4 Which MoE kernel runs where

- `exact_path` (always on sm_75) + stile-supported types → plain
  `*_stile` kernels (:2343-2360), grouped 8-token chunks.
- `*_pf_stile` / `*_pf_wl` worklist kernels live in the
  `!exact_path` prefill branches (:2481-2498 hot tiles, :2513-2530
  staged cold tiles, :2540-2566 full-VRAM prefill). They are compiled
  into the sm_75 fatbin but **unreachable on sm_75**: the entry guard
  caps B≤64 (`exact_path` always true), and `use_wl = !exact_path`
  (:2330) can never become true. Same for the cuBLAS prefill GEMM
  branch and the chunk-64 WY GDN prefill (`!is_sm75` guard, :2120) —
  compiled code that sm_75 dispatch never reaches.

## 4. Hot-kernel resources (CUDA 12.8.1, from `benchmarks/sm75/static/q4sm-19/sm75-resources.csv`)

All listed kernels: STACK=0, LOCAL=0 on sm_75 (the table's 12.8.1
columns; 13.5.1 columns differ only where noted in that file).

| Kernel (instantiation) | Launch | launch_bounds | Regs | Static shared |
|---|---|---|---:|---:|
| `k_s8tc_packed_16r_sk4<Q5_K,BT=4,BF16>` | grid(n_tiles, ⌈B/32⌉), 128 thr | (128) | 96 | 2048 B |
| `k_s8tc_packed_16r_sk4<Q5_K,BT=1,BF16>` | grid(n_tiles, ⌈B/8⌉), 128 thr | (128) | 50 | 2048 B |
| `k_s8tc_packed_16r_sk4<Q4_K,BT=4,BF16>` | same | (128) | 96 | 2048 B |
| `k_s8tc_packed_64r<Q5_K,BT=1>` (K=256 tensors) | grid(⌈n_tiles/4⌉, ⌈B/8⌉), 128 thr | (128) | 48 | 0 |
| `k_moe_gu_silu_s8tc_stile<IQ4_XS>` | persistent grid (≤288 blocks), 256 thr | (256,3) | 80 | 4128 B |
| `k_moe_down_s8tc_stile<Q4_K>` | persistent grid (≤576 blocks), 128 thr | (128) | 64 | 96 B |
| `k_moe_gu_silu_s8tc_pf_stile<IQ4_XS>` (unreachable on sm_75) | grid(n_tiles,16), 256 thr | (256,2) | 117 | 19200 B |
| `k_moe_down_s8tc_pf_stile<Q4_K>` (unreachable) | grid(n_tiles,64), 256 thr | (256,2) | 89 | 18944 B |
| `k_gdn_conv1d_silu_fast_iq` | grid(128), 64 thr | (128) | 42 | 5632 B |
| `k_gdn_recurrence_iq<linear>` | grid(32,16), 128 thr | (128,4) | 54 | 8512 B |
| `k_gdn_norm_gate_q8` | grid(B,32), 128 thr | (128) | 21 | 16 B |
| `k_qsa_idx_score_s8tc<1>` / `<8>` | grid(256), 128 thr | (128) | 48 / 72 | 0 |
| `k_qsa_topk_512grp_iq` | grid(B), 512 thr | (512) | 48 | 3276 B |
| `k_qsa_qkv_rope_store_kv_iq` | grid(B,25), 256 thr | (256) | 26 | 3168 B |
| `k_qsa_gqa8_f16tc_iq<INT8 KV>` | grid(B,2,16 splits), 128 thr | (128) | 69 | 24224 B |
| `k_qsa_splitkv_stage2_gate_q8` | grid(B,16), 256 thr | (256) | 44 | 0 |
| `k_ple_iq4_nl_lookup` | grid(B,16), 128 thr | (128) | 24 | 0 |
| `k_ple_dilated_conv_add_iq` | grid(32), 256 thr | (256) | 44 | 17408 B |
| `k_df_attn_q8` (drafter) | — | — | 42 | 6704 B |
| `k_df_lmhead_topk16_stage1_packed<Q4_0>` | — | — | 54 | 11200 B |

Grid formulas for the grouped MoE kernels are host-side:
`gu_grid = B==1 ? max(128, 2·SM) : 4·SM`, `dn_grid = B==1 ?
max(256, 6·SM) : 8·SM` (`csrc/engine_iq.cu:2337-2339`); with 72 SMs
those are 288/576-block persistent grids. Occupancy ceilings at
96 KiB shared/SM and 65536 regs/SM: gate/up stile is capped by its
`(256,3)` launch bound (3 CTAs/SM ≥ the 80-reg × 256-thr register
file limit of 3.2 CTAs), down stile by registers (8 CTAs), GQA by
shared (24224 B ⇒ ≤3 CTAs by shared, 7 by registers at 69 regs).

No hot kernel uses dynamic shared memory or local arrays; the only
sizable static allocations are the pf_stile activation staging
(19200 B, unreachable), GQA staging (24224 B), and the commit-path
snapshot buffers in tree mode.

## 5. Kernel mathematics and inner loops

Notation: a Q8_1 activation block is 32 values `qs[i]` (int8) plus
`ds = (d, d·Σqs)`. An s8tc tile step computes, per output row pair,
`acc += dw · ds.x · dot8(code, x) − dm · ds.y` for affine types
(Q4_K/Q5_K/Q4_0), and `acc += dw · ds.x · dot8(...)` for symmetric
types (IQ4_XS after scale folding, Q8_0, Q6_K per-half scales).
`dot8` is `mma_m16n8k32_s8` (§5.1). Lane geometry everywhere:
`gid = lane>>2` selects the output row (0..7, second half +8),
`gth = lane&3` selects the K-quarter; token rows for B come in
8-row groups (`t0 = 2·gth`, `t1 = t0+1` within each group of 8).

### 5.1 Dense s8tc SK4 (`k_s8tc_packed_16r_sk4`, `csrc/kernels_iq_w4.cuh:882-928`)

Tile M=16 rows × K=32 per step; grid.x = output tiles, grid.y =
token groups of `BT·8`. Four warps split K **inside the CTA**:
`for (blk = wid; blk < n_blks; blk += 4)` — each warp accumulates
its own `acc[BT][4]` in registers over its K=32 blocks, then one
shared reduction `sm[4][16][8]` (2048 B) + `__syncthreads()`
sums the four partials. No global workspace, no atomics.
`mma_packed_tile_step` (:780-828) per (tile, blk):

```
unpack tile -> a0..a3 (4 packed S8 words/lane), dw0/dm0 (rows gid), dw1/dm1 (rows gid+8)
for bt in 0..BT-1:                       # BT=1/2/4 by B (engine_iq.cu:689-691)
  b0,b1 = activation words of tokens (bt*8+2*gth, +1) at block blk   # zero if token >= B
  s0..s3 = mma_m16n8k32_s8(a0,a1,a2,a3, b0,b1)    # 2x m8n8k16 on sm_75
  acc[bt] += dw*ds.x*s - dm*ds.y                  # affine types; Q6_K: separate lo/hi dots
```

Unpack per type (`unpack_s8tc_tile`, :578-634): Q8_0 direct;
Q4_0/Q4_K split nibbles `&0x0F0F0F0F` / `>>4`; Q5_K reunites the
fifth bits with one `__byte_perm(qh16, qh16>>4, 0x5140)` then
shift/or into bit 4 of each byte; Q6_K reassembles 2-bit high fields
and recentres with `__vsub4(·, 0x20202020)`.

Lookahead variant (default **off**, `Q4SM_SM75_S8TC_PIPE=1` at
compile time, `csrc/kernels_iq_w4.cuh:579-600`-region guards by
`__CUDA_ARCH__==750`): after the last MMA of a K-step, issue the
next tile's predicated global loads before FP32 scaling
(measured slower: BT=1 −7.7..−9.2%, decode −0.9%; see
`docs/research/SM75-QSA-PLE-S8TC.md`).

### 5.2 Routed gate/up stile (`k_moe_gu_silu_s8tc_stile`, `csrc/kernels_iq_w4.cuh:5184-5263`)

Work unit = (active expert × 16-row tile): `total_work = n_act·16`,
grid-stride persistent blocks. 8 warps decompose as
`wid_r` (row half) × `wid_gu` (gate/up) × `wid_k` (K-half:
kbx 0..3 vs 4..7), so each warp computes 32 rows × 256 K per tile
half. Tokens are processed in chunks of 8 (`m = min(8, cnt-chunk)`,
token ids staged in `s_tok[8]`).

Inner step `stile_kbx_mma_1x8` (:4599+, IQ4_XS branch :4604-4632,
Q4_K branch :4633-4662) per 256-block (`kbx`), 8 sub-steps of 32:

```
ls = low4(sl,sub8) | high2(sh,sub8)<<4          # 6-bit group scale code
dw = d * (ls - 32)                              # IQ4_XS; Q4_K: dw = d_sc*sc, dm = d_min*mn
v0 = LUT16(q[lane].x); v1 = LUT16(q[lane].y)     # 8 signed codes/lane/sub-step
xb0,xb1 = activation words (token = gid, gth and gth+4)   # zero outside chunk
id0..3 = mma_m16n8k32_s8(v0.x, v1.x, v0.y, v1.y, xb0, xb1)
acc[0..3] = fmaf(id, dw*ds.x, acc)  [- dm*ds.y for Q4_K]
```

Partials go to shared `s_g[2]/s_u[2][8][32]` (K-halves), summed,
then one warp per token applies `v = BF16(SiLU_bitexact(g)·u)`,
warp-reduces amax, quantizes to Q8_1 (`d = amax/127`, `ds.y = d·Σq`
via shuffle), and writes `inter_q8[token][blk]` (:5246-5259).
`#pragma unroll 1` on the kbx loop is load-bearing for STACK=0.

### 5.3 Routed down stile + pf_stile variants

Down stile (`csrc/kernels_iq_w4.cuh:5266-5337`): 32 tiles of 64 rows
per expert, K=512 only (2 kbx steps, `#pragma unroll`), 4 warps each
own 16 rows. Output is scattered per (token, slot):
`moe_part8[(tok·8+slot)·2048 + row] = acc · topk_w[tok][slot]`
— no atomics, each slot owns its row segment; the later
`k_moe_reduce8_shared_iq` (engine :2578) sums the 8 slots + shared
expert. Input activations are read by sorted position, weights by
row tile — the write side is the indexed one.

Pf_stile gate/up (:5341-5443) and down (:5446-5529) process worklist
tiles of ≤64 assignments: activations for the whole tile are staged
once per kbx into shared `sXq[64][65]` (+`sXds[64][9]`) and reused by
both gate and up (and by two 16-token subtiles per warp via
`stile_kbx_mma_2x8_smem`, :4868); absent subtiles are skipped
(`do0/do1`). Same tile math as §5.2 in FP32 via `silu_f32`.
Unreachable on sm_75 (§3.4).

### 5.4 GDN conv + recurrence (30 layers)

Conv (`k_gdn_conv1d_silu_fast_iq`, `csrc/kernels_iq_w4.cuh:2242-2294`):
one thread per channel (8192), history `h0,h1,h2` in registers,
rotated per token:

```
y_t = silu( w0*h_{t-3} + w1*h_{t-2} + w2*h_{t-1} + w3*x_t )   # FMA chain, BF16 store
```

State commit snapshots `h` after `commit_n` tokens (verify passes
`commit_n = accepted count` via saved preconv replay instead).

Recurrence (`k_gdn_recurrence_iq`, `csrc/kernels_iq_sm86.cuh:3023-3166`):
grid (32 vh × 16 vt) × 128 threads; thread owns `S[8]`
(v-row `v_local`, 8 K elems at `k0 = 16·k_lane`). **The state band
lives in registers for the whole call**: two `float4` loads at
entry, two stores at exit (plus optional backup snapshot for
verify rollback). Per 8-token chunk, q/k/v/beta/decay are staged in
shared (`s_q/s_k[8][128]`, `s_v[8][8]`); then per token:

```
kv   = Σ_k (decay * S[k]) * k_hat[k]        # warp shuffle-reduce over k_lane groups (xor 8,4,2,1)
delta = (v - kv) * sigmoid(beta)            # beta from ba[0..31], decay = exp((-exp(A_log)) * softplus(alpha+dtb))
for j in 0..7: S[j] += k_hat[j] * delta;  out += S[j] * q_hat[j]    # out warp-reduced, lane k_lane==0 writes BF16
```

q is L2-normalized × `1/√128` (`Q_SCALE`, :3060), k L2-normalized;
heads are reordered (`kh = vh & 15` mapping, :3037). The chunk-64
WY Schur-complement prefill path exists for other architectures
(engine :2120-2133) but is compiled out on sm_75 (`disable_wy`).

### 5.5 QSA: store, score, select, attend, merge

Store (`k_qsa_qkv_rope_store_kv_iq`, `csrc/kernels_iq_sm86.cuh:2231+`,
launch grid(B,25)×256): applies Q/K RMSNorm, RoPE (64 dims),
writes K/V into per-layer caches `[max_seq, 2, 256]` in the active
KV mode (BF16 template 0 / INT8 1 / INT4 2, with FP16 scales for the
quantized modes — `d_k_scales/d_v_scales`), quantizes indexer Q to
S8 (`idx_q_s8[B,4,128]` + scales), and accumulates the live tail
(≤3 tokens past the last complete group of 4) for `k_qsa_idx_tail_commit`
(1 block × 128, prefill only; verify defers to commit).

Score (`k_qsa_idx_score_s8tc<BT>`, `csrc/kernels_iq_sm86.cuh:1957+`):
grid over score splits × 128 threads; per warp 8 groups/iteration.
Activations (indexer Q, 4 heads × 128) are loaded once into
registers (`a_reg[MT][4][4]`); group keys stream from
`idx_k_grp[g]` (128 int8). 4 K-steps of `mma_m16n8k32_s8` per group
batch, then `score[q,g] = Σ_h relu(dot_h · q_sc_h · k_sc_g)` — the
per-head ReLU products are shuffle-summed across the 4 lanes holding
the heads (xor 4, 8), masked to `-1e30` beyond each query's causal
group bound.

Select (`k_qsa_topk_512grp_iq`, :2105+): one 512-thread block per
query. If `valid_g ≤ 512` the selection is identity; otherwise a
255-bin histogram over positive scores finds the threshold bin,
then a gather pass emits exactly 512 group ids (shared
` s_topk[512]`, histogram `s_hist[256]`).

Attend (`k_qsa_gqa8_f16tc_iq<mode>`, `csrc/kernels_iq_w4.cuh:1995+`):
grid (B, 2 KV heads, 16 splits) × 128. Item list = selected groups
×4 tokens followed by the ≤3 tail tokens (dense prefix when no
selection). Q (256 dims × 8 heads per KV head) is scaled by
1/16 ≈ `0.0625` into shared FP16; K/V tiles of 16 tokens are staged
in shared (`sK/sV[16][264]`, padded stride), dequantizing INT8/INT4
KV on the fly with packed half2 converts. Scores use
`mma_m16n8k8.f16` (via the sm_75 adapter, 2× per k16) into shared
`sS`, online-softmax partials `(m, l, O)` per split are reduced by
stage 2 (`k_qsa_splitkv_stage2_gate_q8`, `csrc/kernels_iq_sm86.cuh:2908+`):
`out = σ(gate) · Σ_sp exp(m_sp − m_max)·O_sp / Σ_sp exp(m_sp − m_max)·l_sp`,
then BF16 store + optional Q8_1 quantization.

### 5.6 PLE lookup + dilated conv (layer 1)

Lookup (`k_ple_iq4_nl_lookup`, `csrc/kernels_iq_sm86.cuh:1905-1947`):
grid (B, 16 heads) × 128 threads (one per dim). Hash per head:
`mixed = t0·m0 ^ t1·m1 (^ t2·m2 if h≥8)`, `row = mixed mod vs[h] +
off[h]` (t1/t2 are previous-token ids, EOS-forced). The row's 4
IQ4_NL blocks (32 values each) are read from the zero-copy UVA table;
`val = scale · LUT16[nibble]` → BF16 embedding `[B,2048]`.

Then key/value projections (dense BF16 matmuls), grouped RMSNorms,
gate streams (σ(gate)·value), and `k_ple_dilated_conv_add_iq`
(grid 32 × 256, `csrc/kernels_iq_sm86.cuh:3293+`) adds the gated PLE
into the 8192-wide hyper stream with a dilated depthwise conv
(history state `[9,8192]`). Prev-token commit is a 1×32 kernel
(prefill) or part of verify commit.

### 5.7 DFlash2 verify path

Draft generation (`dflash2_draft_body`, `csrc/engine_iq.cu:2671+`;
kernels in `csrc/kernels_dflash2.cuh`): 5-layer drafter over the
8-token block with sliding-window attention (window 2048,
`k_dflash_ctx_kv_store` :327, `k_dflash_block_qknorm_rope` :381,
`k_dflash_sliding_attn` :450), grouped conv (`k_dflash_grouped_conv`
:151), SwiGLU (`k_dflash_swiglu` :563), and a top-16 LM head
(`k_dflash_lmhead_topk16_stage1_*` :604+, stage2 :716). Target taps
at layers {20,24,28,32,36} are captured during verify
(`k_df_capture_tap_iq`, engine :2082) and gathered at commit.

Verify = target `forward_target_body(T=8, is_verify=true)` (§3.3)
with per-row state **saved but not committed**: GDN qkvz/ba saved
per layer (`d_gdn_qkvz_save`, `d_gdn_ba_save`), QSA index raw saved
for the tail commit, PLE gated value saved (`d_ple_gvn`). Acceptance
runs on host (greedy compare against `verify_ids`, or exact
rejection sampling at temp>0 via `q4_sample::build_sample_dist`,
`csrc/engine_iq.cu:3300+`). `commit_verify_state_body` (:2982+)
then replays only the accepted prefix: fused all-30-layer GDN
commit (`k_gdn_recurrence_commit_all30_iq`, grid (32,16,30)),
conv commit, PLE dilated-conv commit + prev commit, QSA
index-group commit (and KV compact commit on the tree path), with
the drafter-context commit overlapped on `stream_aux`.

## 6. Direct answers (from code)

**SK4 arrangement.** Intra-CTA split-K only: one CTA owns one
16-row output tile; its 4 warps stride over K-blocks
(`blk = wid; blk < n_blks; blk += 4`, `csrc/kernels_iq_w4.cuh:905`).
Partials stay in registers and reduce through a 2048 B shared array
(`sm[4][16][8]`) — no global workspace, no atomics. The
global-partial variants (`sk8x4_part`, `sk2x4_part`) exist for the
hyper-connection injectors but are separate kernels with their own
reduce kernels; the main dense SK4 path never touches global
partials. BT (rows per MMA group) is 1/2/4 by batch size.

**GDN state residency.** Registers. Each recurrence thread loads
its 8 state floats once (`float4`×2) at kernel entry, updates them
in registers across all B tokens of the call (8-token shared staging
only for q/k/v/beta/decay), and stores once at exit
(`csrc/kernels_iq_sm86.cuh:3044-3056, 3161-3165`). Global traffic is
one state read + one write per (value-head, v-tile) block per
forward call; the B>64 cost is the serial token loop, not state
traffic. Conv state (3 values/channel) is likewise register-resident
across the B loop (`csrc/kernels_iq_w4.cuh:2253-2293`).

**IQ4_XS LUT decoder.** `get_int_from_table_16`
(`csrc/ggml_iq_common.cuh:166-183`): the 16 signed table values
{-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113} are
packed into four `uint32` immediates (zero global traffic); eight
nibbles of one code word are expanded with two rounds of
`__byte_perm` (selector `0x32103210 | sign-bits>>1` handles the
second nibble pair), producing two packed int8×4 words. Dense s8tc
tiles store the group scale already folded (`dw = d·(ls−32)` at
repack time, `csrc/kernels_iq_sm86.cuh:167+` IQ4_XS branch); routed
stile tiles keep `d/sh/sl` separate and fold per subgroup at runtime
(`csrc/kernels_iq_w4.cuh:4612-4615`).

**Routed types in R1 (UD-IQ4_XS).** Gate/up experts: IQ4_XS (23),
down experts: Q4_K (12) — verified in the GGUF header and in the
pack meta (`[gate_type, down_type, …]`,
`tools/pack_gguf_iq.py:473`). Trace prose that calls both "IQ4_XS"
is wrong for down; the down kernel instantiation is
`k_moe_down_s8tc_stile<12>`.

**What blocks prefill chunk > 64 on sm_75.** In order of appearance:
(1) init clamp `pf_chunk=64`, env range 1..64
(`csrc/engine_iq.cu:880-891`); (2) forward entry guard
`B > pf_chunk` exit (:1997); (3) `matmul_iq` exact-dispatch exit for
any non-exact shape (:722-725) — the cuBLAS/worklist prefill fallbacks
below it are compiled but unreachable; (4) scratch sized by
`C = max(pf_chunk, max_verify_T) = 64` and
`exact_max_B = max(max_verify_T, 64)` (:1600, :1613+): activations
`d_hyper/d_normed/d_q8_2048/d_gdn_qkvz`-class buffers, Q8 staging
(`d_q8_8192/256/4096/512`), MoE routing arrays — all would need
resizing; (5) no batched GDN prefill on sm_75: WY is disabled
(`disable_wy`, :822; guard :2120) and the serial recurrence is the
only sm_75 path, so larger chunks would still serialize tokens
through it. The pf_stile MoE worklist kernels themselves accept
arbitrary tile counts — the blockers are the guards and buffers
above, not the MoE math.

## 7. Invariants

- **Gate A parity**: on the exact path, nospec and DFlash2-verify
  produce identical tokens (0-diff greedy; exact rejection sampling
  at temp>0). Any kernel change must preserve per-token FP32
  accumulation order, Q8_1 rounding and BF16 stores bit-for-bit.
- **64-bit KV/index offsets**: all KV and index element offsets are
  `size_t`/`int64_t` (`docs/research/SM75-KV64-AUDIT.md`); positions
  and counts stay `int` bounded by `max_seq`.
- **Zero spill/local**: every hot kernel above reports STACK=0,
  LOCAL=0 (CUDA 12.8.1 resources); launch bounds are load-bearing
  (e.g. gate/up stile `(256,3)` + unroll-1 keeps the frame at zero).
- **Byte-exact pack**: `.q4iq` keeps GGUF quantized bytes except the
  listed BF16 conversions (embed, output-HC down/up, PLE
  key/value/conv, indexer concat) and expert-blob regrouping; dense
  s8tc repacking and routed stile repacking are lossless
  permutations/foldings of scales, verified by token-identical runs.
- **sm_75 dispatch fence**: `B ≤ 64` prefill chunks, `T ≤ 8` linear
  verify, no tree spec, no WY, no cuBLAS fallthrough — any new path
  must be reachable through `matmul_iq`'s exact dispatch or not at
  all on this architecture.
