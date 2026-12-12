# Offline weight layout and prefill on TU102

**Decision record · qwen4-fast-sm75 · Quadro RTX 6000 · CUDA 12.8 · 12 December 2026**

## 1. Decision

Keep the existing compact expert representation and packed S8 Tensor Core baseline. **First increase the number of prompt rows that can reuse an expert tile.** Then compare two consumers of the same bytes and a paired gate/up mapping. Serialize a new layout only if it changes steady-state work or enables contiguous TP2 reads. Moving today's permutation from startup to disk alone has **1.00× steady-state benefit**.

The most promising exact experiment is a 128/256-row *layer-local* prompt path with a stable expert work list. The most useful alternative for small counts is a four-lane DP4A dot on the existing packed fragments. Leave linear verify at eight rows and protect decode. A second full expert copy would cost 16.25 GiB. Replacing just the 20 × 2³⁰ weights of IQ4_XS gate/up codes with signed bytes adds 10 GiB before any metadata changes.

### What the evidence supports

| Question | Finding | Consequence |
|---|---|---|
| Which model geometry? | [Qwen config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) and the pack study agree on 40 target layers × 256 routed experts, top 8, hidden 2048, expert intermediate 512. The 10,240 resident entries corroborate this. | 512 is the intermediate width for this checkpoint. Read dimensions and routing from the manifest. For a 512-expert variant, recompute the model below. |
| Which hardware limit? | 72 SMs, 672 GB/s peak GDDR6, 65,536 32-bit registers and 32 resident warps per SM. [NVIDIA's Turing guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html) specifies **96 KiB** unified L1/shared per SM, split 64/32 or 32/64 KiB. | 64 KiB is the maximum shared allocation per SM. Large shared tiles trade away L1 capacity. |
| Is the reference matched? | Supplied README reports IQ4_XS 2K/4K means of 1345.8 / 105.6 tok/s nospec and 1338.7 / 138.4 linear. Its one-card llama.cpp IQ4_XS cell is pending the second GGUF shard. Cyber-Q4_K_M measured 2095.2 / 67.5 in llama.cpp versus 882.1 / 90.4 nospec here. | Treat 2211 and 1.92× as supplied targets without matched receipts. Cyber is a separate fine-tune. 2211/1339 = 1.651×, requiring **39.44% less wall time** or about 1.21 s saved per 4096 tokens at those rates. |
| What is resident? | R1 file 19.170 GiB, routed weights 16.250 GiB, dense raw/packed 0.156/1.902 GiB. All experts resident in the 4K run. Embedding and PLE access host memory. | Track actual free bytes and peak allocation. File size and Ready VRAM differ. |
| Is S8 still to be enabled? | R1, 2116 tokens, dense DP4A → S8TC gave 595 → 1348 prompt tok/s, 143.0 → 201.7 speculative and 101.6 → 105.3 nospec. Routed dispatch is separate. | This gain is already in the baseline. The 2116-token acceptance of 2.91 differs from 2.067 in the synthetic 4K run. |

**Evidence boundary.** Stand results below come from the supplied project documents. Public source links describe the versions visible during review. No matched competitor binary, raw profiler trace, local engine checkout, CUDA compiler or TU102 was available for fresh GPU measurements. New estimates are analytic scenarios. Host-side permutation checks are specified in section 4. No inference speedup is claimed from those checks.

## 2. Where time can be recovered

The 4K study used build `95fc832d`, 4096 synthetic prompt tokens, 32 generated, 65,536 INT8 KV slots, chunk 64, forced S8TC, UVA embedding, 250 W and sampled 1275–1620 MHz. Nospec measured 1328.4–1329.3 prompt and 105.5 decode, linear 1321.1–1324.8 and 142.7–142.9. Ready used 19.35/19.63 GiB. A separate trace summed 3846.7 ms of nospec GPU kernels. Overlap, profiling overhead and differing window boundaries prevent treating that sum as elapsed time.

| Observed region | Measured duration | Interpretation |
|---|---:|---|
| Dense packed S8TC | 1392.65 ms whole nospec trace | 36.2% of summed kernels. Raw MMQ S8TC had zero calls. |
| Q5_K BT=4, SK4, BF16 store | 379.70 ms | Subset of dense. GDN QKVZ is Q5_K. Identify each call by layer before assigning it all to GDN. BF16 here describes output storage. |
| Routed gate/up, down | 842–848 and 382–385 ms whole runs | Approximate linear prompt cuts 788 and 355 ms. The R1 down matrix is **Q4_K**, even where trace prose calls both IQ4_XS. Verify the template ID. |
| QSA scoring/top-k/tail, INT8 attention, merge | 15.37, 231.50, 30.81 ms nospec | Gather and attention are fused. The score scan alone cannot close this gap. |
| Embedding widen, PLE lookup | 1.85, 2.74 ms nospec | Lookup median 4.1 µs nospec and 7.1 µs linear. PLE table load time is a different cost. |

At 1323 tok/s a 4K prompt takes 3096 ms. Using the linear cuts only as proxies, routed work is ~36.9%. Even eliminating those 1143 ms would leave ~1953 ms, above 4096/2211 = 1853 ms. This is a prioritization check subject to timing error. **Dense projections or other work must also improve** under this model.

### What llama.cpp actually offers on Turing

The following is a source-level candidate chain. It does not identify the kernels that produced a specific untraced number.

1. In [mmq.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/mmq.cu), `ggml_cuda_should_use_mmq` accepts supported types including IQ4_XS and returns true for available Turing MMA after eligibility checks. Earlier vector, backend and fusion dispatch still matter. The indexed path builds source/destination maps and tile descriptors via `ggml_cuda_launch_mm_ids_helper`. It can scatter quantized activations into compact expert rows or gather via the map. [quantize.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/quantize.cu) contains the Q8_1 preparation.
2. [mmq.cuh](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/mmq.cuh) selects D4 scale layout for IQ4_XS, supports MMA tile layouts and permits fused gate/up GLU for specific types. Alternating eight rows of up and gate pairs the two results in one thread. Whether the graph qualifies for fusion must be traced. [mma.cuh](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/mma.cuh) implements the Turing integer 16×8×16 operation with two 8×8×16 instructions. Double that for K32. Both engines have access to this arithmetic.
3. [gated_delta_net.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/gated_delta_net.cu) in the reviewed snapshot still marks chunked prefill as future work in the CUDA dispatcher. An [RFC](https://github.com/ggml-org/llama.cpp/issues/22967) is insufficient evidence of an active WY path. Check for graph decomposition, recurrent kernels and library calls on the actual revision.
4. The project already groups by expert, fuses SiLU and quantization, and has coalesced packed weight loads. The material differences to isolate are **physical microbatch size, reuse across token tiles, compact activation layout, same-lane pairing, and dense split-K policy**. Counting IMMA opcodes alone cannot rank them.

**Decisive comparison.** Pin both commits, GGUF shards and tensor hashes, same token IDs, context, KV encoding, GPU placement, attention options, logits requested, cache reset and generation length. Compare nospec first. Record llama.cpp logical batch and physical `-ub` independently. Run 64, 128, 256, 512 at fixed prompt length, hold our current 64 as control, then add new sizes. Record actual rows at each operator. Profile MMVQ/MMQ, indexed sort and quantization, fused GLU, cuBLAS and dequantization, GDN state, attention and host gaps. Verify with SASS and CUDA launch correlation. Where supported, rebuild forced MMQ and forced cuBLAS separately and confirm the switch took effect. If limiting llama.cpp to 64 erases most of the gap, prioritize batching. If the gap persists, compare same-shape projection and state kernels using frozen inputs. Report residual unexplained time. No exact attribution is possible from throughput alone.

## 3. Expert fill predicts the useful layout

Let `M` be physical token rows, `N` output channels, `K` reduction length, and `c_e` assignments to expert e in one layer. Logical math is `Y = X Wᵀ`. The kernel places weights on MMA operand A and tokens on B. Define

```text
T8 = sum_e ceil(c_e / 8)
useful_fraction = sum_e c_e / (8 T8)
logical_expert_bytes = sum_e bytes_e * ceil(c_e / 8)
```

The last expression assumes one full weight traversal per eight columns. It excludes activation traffic and sector waste. A cache hit or register reuse can reduce DRAM traffic. For independent uniform top-8 sets across rows, marginal `C ~ Binomial(M,8/256)` and `E[T8] = 256 sum_{j≥0} P(C > 8j)`. The table uses ratio of expected totals. Real prompts have correlated routes.

| M | Mean rows/expert | Expected active experts/layer | Expected T8 | Useful columns | Model-wide logical expert MiB/token |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.031 | 8.0 | 8.0 | 12.5% | 520.0 |
| 8 | 0.25 | 57.4 | 57.4 | 13.9% | 466.5 |
| 16 | 0.5 | 102.0 | 102.0 | 15.7% | 414.2 |
| 64 | 2 | 222.4 | 222.5 | 28.8% | 226.0 |
| 128 | 4 | 251.6 | 256.6 | 49.9% | 130.3 |
| 256 | 8 | 255.9 | 361.0 | 70.9% | 91.7 |
| 512 | 16 | 256.0 | 623.1 | 82.2% | 79.1 |
| 1024 | 32 | 256.0 | 1136.0 | 90.1% | 72.1 |
| 4096 | 128 | 256.0 | 4208.0 | 97.3% | 66.8 |

A 4096-token prompt currently executes **65** target chunks because position 2051 splits it into 33 + 32. The 4096 row above is a synthetic GEMM case. At 64 the model predicts 226 MiB/token × 4096 / 672 GB/s ≈ 1.44 s at peak if all logical bytes miss, already above the ~1.14 s routed cuts. Thus the uniform all-miss model fails as a timing predictor. Capture real counts, cache traffic and cut boundaries. At 256 its logical traffic ratio vs 64 is 0.406, useful as an experiment design point only.

One expert has 1.0625 MiB gate/up plus 0.5625 MiB down. At M=1 the 520 MiB expert stream alone costs ≥0.81 ms if read once from GDDR6, versus ~9.47 ms total at 105.6 tok/s. That lower bound cannot establish the fraction stalled on memory. A single IQ4_XS weight read has ideal intensity `2M/(136/256) = 3.765M` ops/byte for dense reuse. Substitute actual rows per traversal for routed work. Peak bandwidth bounds one-token IQ4_XS at ~2.53 useful TOPS before activation and metadata overhead beyond the block. Arithmetic peak is a poor GEMV selector.

## 4. A reversible layout with two consumers

### Preserve the quantizer contract

The stock packer keeps quantized GGUF tensor bytes, rearranges expert blobs, converts selected embeddings/projections to BF16 and drops MTP. Define reversibility against the retained source tensor bytes. Archive the original shards separately if whole-GGUF restoration matters. Recipe suffixes such as Q4_K_M and Q5_K_XL describe mixtures. Select the packer from the tensor's actual GGML type. Use [block definitions](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) and [reference decoders](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c) pinned with the packer.

| GGML type | Bytes/256 | Reversible streams | Dot-product rule |
|---|---:|---|---|
| IQ4_XS | 136 | 128 code bytes, FP16 d, 16 high scale bits and 4 low-scale bytes | Eight groups of 32. Signed scale `s = six_bits − 32`. Expand via signed 16-entry IQ4_NL table, then scale integer dot by d, s and activation scale. |
| Q4_K | 144 | 128 code bytes, 12 packed scale/min bytes, FP16 d and dmin | Eight affine groups of 32. Retain the Q8_1 scaled sum for minimum correction. |
| Q5_K | 176 | Q4_K-style metadata, 128 low bytes and 32 high-plane bytes | Reunite fifth bits by logical K index. Unsigned 0…31 fits S8. Apply affine correction per 32. |
| Q6_K | 210 | 128 low bytes, 64 high bytes, 16 signed scales, FP16 d | Recenter six-bit code by 32. **Scale per 16**. Keep separate K16 dots even inside a K32 tile. |
| IQ3_XXS | 98 | FP16 d, 64 grid-index bytes, 32 sign/scale bytes | Preserve grid IDs, sign indices and group factors. Reorder fields by use, keep the canonical decoder. Simple three-bit sign extension is wrong. |
| Q8_0 | 272 | Eight blocks of FP16 d and 32 signed bytes | Native S8 payload with block scales. Useful control for removing LUT cost. |

Lossless has three separate tests. (1) Inverse pack restores each byte, including unusual scale bit patterns. (2) Decoded group values and integer dots agree. (3) Engine FP32 operation order, Q8_1 bytes, BF16 stores, routing and state agree. The first property alone says nothing about the third.

### Candidate layouts

| Layout | Capacity and expected use | Decision |
|---|---|---|
| Raw row-major superblocks | Minimal conversion. Excellent sequential K access. IQ4_XS payload starts at +8 with stride 136, so a uniform aligned 16-byte load is unsafe. | Keep as canonical source and raw DP4A control. |
| Current expert `stile` | Same bytes as raw. Each subgroup reads 32 adjacent `uint2` values. Four lanes share row metadata. | Default for eligible types. First compare consumers without touching storage. |
| Current dense 16×32 tiles | IQ4_XS 288 vs 272 B, Q4_K 320 vs 288, Q5_K 384 vs 352, Q6_K 448 vs 420, Q8_0 544 vs 544. | Keep where measured. Predecoded metadata saves integer work at a capacity cost. |
| Proposed 16×256 planes | Separate aligned payload from metadata. Optional lane permutation and paired gate/up. Same 2176 B for IQ4_XS or 2304 B for Q4_K. | Prototype as an in-memory transform. Compare to current mapping byte for byte before writing a second packer. |
| Fully expanded S8 | IQ4_XS code bytes double. S8 codebook values plus original scales are exact. A new uniform INT8 quantizer usually changes values. | Temporary hot dense tiles only if repeated reuse pays. All 30 × 2³⁰ weights of routed matrices alone need 30 GiB of byte codes. |
| Uniform INT4, e.g. group 128 | Symmetric FP16 scale adds 0.125 bits/weight, 4.125 bpw total. 30 × 2³⁰ weights → 15.469 GiB, only 0.781 GiB below R1 experts. | Separate quality experiment. Use original high-precision weights and calibration when possible. IQ4_XS indices cannot be reinterpreted as linear INT4. |

### Explicit IQ4_XS mapping

For each 16-output × 256-K panel, align the payload base to 128 B. Store 2048 bytes followed by 16 unchanged eight-byte headers, or place headers in a parallel slab with identical panel index. Use lexicographic outer order `[projection, expert, N-panel, K-panel]` within a shard extent. One 32-K group spans 256 bytes. For logical row `n` and K coordinate `k` within the panel,

```cpp
// Host reference. Inputs n in [0,16), k in [0,256).
unsigned g = k / 32, j = k % 16;
unsigned lane = 4 * (n % 8) + j / 4;
unsigned off = ((g * 32 + lane) * 2 + n / 8) * 4 + j % 4;
unsigned shift = 4 * ((k / 16) & 1);
unsigned src = n * 136 + 8 + g * 16 + j;
payload[off] |= raw[src] & (0x0fu << shift); // zero-init, serial reference
// inverse uses raw[src] |= payload[off] & (0x0fu << shift)
// copy raw[n*136 .. n*136+7] unchanged to header[n] and back
```

An actual packer copies each paired byte once. Each lane loads one word for row `lane/4` and one for that row +8. Low nibbles give four consecutive K values, high nibbles their K+16 partners. For paired gate/up, substitute eight gate and eight up rows for those two halves and apply the same substitution to metadata. A physical output tile of 16 then represents eight intermediate channels. Keep both projections of every channel in the same TP extent.

**CPU check performed.** All 4096 (offset, half-byte) pairs were unique. A Python model round-tripped 64 pseudorandom panels of 2176 bytes (seed 75) including unchanged header bytes. A separate enumeration of 65,536 four-index combinations verified the two-table choice below with low-three-bit selection. These checks cover indexing and lookup logic only. CUDA instruction selection, row orientation and output parity remain stand tests.

Q4_K uses the same destination function after unpacking its two 32-value halves per 64 codes. Do not copy its raw paired bytes as IQ4_XS. For Q5_K/Q6_K, emit low planes in the destination order and a separate high-bit stream indexed by the same logical positions. Pack four or eight high fields per byte with explicit little-endian bit order. Retain untouched per-row metadata. The 16×210 = 3360 B Q6_K panel would shift alignment by 32 B modulo 128. Separate its 3072-byte code plane and 288-byte metadata slab, aligning slab starts instead of padding every panel.

### Two consumers of those bytes

**S8 MMA.** For lane `l` use `r=l>>2` and `t=l&3`. Weight A holds row r, K=4t…4t+3. Activation B holds token r at those K values. Each lane receives row r and columns 2t, 2t+1. Reuse B for row r+8. Add K+16 into the same S32 accumulators only when the quantization group allows it. Zero-fill invalid token columns, execute the entire warp and guard stores. See [PTX ISA, matrix fragments and prmt](https://docs.nvidia.com/cuda/archive/12.8.1/parallel-thread-execution/index.html).

```cpp
// One native S8 step. Pass a and b as packed 32-bit words.
__device__ __forceinline__ void s8step(int &c0, int &c1,
                                       unsigned a, unsigned b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                 "{%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
}
// Per 16x8x32 group, reset four S32 regs before these four calls.
// s8step(c0,c1,a0lo,blo); s8step(c2,c3,a1lo,blo);
// s8step(c0,c1,a0hi,bhi); s8step(c2,c3,a1hi,bhi);
```

**DP4A singleton.** Same lane reads the same two words. Broadcast one token's pair of K words across the eight four-lane groups, then for each row do two signed `__dp4a` calls per lane. Sum the four lanes with `__shfl_xor_sync(0xffffffff, v, 1, 4)` and distance 2, using all lanes. Scale only the completed S32 group in its owner lane. Rotate owner work or compact outputs for stores. Preserve the existing K-half split and floating sum order. Eight live columns amortize MMA well. One live column still needs the entire warp's weight bytes and the DP4A alternative adds shuffles. Benchmark c=1,2,3,4 individually. A transposed GEMV copy earns its cost only if direct consumption fails on real shapes.

**IQ4_XS lookup probe.** Pack the 16 signed bytes in four little-endian words. For four indices compressed into a 16-bit selector, CUDA `__byte_perm` uses three selector bits per nibble. Plain PTX `prmt.b32` uses the high bit for sign replication, so mask explicitly. Compare the generated instructions to the existing decoder before adding a new path.

```cpp
__device__ __forceinline__ unsigned lut4(unsigned sel, unsigned t0,
        unsigned t1, unsigned t2, unsigned t3) {
    unsigned idx = sel & 0x7777u;
    unsigned lo = __byte_perm(t0, t1, idx);
    unsigned hi = __byte_perm(t2, t3, idx);
    unsigned bits = (sel & 0x8888u) >> 3;
    unsigned m = (bits & 1u) | ((bits & 0x10u) << 4)
               | ((bits & 0x100u) << 8) | ((bits & 0x1000u) << 12);
    m *= 255u;
    return (hi & m) | (lo & ~m); // candidate LOP3
}
```

This reference spends instructions expanding the mask. For the byte-paired panel, a cheaper trial derives it directly as `((word >> 3) & 0x01010101u) * 255u` for low codes and shift 7 for high codes. Form a selector from `z = word & 0x0f0f0f0f` or `(word >> 4) & 0x0f0f0f0f`, then `p = (z | (z >> 4)) & 0x00ff00ff` and `sel = (p | (p >> 8)) & 0xffff`. Compare a second offline variant storing consecutive nibbles for ready selectors. That variant shifts work to mask expansion. Keep whichever reduces total cycles including table registers. Reject if existing SASS already implements it.

## 5. Arithmetic selection and relevant prior art

| Path for one 16×8×32 output contribution | Native warp MMA count | Precision and limiting work |
|---|---:|---|
| Compact W4A8 → S8×S8 or W8A8 | 4 × `m8n8k16` | Baseline. Exact IQ lookup, Q8_1 groups, integer accumulate then FP32 scaling. W8 skips nibble work but costs more bytes. |
| W4A16 → FP16×FP16 | 4 × `m16n8k8` with FP32 accumulators | Decode to half2 in registers. FP16 scale rounding and replacing Q8 activations change numerics. Test on filled dense projections. |
| S4×S4 W4A4 | 2 × `m8n8k32` | Q4_K affine correction and A4 quantization needed. IQ4_XS is nonlinear. The 2× ratio applies to MACs per instruction, before packing and quality costs. |
| Exact linear W4A8 via nibble split | 4 × `m8n8k32` | Two planes plus recombination and sums. No nominal instruction-count advantage over S8. |

For a Q4_K group write `a=d·sc`, `b=dmin·min` and Q8_1 components `dx, u, sx` with sx the stored scaled activation sum. Reference form is `a·dx·dot(q,u) − b·sx`. For signed S4 `w=q−8`, exact algebra is `a·dx·[dot(w,u)+8·sum(u)] − b·sx`. **Keep the integer sum separate** when sx has independent rounding. Substituting `(8a−b)·sx` can lose parity. For signed byte u use `h=u>>4` (arithmetic), `l=(u&15)−8`, giving `dot(w,u)=16·dot(w,h)+dot(w,l)+8·sum(w)`. Precomputing sum(w) as int16 adds 2 B per 32 weights, 11.1% over Q4_K. Recombine before existing FP32 operations. S32 group dots are safe even at 32×128² = 524,288.

A more controlled FP16 experiment converts **unscaled integer** codes and Q8 bytes to halves exactly and accumulates one group in FP32 before reference scaling. Integer products and sums fit FP32, subject to hardware verification. This isolates unpack and HMMA scheduling from W4A16 quality changes. For linear centered nibbles laid out in bits 0–3 and 16–19, `(x & 0x000f000f) | 0x64006400` forms half2 values 1024+q. Subtract half2(1032) to get q−8. This LOP3-friendly trick does not evaluate IQ4_NL. Each K8 step needs two packed A words and one B word per lane, plus four FP32 accumulator registers. Stream fragments one step at a time. Avoid global FP16 materialization for single use.

| Implementation or paper | Portable technique | TU102 boundary |
|---|---|---|
| [Original Marlin](https://github.com/IST-DASLab/marlin), [vLLM compatibility](https://docs.vllm.ai/en/stable/features/quantization/) | Pre-permute weights and scale access for the consumer, interleave integer extraction with independent math, stripe tiles over SMs. | Original targets SM80+. vLLM documents Turing coverage for selected Marlin formats. Replace asynchronous copy with register loads plus shared stores, use two K8 HMMA steps per K16. Revalidate each quantizer. |
| [Machete design, mirrored README](https://github.com/daytona-jw/vllm4tiny/blob/main/csrc/libtorch_stable/quantization/machete/Readme.md) | Derive the offline B layout from fragment ownership, specialize by shape and conversion. | Hopper collective schedule has no direct port. Use warp-owned fragments and CTA barriers. |
| [BitBLAS](https://github.com/microsoft/BitBLAS), [Ladder, OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/wang-lei) | Search global, shared and register permutations jointly. Hoist transformations to the packer. | Constrain generated code to sm_75, native shapes, register limits and exact IQ decode. Reject unsupported instructions or hidden global conversion. |
| [LUT-GEMM](https://arxiv.org/abs/2206.09557) | Reuse activation-dependent table entries across many outputs for binary-coded weights. | Its binary decomposition differs from a 16-value weight decoder. Table build, shared loads and bank conflicts must beat S8 reuse. Low priority for R1. |
| [QServe](https://arxiv.org/abs/2405.04532) | Compute-aware reordering, register-level W4→S8 conversion and activation reuse. | Progressive quantization changes the checkpoint. Preserve GGUF scales and Q8_1 sums for the exact lane. |
| [llama.cpp MMQ](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-cuda) | Indexed Q8 preparation, MMA tiling, paired GLU, architecture-specific fragments. | Closest comparator. Distinguish runtime tile formation from persistent expert packing and verify actual dispatch. |
| [ExLlamaV2](https://github.com/turboderp-org/exllamav2), [EXL3](https://github.com/turboderp-org/exllamav3/blob/master/doc/exl3.md) | Mixed-width specialization and separate small/large M policies. Test temporary dequantization plus library GEMM as a large-M control. | EXL2 group permutations and EXL3 procedural trellis codes require their own decoders. No byte identity with IQ4_XS. |
| [TensorRT-LLM precision](https://nvidia.github.io/TensorRT-LLM/1.3.0rc7/legacy/reference/precision.html), [CUTLASS SM75 layouts](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/implicit_gemm_convolution.md) | Isolate preprocessing by kernel ABI. Compare compatible weight-only group scaling and bank-aware shared layouts. | A supported datatype in a library does not establish a TU102 binary or GGUF semantics. Use SM75 CUTLASS primitives or PTX as controls. |

No published speed ratio from a different architecture is used as a TU102 prediction.

## 6. Architecture audit and remaining opportunities

### Evidence ledger

| Status in supplied notes | Finding | Action |
|---|---|---|
| Measured, keep | Grouped `stile`, packed S8TC, linear graphs, auxiliary stream fork/join and accepted-prefix state replay already exist. | Preserve as controls. S3's older lack of speculation was superseded by S4. |
| Measured, rejected | L2 streaming experiment #17 measured 1.000×. Q5_K SK4 lookahead `f735ea5` slowed BT=4 by 1.8–2.3%, BT=1 by 7.7–9.2%, decode by ~0.9%. | Avoid repeating the same prefetch schedule. Fewer registers in BT=1 did not help. |
| Probe or static only | Architecture note compiled ten probes. Later QSA note reports LDS/LDSM tied for resident data. Raw IQ4_XS wide loads and IQ2_XS 4+4 live-range changes have static evidence. CUDA 13.5.1 introduced a rejected IQ3_S stack frame. | Retain CUDA 12.8 baseline. No inference gain follows from synthetic PRMT/FFMA overlap, wider loads or compile success. |
| Previously proposed | Cache hints, carveout sweep, match-any duplicate loads, INT4 ceiling, PLE staging, GDN chunking and layer split. | Revisit only against measured stalls. No evidence that every combination was run. |
| Compiled but unreachable | `*_pf_stile` activates above 64 outside verify. The sm_75 forward guard rejects those rows. | Isolate these kernels on replay first. Raising an environment variable alone cannot reach them. |
| New relative to supplied notes | Count-bucket DP4A on the identical packed panel, alternating gate/up row ownership, layer-local prompt expansion, split-K wave-count selection and boundary-aware TP packing. | Test as separate changes. The single-card exit audit remains persuasive for speculative instruction tweaks on the existing schedule. |

### Residency and tile budget

Use `Rwarp=256 ceil(32R/256)` 32-bit registers. Bound CTAs/SM by the minimum of register capacity, 32 warps, 16 CTAs and shared capacity, including allocation granularity. Validate compiled kernels with `cudaOccupancyMaxActiveBlocksPerMultiprocessor` and measured eligible warps. Static values below come from the audit at `77d2dc5`. The two numbers in the last column assume 32 then 64 KiB shared.

| Kernel | Threads | Registers/thread | Shared B/CTA | Max CTAs (warps) |
|---|---:|---:|---:|---|
| Plain gate/up IQ4_XS | 256 | 80 | 4128 | 3 (24) / 3 (24) |
| Plain down Q4_K | 128 | 64 | 96 | 8 (32) / 8 (32) |
| Prompt gate/up IQ4_XS | 256 | 117 → 120 allocated | 19200 | 1 (8) / 2 (16) |
| Prompt down Q4_K | 256 | 89 → 96 allocated | 18944 | 1 (8) / 2 (16) |
| Proposed paired gate/up | 256 | target 72–80 | ≤8192 | 3 (24) / 3 (24) |
| Proposed dense reuse | 128 | target 80–96 | 12288 | 2 (8) / 5 (20) |

Dense example for 32 tokens × 64 outputs × K64 uses two stages each of 2048 B Q8 codes plus 2560 B packed Q4_K tiles, leaving 3072 B of 12 KiB for activation metadata, padding and scratch. At 128 threads, 2048 output floats cost 16 registers/thread before S32 partials, A/B words, pointers and predicates. Q5_K raises weight storage to 3072 B/stage. A **single** stage is the control. Software staging on TU102 consumes registers and issue slots. No hardware asynchronous global-to-shared copy exists here.

- For the plain kernels, extra shared capacity buys no additional CTA. For the prompt kernels, compare preferred 100% shared with maximum L1 and record achieved residency. Above 48 KiB per block use dynamic shared with explicit opt-in. The 19,456 B example in OPT1/2 is a different kernel.
- With `ldmatrix.sync.aligned.m8n8.x1.shared.b16`, supply valid 16-byte aligned row addresses on **all** Turing lanes, duplicating lanes 0–7 via `lane & 7`. A candidate for eight 16-byte segments per 128-byte row is `physical_segment = logical_segment ^ (row & 7)`. For a fixed logical segment this distributes eight rows across eight bank quartets. Apply the inverse to producers and compare both reads and writes. Raw integer words may be cheaper via LDS.
- Use `ld.global.cg` for a measured single-use payload and `.ca` for reusable metadata only as controlled variants. TU102's 6 MiB L2 cannot retain an entire 416 MiB routed layer. Traverse consecutive token tiles of the same expert/output panel before unrelated panels. No persisting-L2 access window on sm_75.
- **New dense test.** Sweep split-K 1/2/4 at identical output precision. For grid size G and resident blocks b, compare `ceil(G/(72b))` scheduling waves and last-wave fill against extra partial traffic and reduction. This is a grid heuristic. Inspect SK4's actual intra-CTA versus inter-CTA ownership first. Do not equate its name with four global workspaces. Keep reference partial boundaries for exact tests. A different FP32 reduction tree belongs in the numerical-variant lane.
- **New gate/up test.** Pair rows in the same lane, keep the current two K halves, and exchange partials in shared memory before SiLU. A warp with gate and up for eight channels can reuse activation words. Compare shared transactions, warp synchronization, register lifetime, BF16 rounding and final Q8_1 bytes. Existing separate warps also parallelize gate and up. Pairing can lose that advantage.

### GDN without BF16 Tensor Cores

First time GDN QKVZ projection, convolution, recurrent update, saved inputs and replay separately. The Q5_K timing cannot establish that the state recurrence dominates. The config has 128-dimensional keys and values, 16 key heads and 32 value heads. One FP32 128×128 state per value head is 64 KiB. A full head would exhaust shared capacity before scratch.

**Exact candidate.** Audit whether the current recurrence already keeps a stripe across tokens. If state is repeatedly loaded, assign a warp eight value columns by 128 keys (1024 floats, 32 registers/lane), four warps per CTA, and walk 16/32/64 chronological rows. This gives 128 CTAs over 32 value heads at four warps per CTA. Try two warps per CTA to improve distribution. Reuse Q/K across stripes, preserve key reductions, FP32 state and per-step rounding. Enforce the same update order as the scalar oracle. If state already remains live, skip this experiment.

**Numerical candidate.** For the scalar-decay convention of [Gated Delta Networks](https://arxiv.org/abs/2412.06464), write a key-by-value state as

```text
S_t = α_t S_(t−1) + k_t u_tᵀ
u_tᵀ = β_t [v_tᵀ − α_t k_tᵀ S_(t−1)]
p(i,t) = product of α_(i+1) ... α_t
u_tᵀ + β_t sum_{i<t} p(i,t) (k_tᵀ k_i) u_iᵀ
     = β_t [v_tᵀ − p(0,t) k_tᵀ S_0]
```

Check gate convention, normalization and output timing against the engine. This unit lower-triangular system gives a chunk-WY route. Start at C=16 or 32. Form decay differences in FP32 log space, avoid dividing by tiny prefix products, solve in FP32 and update the carried state in FP32. Test FP16 K8 HMMA only on bounded QK/KK products first. At C=32, Q and K halves cost 16 KiB, one FP32 triangular matrix 4 KiB, U for 32 value columns 4 KiB, and a 128×32 FP32 state stripe 16 KiB, totaling 40 KiB before padding. Use smaller stripes or split kernels. Do not downcast unbounded state to half. Cross-check drift at every chunk boundary, long contexts and speculative rollback. Leave verify on recurrence. This route reassociates arithmetic.

### Attention, PLE and overlap

Keep the 2051 boundary, 16 ordered KV splits and 64-bit address arithmetic. At most 512 completed groups of four plus a live tail feed sparse attention. For INT8, 544 B per KV head/token × two heads × 2048 positions ≈ 2.125 MiB per full query working set before sharing. A new small test would reuse **identical selected group IDs across adjacent queries within a CTA**, measuring the intersection before implementing any cache. Preserve per-query score and reduction order. Overhead can exceed savings for divergent lists.

Mapped PLE reads use 16 history-dependent host rows. At 4.1 µs versus ~9480 µs/step, hiding a typical lookup saves ~0.04% of nospec time. Defer staging unless p95 exposed latency grows. If it does, fork a mapped-row gather once IDs and committed history are ready, overlap independent layer 0 work, then join before the first consumer. Double-buffer outputs and history, handle graph replay and rejected draft tokens. For TP2 compare duplicate mapped reads against one gather plus peer broadcast, including synchronization. Embedding widen has an earlier dependency.

## 7. TP2-ready storage and communication

Keep `.q4iq` readable by old loaders. Prototype a disposable little-endian sidecar with independent extent records. Existing consumers ignore it. A future primary format can embed the same directory under a new version. No rank IDs or pointers in payloads.

```text
header   magic, major/minor, endian, source_SHA256, quant_schema_hash,
         permutation_version, directory_offset_u64, record_count_u64
record   tensor_id, layer, expert_range, projection, ggml_type, layout_id,
         logical_N/K, n0,n_len,k0,k_len, head_map_id, group_K, panel_N/K,
         plane_offsets_u64[], lengths_u64[], pitches_u64[], valid_tail,
         payload_checksum, inverse_tensor_hash
```

Use stable projection IDs, explicit metadata encoding and permutation versions. Store directory coordinates in global units. Align extents to 4 KiB where useful and planes to 128 B. Do not align every tiny scale array to a page. Validate length, checked 64-bit products, non-overlap, complete coverage, group boundaries and hashes before mapping. On mismatch use the original pack. Allow runtime selection of multiple extents for one card and disjoint sets for two. A fragment permutation must never cross a legal cut.

| Matrix | Rank 0 / rank 1 | Required boundary |
|---|---|---|
| Expert gate and up [512,2048] | N=0…255 / 256…511 | Same channel range in both projections, local SiLU and Q8_1 groups of 32. |
| Expert down [2048,512] | K=0…255 / 256…511 | One complete GGUF superblock per row per rank. Store outer K-slab before N panels for contiguous reads. Sum FP32 partial outputs. |
| Full attention Q/K/V | Eight Q heads and one matching KV head per rank, head dimension 256 | Preserve GQA mapping, RoPE pairs and gates. Shard output projection along corresponding K. Keep KV, index and history ownership explicit. |
| GDN | Eight key and 16 corresponding value heads per rank if grouping agrees | Co-locate convolution, decay, recurrent state and replay. Verify fused QKVZ offsets. Replicate small controls initially. |

Replicate router decisions or broadcast one ordered top-8 list. A sum of rank-local weighted expert mixtures changes FP32 order. For an exact prototype, reproduce the original K partial boundaries and slot reduction, exchanging per-slot contributions if necessary. A rank-local down partial accumulated from zero and then added to another partial can differ from continuing a serial accumulator. Test before enabling. Bias and residual are applied once. If parity requires serial continuation, measure its cost separately.

**Link budget.** For two participants exchanging full partial vectors, one message per rank costs `α + M·2048·bytes/B_one_way` ignoring contention. With one attention/GDN and one MoE exchange across 40 layers, 80 exchanges carry 320 KiB/rank/token at 16 bits or 640 KiB at FP32. Per-slot FP32 MoE exchange increases just the MoE term eightfold. At an illustrative 40 GB/s each way and 5 µs latency, FP32 costs ~0.416 ms per single-token step or ~1.45 ms per 64-row chunk. At 12 GB/s and 10 µs it is ~0.855 ms or ~4.30 ms. These are assumptions, not measured link rates. Do not use bidirectional marketing bandwidth as one-way throughput.

Check topology, peer access in both directions, actual NVLink counters and warmed bidirectional latency/bandwidth at 4 KiB, 8 KiB, 64 KiB, 512 KiB and multi-MiB transfers. Compare peer copies plus local reduction with two-rank NCCL, in graphs and eager. Separate streams can overlap ready output stripes with remaining independent channels if the next normalization waits for completion. Compare with a contiguous layer split that transfers a hidden activation at a single boundary, and with independent replicas for throughput. For the resident R1 case, ideal decode with parallelizable fraction f and extra latency L is `T₂ = T₁(1−f/2)+L`. At 9.47 ms and L=0.416 ms, f must exceed 8.8% merely to break even. For heavy Q5/Q6, explicitly count avoided host traffic and newly resident experts.

## 8. Proposed experiments and decision thresholds

Engineering times are planning estimates for one CUDA engineer with a working stand. Speed ranges describe conditional outcomes against the current packed path. Regressions are possible in every cell.

| Rank | Prototype and control | Estimated effort | Decision criterion |
|---|---|---|---|
| 1 | Pin the matched llama.cpp run and collect per-layer `c_e`, T8, ID locality, DRAM sectors and critical-path ranges. Replay the same routed inputs for 64/128/256/512. | 2–4 days | No direct gain. If larger tiles do not reduce routed time per token by ≥15% including list building, investigate dense first. |
| 2 | Run isolated `pf_stile` vs plain, compact activation scatter vs direct gather, c≤8 vs >8 work lists. Then implement layer-local 128/256 prompt rows. | 4–8 days replay, 1–3 weeks integration | Aim 1.3–2.0× routed, ~1.09–1.23× prompt at f=0.369. Preserve 100% residency and unchanged decode dispatch. |
| 3 | Same bytes, same Q8_1 inputs. Compare DP4A for c=1–4, paired gate/up MMA and current stile separately. Add selector permutation only if instruction counts justify it. | 4–7 days | Require ≥5% win in selected buckets including dispatch, then measurable full-request improvement. If 20% of decode speeds up 1.10×, total is 1.019×. |
| 4 | Dense Q5_K QKVZ and Q8 controls. Sweep split-K, 16/32/64 token reuse and one/two stages. Include FP16 integer HMMA control and Q4_K S4 split only after correctness. | 5–10 days | 1.15–1.35× on a measured 30% share gives 1.04–1.08× overall. Limit the trial to Q5_K if only its counters support it. |
| 5 | Run TP2 extent round-trip and link microbenchmarks, then one sharded expert layer with real slot reduction. | 3–6 days for probe, several weeks for full runtime | Advance if compute savings exceed exposed link and synchronization time, or heavy-pack residency pays for the second card. No assumed 2× latency gain. |

**Integration constraint for rank 2.** A wider MoE batch requires reaching the same layer for all participating rows. Concatenating work from already completed chunk-major forwards cannot do this. Allocate a wider hidden/residual and routing workspace, run causal attention and GDN internally in ordered ≤64-row subchunks, then group all rows for that layer's MoE. Split the outer window at 2051. Check indexer commits, PLE history, token offsets, last-logit selection and graph scratch lifetimes. At 256 rows one BF16 hidden buffer is 1 MiB, an FP32 [256,8,2048] slot buffer is 16 MiB, and Q8_1 [256,8,512] costs 1.125 MiB. Keep split-KV scratch bounded by the inner chunk. Distinguish dynamic peak from Ready.

### Combined scenarios

For exclusive baseline wall fractions use `speedup = 1 / (1 − Σ fᵢ(1−1/sᵢ) + overhead_fraction)`. The following sensitivity analysis assumes 37% routed and 30% other dense, with the remaining 33% unchanged. Remeasure those shares before forecasting.

| Routed / dense local gains | Extra baseline time | Overall | From 1339 tok/s |
|---|---:|---:|---:|
| 1.30× / 1.15× | 2% | 1.12× | ~1495 |
| 1.60× / 1.25× | 2% | 1.22× | ~1630 |
| 2.00× / 1.35× | 0% | 1.36× | ~1816 |

Even the upper scenario misses 2211. To hit that target with only these two regions accelerated equally and no overhead requires ~2.43× local throughput. For decode, budget **1.00×** from prompt-only changes. A 10% duration cut across the approximate 2.27 + 1.171 ms routed work in a 14.51 ms linear window yields at most ~1.024× at fixed acceptance. Planning range for a successful small-count path is ~106–108 nospec and ~138–141 linear on the README workload. A regression in accepted tokens can erase this entirely.

### Reproducibility and promotion

1. Record hashes, compiler flags, ptxas resources, driver, clocks, power, ECC, actual SM/L2 properties, GPU topology, allocations, resident counts and graph mode. Run alternating AB/BA with at least five independent warm pairs, fixed token streams and private per-run logs. Publish paired median, range and bootstrap interval. Separate unprofiled timing from profiler replay.
2. Sweep M=1,2,4,7,8,9,16,32,63,64,65,128,256,512,1024,2048,4096 in standalone kernels. Include N/K=512/2048, 2048/512, 8192/256 and actual dense QKVZ. Use real routing plus singleton, skewed and filled controls. Count quantization, sorting, gathers, scatter, correction, partial merges and output casts. Report logical useful ops and actual DRAM bytes separately.
3. Bracket target forwards with embedding widen and graph correlations. Capture TTFT, prefill wall, target/draft/commit/replay, accepted tokens, p50/p95 step latency and time per committed token. Do not cut at the 65th PLE call. Query available Nsight Compute counters for sectors, DRAM bytes, bank conflicts, long scoreboard, eligible warps, active CTAs, tensor pipe and local traffic.
4. Test inverse bytes, single-hot K and row patterns, extrema, negative group scales, affine sums, shuffled expert slots, tail masks, nonzero offsets above 2 GiB and TP reconstruction. Require zero stack/local/spills, sanitizer success and unchanged sm_80 artifacts for sm_75-only changes. Run S3 serial comparisons through 2050/2051/2052/2116, plus 255/256/257 and 4096. Check eager and graph verify widths 1–8, partial rejection, stop, rollback and exact greedy IDs.
5. For altered math, record logit errors, route changes, acceptance, assistant and wikitext KLD/PPL vs BF16 and GSM8K-200. The R1 study's 197/200 and pairwise CUR→R1 KL 0.054/0.206 are historical controls. BF16-reference KLD was pending. Do not present pairwise scores as reference parity. Keep variants opt-in until their quality and speed gates pass.

```sh
# Stand commands for a standalone candidate with a correctness mode
nvcc -O3 -std=c++17 -arch=sm_75 -lineinfo -Xptxas=-v probe.cu -o probe
cuobjdump --dump-resource-usage ./probe
cuobjdump --dump-sass ./probe > probe.sass
compute-sanitizer --tool memcheck --error-exitcode 1 ./probe
compute-sanitizer --tool synccheck --error-exitcode 1 ./probe
ncu --query-metrics > metrics.txt
nsys profile --trace=cuda,nvtx -o routed ./probe
```

### Project evidence index

| Supplied document | Evidence used |
|---|---|
| README and SM75-REPACK-IQ4XS | Matched comparison status, pack anatomy, placement, 2116-token isolation, quality and startup. Dense GPU repack ≤0.2 s of ~15 s Ready. Expert load 9.0–9.8 s includes transfers. |
| SM75-ARCH-OPPORTUNITIES, SM75-QSA-PLE-S8TC, SM75-MOE-STILE-AUDIT | Probe scope, trace boundaries, rejected lookahead, actual expert dispatch and resource counts. [Project timing receipt](https://github.com/santarinto/qwen4-fast-sm75/blob/217b19f3c9ab0b8a6a737adfedf558702ff3e25c/benchmarks/sm75/qsa-ple-s8tc-4k-int8.json) identified by the audit. |
| SM75-OPT1-OPT2, SM75-CUDA13-AND-OPTIMIZATIONS, SM75-KV64-AUDIT | Alignment, compiler regression, wide offsets. |
| SM75-S3-OPT3, SM75-S4-LINEAR, SM75-S4-TREE | Chunk limits, exact state semantics and validation boundaries. Tree mode is outside this linear benchmark. |

**Adoption rule.** Retain one compact expert payload with shape-specific consumers. Add an offline layout ID only after measured end-to-end benefit or a demonstrated TP loading requirement. Retain the current exact path wherever the candidate cannot beat it at matched residency, quality and accepted-token count.
