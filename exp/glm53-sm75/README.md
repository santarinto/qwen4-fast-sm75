# GLM-5.3-Flash on two sm_75 GPUs

Start with the [native PP2 build, limits and frozen results](../../docs/GLM_S24.md).
The CPU probes below are diagnostic entry points. The earlier Python prototype
and standalone comparisons have separate build instructions and measurements.

## Native engine input probe (Q4SM-89)

The CPU branch of `qwen4_fast_iq` reads three Maya-S24 GGUF v3 shards in
split order and writes the input to block 0 as raw little-endian FP32
`[tokens, 4, 4096]` on stdout. It checks the split metadata, input geometry,
tensor bounds and overlap, then reads only the requested Q6_K rows.
The 512-token limit bounds diagnostic output to 32 MiB. It returns before
CUDA initialization. No Python, ggml or external inference engine is linked
into this path.

From the repository root, set `GLM_MODEL_DIR` to the three Maya-S24 shards
from `peasantsmith/GLM-5.3-Flash-Maya-GGUF` at
`6f6c6a8394c32f556c09bea0a06dce0b76a3dc37`. Use a fresh output directory.

```bash
out=$(mktemp -d)
export Q4IQ_ENGINE="$out/qwen4_fast_iq"
nvcc -O3 -std=c++17 --use_fast_math -arch=sm_75 -DQ4IQ_S24_PROBES -Icsrc csrc/engine_iq.cu -lcublas -o "$Q4IQ_ENGINE"
python3 -B exp/glm53-sm75/test_engine_input.py -v
"$Q4IQ_ENGINE" --glm-s24-embed "$GLM_MODEL_DIR"/GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf \
  --ids 154822,154824,154826,25062,287,25 > "$out/input.f32"
sha256sum "$out/input.f32"
```

Expected SHA-256 for those six IDs is
`dfb53fcd306ce1dd64a6bbe9b782d188c7d8ac00f093e65104d5fe30b7e32d81`.
The test uses `s24.Model` and `parity.Block.embedding` as the independent
Python reader and decoder. Without `GLM_MODEL_DIR` it runs synthetic tests
only. The probe does not validate the full model schema or shard identities.

## Native block-0 attention preparation

`--glm-s24-mhc` uses the same three paths and IDs. It reads the four F32
weights for the attention input, checks the two epsilons and iteration
count, and returns before recurrence. The original embedding probe still
reads only the Q6_K rows. Both commands run entirely on CPU.

Each output record contains 8,216 consecutive little-endian FP32 values,
in the order below. The native code matches the pinned AVX2 prefill reduction order to
keep Q8 rounding consistent across layers. Compare finite values elementwise
using `abs(actual - reference) <= atol + rtol * abs(reference)`.

| Field | Shape per token | atol | rtol |
| --- | --- | ---: | ---: |
| pre gate | 4 | 1e-5 | 0 |
| post gate | 4 | 1e-5 | 0 |
| comb after 20 Sinkhorn steps | 4 × 4, source then destination | 1e-5 | 0 |
| weighted read before RMSNorm | 4096 | 2e-6 | 2e-5 |
| attention input after learned RMSNorm | 4096 | 2e-5 | 2e-5 |

For the optional real-data comparison, set `LLAMA_CPP` to the source tree
of ggml-org/llama.cpp at `223a76a1f31bb95728a96ea5278a11c5f469a9c3`.
Use the same exported `Q4IQ_ENGINE`, `GLM_MODEL_DIR` and fresh output
directory as above. Only the test process loads the GGML CPU oracle.

```bash
cmake -S "$LLAMA_CPP" -B "$out/ref" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_AVX512=OFF \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DBUILD_SHARED_LIBS=ON
cmake --build "$out/ref" --target ggml-cpu --parallel 3
export GLM_MIX_ORACLE="$out/mix_trace.so"
c++ -O2 -std=c++17 -shared -fPIC -I"$LLAMA_CPP/ggml/include" exp/glm53-sm75/q8_ops.cpp \
  -L"$out/ref/bin" -Wl,-rpath,"$out/ref/bin" -lggml-cpu -lggml-base -o "$GLM_MIX_ORACLE"
python3 -B exp/glm53-sm75/test_engine_mhc.py -v
```

The test pins the six-token embedding digest and all four weight digests.
It compares a six-token batch and its final token in isolation, including
the pre gate and raw read exposed by the test-only `mix_trace` function.
Without `GLM_MODEL_DIR` the synthetic tests run without GGML.

The mHC probe stops before projections. All inference
measurements below belong to the Python prototype or external reference runs.

## Native block-0 Q projection

`--glm-s24-q` accepts the same ordered shards and token IDs and emits
`[tokens, 8192]` little-endian FP32. It quantizes each attention input
after learned RMSNorm into 16 Q8_K blocks and projects the original Q4_K
`blk.0.attn_q.weight` rows. The trace ends before convolution. It includes
no K/V projection, recurrent update or generation.

With the same CPU oracle and paths as above, run

```bash
python3 -B exp/glm53-sm75/test_engine_query.py -v
"$Q4IQ_ENGINE" --glm-s24-q "$GLM_MODEL_DIR"/GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf \
  --ids 154822,154824,154826,25062,287,25 > "$out/query.f32"
```

The real-data test checks the full 18 MiB Q tensor digest, then compares
the six-token and final-token results with GGML Q8_K quantization and
Q4_K dot products. One comparison uses the native normalized input to
isolate the projection. The other uses GGML's own mHC and RMSNorm.
Both require finite values with `atol=2e-5` and `rtol=2e-5`.

## Native block-0 recurrent attention

`--glm-s24-kda` runs the same CPU input path and processes IDs in order,
starting with zero history and scan state on each invocation. The four-tap
filters retain three raw samples per channel. Q and K are normalized per
head after SiLU. Q8_0 projections produce decay, beta and output gates.
The final Q4_K projection maps 8192 gated channels back to 4096.

Each token record contains contiguous little-endian FP32 arrays in order:
raw Q/K/V [3,8192], filtered Q/K/V [3,8192], gated scan [8192], projected
attention [4096]. A single final [64,128,128] state follows all records,
indexed by head, value and key. The trace stops before residual merge.

Rebuild the CPU oracle above to include `filter_trace`, then run

```bash
python3 -B exp/glm53-sm75/test_engine_kda.py -v
"$Q4IQ_ENGINE" --glm-s24-kda "$GLM_MODEL_DIR"/GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf \
  --ids 154822,154824,154826,25062,287,25 > "$out/kda.f32"
```

The test verifies all 15 recurrent attention tensor digests and compares
six causal steps plus a fresh single step against the same CPU GGML pin.
Equal absolute and relative tolerances are 2e-5 for projections into the
filters and filtered values, 1e-4 for state, gated and projected output.
The CPU trace does not measure GPU throughput or generate tokens.

## Native block 0 including the dense FFN

`--glm-s24-block0` runs both residual merges, FFN mHC/RMSNorm, three Q6_K
projections with Q8_K inputs and clamped SwiGLU after recurrent attention.
Gate values are capped at 10 and up values clipped to [-10,10]. Each token
produces three contiguous little-endian FP32 arrays in order: streams
after attention [4,4096], normalized FFN input [4096] and final block
streams [4,4096]. Each invocation starts a new causal sequence.

```bash
python3 -B exp/glm53-sm75/test_engine_dense.py -v
"$Q4IQ_ENGINE" --glm-s24-block0 "$GLM_MODEL_DIR"/GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf \
  --ids 154822,154824,154826,25062,287,25 > "$out/block0.f32"
```

Use the same rebuilt CPU oracle as for KDA. Run the input, mHC, Q, KDA
and dense tests together to check the embedding and all 26 block tensors.
Each of the three dense trace fields is compared against the independent
GGML path at `atol=rtol=1e-4`. This probe ends at the input to block 1.
The remaining blocks, output head and API generation are outside this probe.

## Native dense stack

`--glm-s24-dense` returns little-endian FP32 [tokens,3,4,4096]. Each row
contains the four residual streams after each of blocks 0, 1 and 2 in order.
Each layer owns its convolution history and scan state for this request.
The previous block's output is the next block's input for the same token.

```bash
python3 -B exp/glm53-sm75/test_engine_dense.py -v
"$Q4IQ_ENGINE" --glm-s24-dense "$GLM_MODEL_DIR"/GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf \
  --ids 154822,154824,154826,25062,287,25 > "$out/dense.f32"
```

Use the same pinned S24 model and test-only GGML oracle as for block 0.
The test checks tensor digests and compares every layer with an independent
GGML chain on six tokens and the final token alone. Prefixes of length one
and three must match the corresponding six-token trace byte for byte.
The stack ends before the first DSA and MoE layer.

## Native short layer 3 probes

Both commands run blocks 0–2 first. The limit is eight tokens, with a
fresh cache for each invocation. For this short causal prefix the indexer
would rank at most two complete groups out of a budget of 512. Every
complete group survives and the unfinished tail remains in order. This
allows attention over all past and current tokens, as in `block3.select`.
There is no long-context group selection on this path.

`--glm-s24-mla` runs the absorbed attention calculation and expert routing.
Each record contains the normalized query [1536], normalized latent KV
[512], attention projection [4096], FFN input [4096], logits [288], expert
IDs [8] and routing weights [8]. IDs are little-endian int32 and all other
fields are little-endian FP32. Selection uses the correction bias, while
weights use the original sigmoid probabilities.

`--glm-s24-block3` runs the eight selected experts and the shared expert,
then combines the result with the four residual streams. It reads only the
selected IQ2_XXS gate/up and IQ3_XXS down matrices from the checked shard
ranges. The shared expert uses Q4_K. Each record contains little-endian
FP32 routed [4096], shared [4096] and block output [4,4096] arrays.

```bash
python3 -B exp/glm53-sm75/test_engine_mla.py -v
python3 -B exp/glm53-sm75/test_engine_moe.py -v
"$Q4IQ_ENGINE" --glm-s24-block3 "$GLM_MODEL_DIR"/GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf \
  --ids 154822,154824,154826,25062,287,25 > "$out/block3.f32"
```

Use the same pinned model and GGML CPU oracle as for the dense stack.
The tests require exact routing IDs and elementwise `atol=rtol=1e-4`
for FP32 fields. These probes stop before block 4. The remaining trunk,
output head and server generation are not exercised.

## Native block 4

`--glm-s24-block4` continues from the four output streams of block 3.
It keeps a separate causal KDA history and reuses the router, shared
expert and eight selected experts with block 4 weights. Each token record
starts with eight little-endian int32 expert IDs and eight FP32 weights,
then follows the block 3 layout for routed, shared and final streams.
The short prefix limit stays at eight tokens.

```bash
python3 -B exp/glm53-sm75/test_engine_block4.py -v
"$Q4IQ_ENGINE" --glm-s24-block4 "$GLM_MODEL_DIR"/GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf \
  --ids 154822,154824,154826,25062,287,25 > "$out/block4.f32"
```

The independent GGML CPU reference checks the six-token request and a
fresh last token. It pins all 28 non-bank tensors and the slices selected
by the reference router. IDs must be exact. Float tolerances remain
`atol=rtol=1e-4`.

## Native block 7

`--glm-s24-block7` runs blocks 0 through 7 on CPU for up to eight IDs.
Blocks 5 and 6 each use independent KDA state and IQ3_XXS expert down
weights. Block 7 uses a separate MLA cache and the first IQ2_S expert
down bank. The engine emits three consecutive 98,368-byte block 4
records per token in layer order 5, 6, 7. This probe emits no logits.

```bash
python3 -B exp/glm53-sm75/test_expert_cpu.py -v
python3 -B exp/glm53-sm75/test_engine_block7.py -v
"$Q4IQ_ENGINE" --glm-s24-block7 "$GLM_MODEL_DIR"/GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf \
  --ids 154822,154824,154826,25062,287,25 > "$out/block7.f32"
```

The GGML CPU test pins the non-indexer base tensors and selected
expert slices at each layer for the same two requests as block 4.
It checks exact top-eight IDs and finite weights, routed, shared and
four-stream outputs with `atol=rtol=1e-4`. This short path does not
exercise long-context index selection.

## Native short forward and greedy token

`--glm-s24-trunk` runs dense layers 0–2 and sparse layers 3–44 on CPU.
Layer 45 is the optional next-token predictor and is excluded. The trace
contains 37 block 4 records per token (layers 8–44 in order) followed by
154,880 little-endian FP32 logits for the final position. The head averages
the four residual streams, applies weighted RMSNorm and projects with Q6_K.
`--glm-s24-greedy` runs the same forward and prints just the first maximal
token ID. Use complete shards for arbitrary inputs. Sparse test data only
covers explicitly verified embedding rows and selected expert slices.

```bash
python3 -B exp/glm53-sm75/test_engine_trunk.py -v
"$Q4IQ_ENGINE" --glm-s24-greedy "$GLM_MODEL_DIR"/GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf --ids 25
```

The pinned CPU test checks all trace fields and the entire logit vector
for token 25 against GGML. Router IDs and greedy ID must agree exactly,
with `atol=rtol=1e-4` for floats. This does not test GPU execution.

## One-turn CPU chat smoke

The complete forward accepts 16 positions. Adding `--tokens 2` after the
greedy ID list limits the prompt to 15 and feeds the first result through
the same KDA states and MLA caches. The older layer probes retain their
eight-position guards. All four-token groups fit in short attention.

```bash
python3 -B exp/glm53-sm75/test_engine_chat.py -v
```

The test uses `tools/serve.py`'s shared handler on an ephemeral loopback
port with `S24Context`. The CPU worker launches the native engine once per
request. Only a single ASCII alphabetic word (at most 32 characters),
low reasoning effort, nonstreaming greedy chat and one or two tokens are
supported. The GGUF tokenizer uses the pinned chat template with Jinja2.
This is a local integration test. It does not register a model in a
running service or route traffic through the stand's gateway.

For `POST /v1/chat/completions` the fixture sends `Hi` with temperature 0
and two tokens. The rendered 13 IDs end in `<think>`. The GGML CPU oracle
selects 154842 (`</think>`), then 9703 (`Hello`) on the extended prefix.
The test checks both IDs and visible text. The shared handler's default
timing fields are placeholders for this worker.

## Existing prototype

This prototype keeps dense projections and the LM head on the GPUs. Variant F
caches routed experts in their original GGUF layout, runs each expert on its
assigned GPU and collects the results once per active rank per layer. It
restores top-8 order before summing. In a one-step trace, grouping reduced
expert result copies from 336 to 83. The strict 5+1, code and text checks passed.

## Reference build

The CPU oracle and probes are built against an external llama.cpp checkout.
The tested reference is `ggml-org/llama.cpp` `1.1.1-dev` (ggml `1.2.0`),
commit `ab5ff2f` as recorded in the build metadata (`LLAMA_COMMIT` /
`GGML_COMMIT`). That tree provides the GLM-specific GGML operators used by
q8_ops.cpp: `ggml_swiglu_clamp`, `ggml_argsort_top_k`, `ggml_scale_bias`,
`ggml_dsv4_hc_comb`, `ggml_dsv4_hc_pre`, `ggml_dsv4_hc_post` and
`ggml_gated_delta_net_ext`.

Select it before building (an older or unrelated checkout will not compile;
`build-ref.sh` checks for the required operators and exits with an explicit
error if they are missing):

```bash
export LLAMA_CPP=/path/to/llama.cpp
bash build-ref.sh
make q8
```

Exporting `LLAMA_CPP` keeps the same checkout for both commands. `build-ref.sh`
writes `.ref/bin`, and `make q8` uses the same `LLAMA_CPP` headers and links
`q8_ops.so` against those libraries.

## Short request

Both engines used the same three Maya-S24 shards, two Quadro RTX 6000 GPUs,
batch size 1 and greedy decoding without speculation. Five input tokens
produced six output tokens. Prefill produced the first, leaving five timed
decode steps. The six output IDs matched across engines.

| Warm run | Prefill (tokens/s) | Decode (tokens/s) |
| --- | ---: | ---: |
| E, one result per expert | 1.304 | 0.916 |
| F, grouped results | 1.451 | 0.987 |
| Standalone `strata-poly`, separate run | 13.46 | 9.45 |

E and F ran in two pairs with opposite order. The standalone engine uses a
different expert cache and expands some DSA matrices to BF16. Its source
is [Shale at 4794367](https://github.com/2954-ly/shale/tree/4794367988d74a29389d075eda0f5c6aa85a8fe5).
This branch contains only the prototype and its tests and documentation.

## Long coding sessions on standalone `strata-poly`

We replayed multi-turn reviews of this directory's source on the same hardware
and shards. GPU 0 ran layers 0–23 and GPU 1 ran layers 24–44, with 24 CPU
threads available for expert work. Each row shows medians of three warm runs
in rotating order, with zero prefix reuse and 128 generated tokens including
reasoning. TTFT measures elapsed time from submitting the prompt to receiving
the first token. Decode covers the remaining 127 steps.

| Input tokens | TTFT (s) | Prefill (tokens/s) | Decode (tokens/s) |
| ---: | ---: | ---: | ---: |
| 2,107 | 21.00 | 100.6 | 11.95 |
| 8,215 | 55.02 | 149.5 | 11.95 |
| 15,549 | 98.49 | 157.9 | 11.51 |

In one follow-up, the engine reused 15,676 tokens and read 51 more. TTFT
was **2.28 s** and decode reached **10.82 tokens/s**. The CPU handled 14,628
of 59,808 routed expert assignments across the new input and decode steps.

F has no long-context measurement here. The standalone engine produced
different greedy continuations across repeats at every length. Responses
addressed the task but included mistakes such as selecting 16 experts when
the test required eight. We did not score coding accuracy.

## P1 expert placement on standalone `strata-poly`

**Profiled Freeze improved decode by 20–22% over vanilla Freeze** on two
held-out coding prompts. Both fixed placements used 2,173 expert slots on
GPU 0 and 2,192 on GPU 1, with identical quotas for each slot size. The
profile prioritized experts used most often on six separate coding tasks.
This result applies only to the standalone Shale build above.

For each prompt we recorded each mode's greedy predictions and fed back the
same fixed continuation IDs in every mode. This kept the input history
identical even when predictions differed. We measured 47 decode steps after
the first prediction, with batch size 1 and speculation disabled. Each rate
is the mean of two runs in opposite mode order on the same Maya-S24 shards
and two Quadro RTX 6000 GPUs. Warm repeats reused all but the last input token.

| Input tokens | Prefix | Vanilla Freeze (tokens/s) | Profiled Freeze (tokens/s) | Gain | Dynamic (tokens/s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8,215 | Full input | 8.56 | 10.46 | +22.1% | 9.55 |
| 8,215 | Warm repeat | 8.49 | 10.40 | +22.4% | 13.27 |
| 15,549 | Full input | 8.59 | 10.31 | +20.0% | 12.90 |
| 15,549 | Warm repeat | 8.42 | 10.25 | +21.8% | 13.72 |

Gains use unrounded rates. Dynamic could resize its cache and was fastest on
both warm repeats. Within each Freeze mode, full input and warm repeat
produced bit-identical logits, ordered expert IDs and routing weights.
Across the two Freeze modes, greedy predictions first differed at token 5
on both prompts. This test measures throughput on a fixed continuation.
It does not establish answer quality or a cumulative speedup over variant F.

## Two-rank SM75 acceptance backend

Build from the repository root. The separate CUDA translation unit uses
explicit FMAs for the GGML reductions and precise division and square roots.

```bash
make -C exp/glm53-sm75 pp2
export Q4IQ_ENGINE="$PWD/exp/glm53-sm75/.build/pp2"
```

The PP2 backend requires two visible Quadro RTX 6000 SM75 GPUs with peer
access in both directions. Rank 0 embeds and evaluates blocks 0–23.
Rank 1 receives four streams via cudaMemcpyPeer, evaluates blocks 24–44,
projects the logits and selects the greedy ID. By default the host reads GGUF slices and submits kernels.
The optional grouped CPU lane computes cold experts from pinned weights.
Each GPU records its completed layers on device. For the 13-ID prompt
and two generated tokens the expected counts are 336 and 294.

Use `pp2_gateway.py ENGINE SHARD1 SHARD2 SHARD3` under the stand's GPU
lock in a clean detached checkout with the test port available. It serves
the shared chat handler on loopback, defaults to port 18092, and terminates
between requests on a local `stop.request` file or after the test window.
The PP2 context always selects `--glm-s24-pp2`. The engine must be a regular,
executable native ELF image within the bounded size limit. `native_revision`
is the checkout revision and `expected_binary_sha256` is the digest read from
`ENGINE` at startup. The worker spawns lazily on the first `GEN` (and only
when recovering); acquisition is nonblocking and rejects FIFOs, other
nonregular files, permission changes, short reads, growth, and oversized
images. Every spawn copies the verified source bytes into a sealed Linux
memfd (mode preserved; write, grow, shrink, and further-seal changes denied),
rehashes the sealed image against `expected_binary_sha256`, and executes that
immutable image through an inherited `/proc/self/fd` descriptor before
writing `GEN`. Rename or same-inode overwrite of `ENGINE` after hashing
cannot substitute the launched bytes. Before `GEN`, the live child's
`/proc/PID/exe` device/inode must match the sealed image and its bounded
digest must match the configured SHA; only the startup transition from the
known launcher image to the sealed image is waited for within a fixed bound,
and even the first pinned observation must fall before that deadline
(including equality) before transition completion is recorded. Later reuse
of a verified child is not tied to that launch deadline. Unknown images,
expired transitions, live digest mismatches and unavailable identity fail
closed before `GEN`. Identity failures reap only the owned child and never
replay the prompt. If termination/reap fails, the handle is retained and
further admission is quarantined until cleanup succeeds or shutdown reports
an explicit cleanup failure. The native reply is strictly one
newline-terminated line of the requested canonical decimal tokens; the
response deadline is rechecked after readiness and after reads and before a
complete frame is accepted, including whole and fragmented replies. Trailing
bytes already read, malformed or fragmented grammar, late complete replies,
and pending unsolicited output before another `GEN` are rejected and
clear/reap the worker. `/health` and `/v1/health` are HTTP 200 listener
liveness with `loaded=false` until a complete valid response from the
currently live verified child; `loaded` clears after errors, close or
detected exit. Each GET readiness inspection also checks the idle child
nonblocking for pending stdout bytes or EOF and treats poll failure as
failure, invalidating and reaping or quarantining exactly that worker and
reporting `loaded=false` with null running identity on both health aliases
and `/v1/models`; GET never spawns and prior completion snapshots remain
preserved. Discovery labels `expected_binary_sha256` separately from the live
verified `running_binary_sha256`. A completion preserves `native_revision`,
`binary_sha256` (the verified digest of the producing generation) and
`token_ids` even if that child subsequently exits. A checkout SHA alone does
not prove build provenance. Check those
fields and visible content against the checkout, executable and pinned chat
reference. Standard PP2 accepts 1–17 greedy IDs via
`--ids CSV --tokens N` or `GEN N CSV`. Prompt length plus N minus one
must fit 144 positions. A single ASCII English paragraph with basic
punctuation is supported at low reasoning effort. At most 36 complete
four-token groups fit, below the indexer budget of 512 groups. Causal
attention therefore includes every past and current position in order,
including the unfinished tail. Sparse group pruning is outside this limit.
The CPU backend retains its two-token limit. PP2 decode time covers all
N minus one steps. Optional CUDA profiling samples only the first step.

### PP2 long parity test

For an isolated 128-ID prompt and 17 outputs, use the CLI with
`Q4SM_S24_STATE_DUMP=states.bin Q4SM_S24_LOG_ROUTES=1` and capture
stderr in state.log. The dump requires a new file and is disabled for
`--serve`. Write the corresponding GEN request and space-separated
answer as two lines in long.wire. Rebuild the pinned CPU q8_ops.so
for the larger GGML graph arena and run
`python verify_pp2_long.py long.wire states.bin state.log SHARD1 SHARD2 SHARD3`.
It replays each candidate prefix causally and checks all 17 argmax IDs,
all routes, attention projections, latent caches and final KDA states.
Float atol and rtol are both 1e-4, or 2e-5 for raw convolution history.
Use complete S24 shards. The CPU oracle is for testing only.

### Layer-local decode experts

This section describes GPU expert parallelism with the CPU lane off.
The [grouped CPU profile](../../docs/GLM_S24.md) uses a separate dispatch path.

`Q4SM_S24_EXPERT_PARALLEL=1` requires LFU96, pinned STile staging,
COPY_LANE and GROUPED_DP4A. Prefill retains the existing layer split.
For dependent decode the layer owner resolves eight LFU accesses in
route order. Alternate misses start on the peer, with up to 16 backing
slots per layer on that GPU (2279 MiB extra per rank). Full peer storage
keeps new admissions at home. Each logical slot has one valid location.
Both ranks use positional reads on the same immutable shard. Only the
normalized input and the peer's unweighted outputs cross the link during
expert decode. The owner waits for the peer, sums in route order, then
adds the shared contribution. A later warm prompt can read an existing
peer tile directly. The parallel log counts decode activation and output
bytes separately from the ordinary PP boundary transfer.

### Packed Q4_K projections

`Q4SM_S24_Q4K_DP4A=1` opts into a four-warp kernel for PP2 Q4_K
projections, including combined KDA QKV. Each lane uses signed DP4A
on four unpacked nibbles and the corresponding Q8_K bytes. The scale
applies to the integer subtotal. The separate minimum correction, block
FMA order and eight-lane reduction follow the scalar path.
`Q4SM_S24_VERIFY_QKV=1` always compares against scalar Q4_K projections.
Use `test_pp2_q4k.cu` for host differential checks.

### Overlapping selected expert uploads

Set `Q4SM_S24_COPY_LANE=1` with pinned staging, STile and positive cache
capacity to use two extra device buffers per rank. Only confirmed misses
enter the copy stream. DMA completion gates host reuse and compute, while
pack completion gates device reuse. During the final missed down upload
the shared expert can run on the compute stream. Its output is added last
in the original order. On these layers the routed trace phase includes
shared projection time. Use the device timeline to measure overlap.

### Packed STile grouped expert dots

Set `Q4SM_S24_GROUPED_DP4A=1` with STile and positive cache capacity
to use packed signed byte dot products on cache hits. Each 128-thread
block processes one 16-row tile. IQ2_XXS, IQ2_S and IQ3_XXS retain their
original codebooks and per-group scales. The per-lane FP32 FMA sequence,
eight-lane reduction and ordered expert sum are unchanged. The default
path and GGUF misses use the scalar decoder. The CPU differential fixture
is `exp/glm53-sm75/test_pp2_dp4a.cu` (nvcc -std=c++17 -arch=sm_75 -Icsrc).

### Guarded mHC sum of squares

`Q4SM_S24_GUARDED_RMS=1` enables a block-wide FP64 reduction of the
original rounded FP32 squares in both PP2 mHC normalization stages.
The GPU uses the result only if the entire error interval rounds to
one FP32 mean. Otherwise thread zero recomputes the original sum in
index order. With `Q4SM_S24_LOG_IO=1` the guarded_rms lines report
total reductions and serial replays per rank. The default stays serial.
Use the standard build without fast math or flush-to-zero.

### Two-rank prompt pipeline

Set `Q4SM_S24_PIPELINE=1` to process prompt position p on GPU 0 while
GPU 1 finishes position p-1. Both ranks synchronize before the next
peer copy. The final prompt position drains before the first prediction.
Decode stays sequential. The default is serial. With `Q4SM_S24_PROFILE=1`,
the prefill line includes host wall intervals through device synchronization
and their intersection in milliseconds. These intervals include expert
staging and waits. They do not measure simultaneous kernel residency.

### Pinned host staging for expert misses

Set `Q4SM_S24_PINNED=1` with positive expert slots to read each missed
matrix directly into one of two pinned buffers per rank (3,211,264 bytes
each). The default remains pageable, blocking staging. Each buffer owns
a completion event recorded after its asynchronous H2D copy. Before the
next write to that buffer, the host waits on the event. All copies,
projections and STile packing remain ordered on the same default stream.
The other buffer allows the host to read ahead during a transfer.
Pinned allocation failures propagate to the caller.

With pinned staging, `h2d_call_ms` measures enqueue and event recording.
`Q4SM_S24_LOG_IO=1` reports reuse waits separately. Neither measures DMA
duration. `Q4SM_S24_VERIFY_GROUPS=1` additionally reads each pinned upload
back and checks its bytes before projection. Disable it for timings.
Compile the PP2 unit with `-DQ4SM_S24_NVTX` to mark host reads as
`s24.read0` and `s24.read1` in a separate CUDA and NVTX trace.

### Host staging diagnostics

Set `Q4SM_S24_LOG_IO=1` for per-request expert misses, bytes and
host timings by PP2 rank. This logs existing counters after timing ends.
Read time covers staging buffer resize, seek and read. H2D call time
can include waits for earlier GPU work. Neither counter isolates physical
bandwidth. Both ranks use the same host thread.

### Expert replacement policy

With positive `Q4SM_S24_EXPERT_SLOTS`, PP2 defaults to LRU. Set
`Q4SM_S24_CACHE_POLICY=lfu` to count each expert access per layer
across requests, including accesses before eviction. Equal counts
use LRU order. Counts do not age and reset on worker restart, so a
change in workload can keep formerly popular experts resident.
Both policies work with either layout and have no effect at zero slots.

### Resident STile experiment

PP2 uses GGUF rows by default. Set `Q4SM_S24_STILE=1` alongside
`Q4SM_S24_EXPERT_SLOTS=120` to test the tiled cache. With zero slots
the layout setting has no effect. The raw GGUF shards are unchanged.
For each miss the GPU computes the serial projection from the GGUF
slice and permutes its bytes into the cache slot. Subsequent grouped
hits consume tiled bytes. Both layouts have the same storage size.
`Q4SM_S24_VERIFY_GROUPS=1` makes a bitwise comparison with serial
GGUF computations. In tiled mode this diagnostic rereads the original
weights. Its extra transfers are excluded from the cache counters.
Disable verification for performance measurements.

The separate resident microbenchmark uses the raw-token-25 GGML
oracle and materialized expert ranges. With the pinned CPU oracle
available, build `libstile.so` from this directory, then run:

```sh
python stile_fixture.py --model-root "$MODEL" --trunk-dir "$TRUNK" --output "$RUN/fixtures"
python stile_inputs.py "$MODEL" "$TRUNK" "$RUN/inputs"
nvcc -O3 -std=c++17 --fmad=false -arch=sm_75 -I../../csrc stile_bench.cu -o "$RUN/stile_bench"
```

On the two-GPU stand inside GPULoc, the working directory for
`./stile_bench` is `$RUN`. All ten layer/device comparisons run before
timing. The sum is checked against the GGML oracle with absolute and
relative tolerances of 1e-4. Intermediate outputs and the sum must
match bitwise between layouts. Each TIME line reports milliseconds
per eight-expert group over 16 repetitions. Disk I/O, H2D and layout
conversion are excluded.
