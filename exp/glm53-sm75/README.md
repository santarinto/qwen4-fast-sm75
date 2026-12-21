# GLM-5.3-Flash on two sm_75 GPUs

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
