# GLM-5.3-Flash on two sm_75 GPUs

This prototype keeps dense projections and the LM head on the GPUs. Variant F
caches routed experts in their original GGUF layout, runs each expert on its
assigned GPU and collects the results once per active rank per layer. It
restores top-8 order before summing. In a one-step trace, grouping reduced
expert result copies from 336 to 83. The strict 5+1, code and text checks passed.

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
