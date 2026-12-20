# IQ Prefix Cache and delta-prompt reuse (Q4SM-74)

## Design

`--prefix-cache-slots N` enables a bounded, process-local cache of recurrent checkpoints. A checkpoint is eligible only at a positive 64-token boundary strictly before the end of the prompt.

> **Acceptance limitation:** this implementation does not snapshot/restore QSA attention KV into each slot. It preserves correctness by requiring the matching KV prefix to still be resident, so a divergent intervening prompt cold-prefills. If independent cached prefixes must survive arbitrary intervening requests, per-slot attention-KV snapshots (and their substantially larger memory budget) are still required. Lookup is an exact `int64` token-prefix comparison; hashes are not used as cache identity. The deepest matching checkpoint is restored, then the remaining prompt is prefilled normally. A miss starts from token zero. Divergent deeper checkpoints are invalidated after a hit, and slot replacement is LRU (same-position snapshots are replaced in place).

The cache deliberately does **not** copy the large QSA attention KV arrays. It tracks the exact prompt currently resident in those device tensors and permits reuse only up to the exact common-prefix length with that resident prompt. An intervening request that overwrote a divergent KV prefix therefore forces cold prefill; a matching resident prefix can reuse its checkpoint and recompute the suffix. TP2 applies this resident-KV limit on both ranks before choosing a common checkpoint. This is conservative in-place KV reuse, not attention-KV snapshot/restore. The pinned-host checkpoint contains:

- 30 GDN recurrent matrices and 30 GDN convolution states;
- PLE convolution state and previous-token pair;
- all 10 QSA indexer convolution tails;
- when the rank owns DFlash2, its full 2048-position K/V ring for each drafter layer.

This leaves KV dtype/layout (BF16, INT8, or INT4) owned by the existing engine allocation. No sm_75-specific tensor-core or new CUDA kernel is introduced. Snapshot transfers use the engine stream, so state saves follow the prefill and DFlash2 commit operations in stream order.

### TP2 safety

Each rank has its own cache and snapshots its own sharded GDN state. TP2 computes a **common exact checkpoint position** present on both rank caches before prefill. If either rank lacks that checkpoint (including pinned-memory allocation failure), both ranks cold-prefill. This prevents rank desynchronization. In DFlash2 mode, the drafter/cache snapshot belongs to rank 1; rank 0 snapshots only the recurrent target state it owns. Recovered TP2 prefill applies the same common-prefix rule.

### Memory budget

The default geometry uses FP32 GDN recurrent state and BF16 convolution/PLE/index tails. Sizes are computed by the host-tested `prefix_cache_slot_bytes()` layout helper (MiB = 2²⁰ bytes):

| Configuration | Approximate pinned host RAM per slot |
|---|---:|
| One full-state rank, DFlash2 enabled | 73 MiB |
| TP2 rank 0, 16 local GDN heads, no drafter | 33 MiB |
| TP2 rank 1, 16 local GDN heads, DFlash2 enabled | 43 MiB |
| TP2 pair combined | 76 MiB |

Actual allocation is printed at startup. If pinned allocation fails partway through, the cache keeps already allocated slots; if no slot succeeds, inference transparently falls back to uncached prefill. `0` disables snapshots and is the default for the HTTP server: `tools/serve.py` leaves the cache off unless `--prefix-cache-slots 4` is passed explicitly. The engine CLI accepts 0–32 slots.

### Server opt-in and limits

- **Use case:** one growing session (each request extends the previous prompt) can restore a recurring checkpoint and skip most of the shared prefill, reducing time-to-first-token.
- **Not a general KV cache:** QSA attention KV is not snapshotted or shared. Interleaved independent sessions, divergent branches and cold requests do not receive general prefix-cache hits.
- **Miss cost:** checkpoint snapshots are copied to pinned host RAM and can add latency on requests without a hit, so keep the default off unless the workload has a single growing prefix.
- Delta-prompt IPC remains enabled by default and is independent of this flag.

## Delta-prompt IPC

For persistent workers, the regular and TP2 engines advertise `CAPS delta_prompt`. The server computes the token-ID longest common prefix against the previous request and sends `GEN_D` (greedy) or `GEN_DS` (sampling) with only the suffix, the prefix length, and IEEE CRC32 over little-endian signed int64 token bytes. The engine validates both length and CRC before reconstructing the full prompt. A mismatch returns `ERR prefix_mismatch`; the server retries once with the full request. This transport optimization is independent of checkpoint hits: a valid delta may still cold-prefill when no checkpoint or resident KV is available. TP2 supports both greedy and sampling delta requests (`GEN_D` / `GEN_DS`); launch with `--no-sampling` for greedy-only, and select `--mode nospec` or `--mode dflash2`; streaming output from TP2 DFlash2 is emitted by verified blocks.

## Verification

### Host-only tests

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror \
  tests/prefix_cache_policy_test.cpp -o /tmp/prefix-cache-policy-test
/tmp/prefix-cache-policy-test
python3 -m unittest tests.test_serve_fastpath tests.test_serve_tp2 -v
```

The host test covers exact match/divergence, common TP2 checkpoint selection, LRU and invalidation, delta reconstruction and CRC32 wire compatibility. The Python suite covers server delta generation, mismatch retry, legacy worker fallback, and tokenizer suffix reuse.

### GPU parity and latency on 2× Quadro RTX 6000 (sm_75)

Use the same model, PLE, DFlash2 weights, CUDA 13.5.1 binary, prompt IDs, stop IDs, and generation budget for each A/B run. Use a multi-turn prompt file where later lines append a turn or branch after a shared prefix. First validate target greedy mode, then DFlash2; repeat with INT8 KV (required by the current TP2 path).

```bash
export CUDA_VISIBLE_DEVICES=0,1
set -euo pipefail
expected_prompts=$(grep -cve '^[[:space:]]*$' ./multi_turn_ids.txt)
# Baseline: no snapshots
./qwen4_fast_iq --tp2 --mode nospec --kv int8 --max-seq 65536 \
  --prefix-cache-slots 0 --ids-file ./multi_turn_ids.txt --max-new 128 \
  2>baseline.log >baseline.out
# Checkpoint reuse
./qwen4_fast_iq --tp2 --mode nospec --kv int8 --max-seq 65536 \
  --prefix-cache-slots 4 --ids-file ./multi_turn_ids.txt --max-new 128 \
  2>cached.log >cached.out
grep '^ALL_NOSPEC_IDS:' baseline.out >baseline.tokens
grep '^ALL_NOSPEC_IDS:' cached.out >cached.tokens
test -s baseline.tokens && test -s cached.tokens
test "$(wc -l <baseline.tokens)" -eq "$expected_prompts"
test "$(wc -l <cached.tokens)" -eq "$expected_prompts"
cmp baseline.tokens cached.tokens
grep PFCACHE cached.log
```

For DFlash2, run the same A/B pair with `--mode dflash2 --dflash ./dflash2_q4.q4iq` and extract `ALL_DFLASH2_IDS:` records instead:

```bash
set -euo pipefail
expected_prompts=$(grep -cve '^[[:space:]]*$' ./multi_turn_ids.txt)
grep '^ALL_DFLASH2_IDS:' baseline.out >baseline_df.tokens
grep '^ALL_DFLASH2_IDS:' cached.out >cached_df.tokens
test -s baseline_df.tokens && test -s cached_df.tokens
test "$(wc -l <baseline_df.tokens)" -eq "$expected_prompts"
test "$(wc -l <cached_df.tokens)" -eq "$expected_prompts"
cmp baseline_df.tokens cached_df.tokens
```

Check both `rank=0` and `rank=1` `PFCACHE` lines and compare emitted tokens, not only aggregate accept rates. Expected cache records show the same `reused` token count on both ranks; after an ineligible/missing checkpoint both should show `reused=0`. Also run a branch-divergence case, an identical prompt, a prefix shorter than 64 tokens, and a prompt whose shared prefix is not on a cached 64-token boundary. For strict parity, compare the full output token sequences against a `--prefix-cache-slots 0` run for nospec and DFlash2. Measure warm and repeated-turn prefill wall time separately from decode time; do not infer a speedup from cache-hit counts alone.

The current development sandbox has no CUDA compiler/GPU attached, so GPU parity, TP2 transport, memory pressure and latency remain hardware verification gates rather than claimed results.
