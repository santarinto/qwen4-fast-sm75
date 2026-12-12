<!-- coderabbit-ai-generated:v1 -->

# Q4SM-10 Phase 2a: suffix lookup and hybrid decoding on Turing

**Hardware Gate A is open.** This increment enables `--mode hybrid --dflash DFLASH` on sm_75, including `GEN` and `GEN_S` through stdin. Hybrid mode proposes an existing four-token suffix continuation when available and falls back to linear DFlash2 otherwise. Both proposals reuse the Phase 1 verify and commit kernels with at most eight rows. The default uses the dense and sparse verify graphs and the existing commit graphs; `Q4SM_SM75_EAGER_VERIFY=1` runs verify and commit eagerly. Ampere dispatch is unchanged.

Tree selection, branch-aware verification and commit, suffix grafting into a tree, and adaptive verify above eight rows remain follow-up work. This protocol gates the suffix increment only.

## State and sampling contract

The first row consumes the current anchor. Each eligible row emits one target token; verification continues to the next row only if its proposed input equals that token. The last emitted token is the next anchor. Commit replays only the consumed input rows for GDN and PLE, updates QSA index state and the drafter context, and advances the cursor by that count. The next verify overwrites rejected KV positions. At position 2051 the verifier switches from dense to sparse attention: a block started below 2051 may commit only its dense prefix. Capacity, the output budget and the first stop token also limit the commit.

At positive temperature the verifier draws directly from the target's Top-64 distribution with the same temperature, top-p, top-k and RNG as nospec. Conditional on matching target distributions for a committed prefix, the draw and RNG state match the serial decoder. The match against the proposal controls reuse only, so it cannot change the emitted token's distribution. Induction over the committed prefix gives the same sampling law. This path does not call the rejection/residual sampler. Same-seed checks across several filter configurations test integration and numerical parity; they do not independently establish equality of the underlying logits or probabilities.

## Stand protocol

Reserve an sm_75 GPU with the target IQ pack, PLE GGUF, matching DFlash2 weights and Compute Sanitizer. From the repository root run:

```sh
Q4SM_SM75_SYNC_AUDIT=1 tools/verify_sm75_s4_tree.sh build MODEL PLE_GGUF DFLASH
```

Set `NVCC` and `CUOBJDUMP` to select build tools. The `build` form links both sm_75 and sm_80 and checks verbose ptxas and cuobjdump for zero stack, local memory and spills. To repeat the runtime gate with an already audited sm_75 executable, replace `build` with its path.

- Compare all greedy IDs from nospec, DFlash2 and hybrid on the Phase 1 board prompts, long contexts crossing the dense-to-sparse boundary and periodic suffix fixtures. Both eager and graphed runs must match nospec, including under memcheck with padding. Verify traces must agree across execution paths and memcheck. Save decode throughput and mean tokens committed per verify step from the plain runs only.
- Require evidence of a partially accepted suffix block followed by another verify. Rebuild the same emitted prefix in a fresh nospec process and compare the next token. Require a stop inside a suffix block that would otherwise commit more rows; verify the serial prefix and the shortened commit trace. The full runs also verify output-budget clipping and a prompt with only two decode rows left in the context buffer.
- For pack-specific copy or code edit cases, pass an optional fifth argument containing comma-separated prompt IDs, one prompt per line. If the default fixtures do not reach both suffix stop and rollback checks, add fixtures and repeat. Passing on DFlash2 fallback alone does not satisfy this gate.
- Compare sampled IDs for eight seeds and three filter settings over stdin, switching modes in the same process to check request reset. At least one sampled hybrid request must verify a suffix proposal. Add real copy/edit prompts to the board run when validating a release.
- No new device kernels are added. The synchronization audit runs racecheck and synccheck on the reused graphed kernels with a confirmed suffix fixture; require zero reports and matching output IDs. Any later increment adding shared-memory kernels must include racecheck and synccheck coverage of those kernels in both eager and graph execution. Phase 1 exposed a silent write-after-read hazard that memcheck alone did not catch.

Save the summary with the commit, GPU, CUDA/driver versions, pack revisions, matmul mode and any extra prompt fixtures used. The script uses temporary files and removes them on exit. No hardware parity, sanitizer or performance results are recorded here.
