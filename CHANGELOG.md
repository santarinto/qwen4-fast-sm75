# Changelog

## [Unreleased]

### Defaults and behavior

- On sm_75, the runtime defaults now match the benchmarked configuration:
  merged-slice MoE window `MERGE=16` (`Q4SM_MOE_MERGE=16`), leaf-first tree
  mode `LEAF=C` (`Q4SM_SM75_LEAF_MODE=C`), confidence-based verify width
  `CONF_T=1` (`Q4SM_SM75_CONF_T=1`), and GU geometry `D`
  (`Q4SM_SM75_GU_MODE=D`).
- To select the previous settings for these knobs, set all five variables
  explicitly: `Q4SM_MOE_MERGE=8`, `Q4SM_SM75_LEAF_MODE=A`,
  `Q4SM_SM75_CONF_T=0`, `Q4SM_SM75_GU_MODE=A`, and
  `Q4SM_SM75_VERIFY_T=8`. These overrides restore the legacy GU, confidence,
  leaf-first, merged-window, and fixed-width verification settings; they do
  not revert the other changes in this release.

### Fixes

- **Merged-prefill shared-expert race (B1):** the shared expert's
  intermediate scratch buffers (`d_sh_g`, `d_sh_u`, `d_sh_act`, `d_q8_512`)
  are now allocated per slice in the merged MoE arena and redirected via the
  per-slice pointer setup/restore path. Parallel shared-expert work on the
  auxiliary stream can no longer overlap the next slice's main-stream work.
  If parallel shared-expert execution is requested without per-slice arena
  scratch, the engine warns and serializes the shared expert safely.
- **Strict environment validation:** `Q4SM_SM75_VERIFY_T` accepts integers
  from 0 through 8. Boolean environment variables accept `0`/`1`,
  `true`/`false`, `yes`/`no`, and `on`/`off` case-insensitively and reject
  any other value with a clear error at startup.
- **Diagnostics:** verbose startup and per-run diagnostics are emitted only
  when `Q4SM_DEBUG` is enabled. The merged-slice arena emits a loud warning
  if it is degraded below 16 slices.
- **Router histogram mode:** `Q4SM_ROUTER_HIST` and `Q4SM_HIST_OUT` are
  accepted only with `--serve-stdin` and are rejected with hybrid-offload
  experts. Histogram write, flush, and close failures now propagate a
  nonzero exit status.

### Architecture-specific change

- The Q6_K LM-head 2-block prefetch in `k_lmhead_packed_argmax` is enabled
  only for `sm_75` (`__CUDA_ARCH__ == 750`). The `sm_86` code path is
  unchanged from the base implementation. No runtime run on `sm_86` was
  performed for this revision.

### Known issue

- Leaf-first tree mode `C` shows roughly 2.5% lower prefill throughput than
  linear mode `A` on short prompts. The cause has not been identified. On
  long sparse-context prompts (>2051 tokens) the tree guard is inactive and
  no such prefill regression was observed.
