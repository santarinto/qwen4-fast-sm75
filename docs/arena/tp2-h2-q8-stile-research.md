# TP2 H2 Q8 stile research — 2026-12-18

## Current status

- Branch: `arena/3d063689-qwen4-fast-sm75`, based on `c8297480d52f9bc3e5b3e0e74b015c01ee99108f`.
- Original PR commit `41893d201c78e3d7ae677030a6cde99f0f90a122` (`feat(tp2): add Q8_0 stile MoE path`) and its review follow-up are on the matching origin branch.
- PR #36 remains open against `main`: https://github.com/santarinto/qwen4-fast-sm75/pull/36 . No merge was performed.
- The review follow-up adds the sm_86+ GU metadata-reuse barrier and initialized DN tail padding in the CUDA parity test. Fresh production compile/resource gates pass on sm_75, sm_80, sm_86, and sm_89, and all four strict CPU test binaries pass.
- This is not numerical or performance validation. No CUDA kernel has run in this environment. The rebuilt sm_75 TP2 test still exits 2 before its first kernel because the installed driver is older than the CUDA 13 runtime. Gate A/B, two-rank, mixed-dispatch, accuracy/KLD, and end-to-end validation remain open.

## PR #36 review disposition

- **CodeRabbit major — shared GU metadata reuse:** valid and fixed. The chunk-loop condition reads `s_cnt` after the final chunk barrier, so a fast thread 0 could publish the next work item while a lagging warp still read the previous count. A matching post-chunk CTA barrier now prevents metadata reuse until every warp finishes that read; the zero-count path executes the same extra barrier.
- **CodeRabbit minor — DN activation tail reads:** valid and fixed in the test fixture. The raw grouped DN helper evaluates fixed four-/eight-position tails before masking stores. The fixture now supplies seven initialized padding positions (16 blocks each), without changing the logical count or output sizes.
- **CodeRabbit additional comment — Gate A/B:** acknowledged and still open, not satisfied by compilation or CPU models. Compatible GPU/driver hardware is required for current-revision speculative, two-rank, mixed-dispatch, accuracy/KLD, and end-to-end results.
- **Greptile summary:** no separate actionable suggestion. Its no-issue assessment did not catch the shared-metadata race identified above. Copilot produced only a quota message, not technical feedback.

## Q8 GU spill regression and final fix

The pre-fix native sm_80 gate failed in `k_tp2_moe_gu_silu_s8tc_stile<8,36,false>` with 80 registers, an 8-byte stack frame, 8 spill stores, and 12 spill loads. SASS identified loop metadata live across the raw-order MMA body. DN did not spill.

The final spill-fix diff is saved in `.cache/logs/q8-spill-fix-final.diff`. It changes metadata placement and barrier placement only; it does not change the Q8 MMA helper, floating-point reduction association, epilogue arithmetic, or the `__launch_bounds__(256, 3)` production launch bound.

### Target-specific metadata policy

CUDA 13.0.88 ptxas is target-sensitive at the fixed 80-register budget:

| Target | Metadata policy | Q8 GU shared bytes |
|---|---|---:|
| sm_75 / sm_80 | Share read-only `total_work`; keep `exp_id`, `start`, and `cnt` in registers. One kernel-entry barrier; original expert/chunk barriers and zero-count handling. | 4,644 |
| sm_86 and later | Share `total_work`, `exp_id`, `start`, and `cnt`. Publish expert metadata with thread 0 and a CTA barrier; form the G/U base after the activation barrier so its live range ends before the MMA-completion barrier. | 4,656 |

The selection uses `__CUDA_ARCH__ >= 860` and is local to this kernel; its helper macros are undefined immediately after the kernel.

### Barrier review

- All threads execute the entry barrier after thread 0 publishes `total_work`. That value is read-only thereafter.
- On sm_75/sm_80 there is no per-expert shared write. Zero-count experts retain the original uniform `continue`, and chunk barriers are unchanged.
- On sm_86+ all threads read the same shared `cnt`. A zero-count expert executes a second matching barrier before continuing, preventing thread 0 from publishing the next expert before all threads have read the current metadata.
- A positive-count expert executes at least one chunk and then an additional post-chunk CTA barrier. This barrier is necessary because the chunk-loop condition itself reads `s_cnt` after the existing post-epilogue barrier. It keeps thread 0 from publishing the next work item until every warp has finished that condition read; the zero-count and positive-count paths therefore execute matching metadata-reuse barriers.
- The sm_86+ base pointer is formed after the activation-loading barrier and is last used by the MMA body before the MMA-completion barrier.
- These are static control-flow proofs, not runtime exchange/barrier test results.

## Original PR production compile/resource evidence

Each single-architecture `tools/ci_compile_iq.sh` run exited 0 and produced 832 engine function resource reports. Every report has `STACK:0` and `LOCAL:0`.

| Architecture | Q8 GU REG / STACK / SHARED / LOCAL | Q8 DN REG / STACK / SHARED / LOCAL | CI log |
|---|---|---|---|
| sm_75 | 80 / 0 / 4,644 / 0 | 64 / 0 / 96 / 0 | `.cache/logs/ci-sm75-driver-final.log` |
| sm_80 | 80 / 0 / 4,644 / 0 | 56 / 0 / 96 / 0 | `.cache/logs/ci-sm80-driver.log` |
| sm_86 | 80 / 0 / 4,656 / 0 | 56 / 0 / 96 / 0 | `.cache/logs/ci-sm86-driver.log` |
| sm_89 | 80 / 0 / 4,656 / 0 | 56 / 0 / 96 / 0 | `.cache/logs/ci-sm89-driver.log` |

Additional results:

- sm_75: `sm_75 probes: INT8/FP16 MMA and BF16 storage compiled; STACK/LOCAL=0. Numerical tests pending.`
- sm_75 benchmark compilation: `832 ptxas function reports: zero stack frame, spill stores and spill loads`.
- All four: `IQ engine STACK/LOCAL=0`.
- Combined `-gencode` sm_80/sm_86/sm_89 host object: exit 0; 2,496 resource reports (832 per architecture), all STACK/LOCAL=0. Artifacts: `.cache/ci-multi/engine.o`, `.cache/ci-multi/engine.resources`, and `.cache/logs/ci-multi-driver.log`.
- NVCC emits the existing unused-`max_verify_T` warning at `csrc/engine_iq.cu:8154`; it is not a new failure.

Full resource details: `.cache/logs/q8-resource-summary.txt`.

## Original PR SASS evidence (pre-review)

Production Q8 kernels contain no `LDL`/`STL` local-memory instructions:

| Architecture | Kernel | Instructions | INT8 MMA | Local instructions |
|---|---|---:|---:|---:|
| sm_75 | GU stile | 3,032 | 256 | 0 |
| sm_75 | DN stile | 680 | 64 | 0 |
| sm_80 | GU stile | 2,816 | 64 | 0 |
| sm_80 | DN stile | 648 | 16 | 0 |
| sm_86 | GU stile | 2,752 | 64 | 0 |
| sm_86 | DN stile | 656 | 16 | 0 |
| sm_89 | GU stile | 2,752 | 64 | 0 |
| sm_89 | DN stile | 656 | 16 | 0 |

Details: `.cache/logs/q8-sass-summary.txt`. Instruction counts are static SASS properties, not achieved MMA utilization or performance.

## Original PR fast TP2 cubin probes

The original PR `tests/sm75_tp2_q8_stile_test.cu` cubin probe used `-O3 --use_fast_math -Xptxas=-v,-warn-spills` independently on sm_75/80/86/89.

- sm_75 and sm_80: both `DEBUG=0` and `DEBUG=1` Q8 GU instantiations have 0-byte stack, 0 spill stores, 0 spill loads, 80 registers, and 4,644 bytes shared.
- sm_86 and sm_89: production `DEBUG=0` has 0-byte stack/spills, 80 registers, and 4,656 bytes shared.
- Remaining diagnostic-only issue: sm_86 and sm_89 `DEBUG=1` each retain an 8-byte stack frame with 8 spill stores and 8 spill loads at 80 registers. These instantiations are explicit test instrumentation, not production engine launches. Allowing two diagnostic CTAs made code generation worse (128 registers and more spills), so that experiment was reverted.

Exact table: `.cache/logs/tp2-q8-probe-summary.txt`; logs: `.cache/logs/tp2-test-sm{75,80,86,89}-build.log`.

## Original PR CPU evidence

Built with `c++ -O2 -std=c++17 -Wall -Wextra -Werror -Icsrc`; all exited 0. Saved output: `.cache/logs/cpu-q8-final.log`.

- `PASS: Q8_0 stile CPU repack/round-trip (7 cases)` plus all multi-band/TP2-local/edge/alignment cases.
- `PASS: Q8_0 raw/stile reduction association (directed + 100000 random cases; sequential-K negative control differs in GU=65916 DN=46875 cases)`.
- `PASS: TP2 B=1 stile dispatch policy (9 directed cases)`.
- `sm_75 CPU tile reference tests passed`.

These are host layout/policy/reduction-model results, not GPU numerical parity.

## Review follow-up verification

- `tools/ci_compile_iq.sh 75 .cache/ci-sm75-review` exited 0. The engine produced 832 resource reports with `STACK/LOCAL=0`; the sm_75 ISA probes and compile-only benchmark also passed. Logs: `.cache/logs/ci-sm75-review.log`.
- The equivalent sm_80, sm_86, and sm_89 gates each exited 0 with 832 engine reports and `STACK/LOCAL=0`. Logs: `.cache/logs/ci-sm{80,86,89}-review.log`.
- Production Q8 GU resources remain sm_75/sm_80 `REG:80 STACK:0 SHARED:4644 LOCAL:0` and sm_86/sm_89 `REG:80 STACK:0 SHARED:4656 LOCAL:0`. The updated CUDA test also compiled to cubins for all four targets. The known sm_86/sm_89 `DEBUG=true` test-only 8-byte stack/spill report is unchanged; production `DEBUG=false` is clean.
- Strict `-O2 -std=c++17 -Wall -Wextra -Werror` builds and executions passed for Q8 repack/round-trip, directed plus 100,000 random reduction-association cases with the sequential-K negative control, nine dispatch-policy cases, and the sm_75 CPU tile reference. Log: `.cache/logs/cpu-review.log`.
- These are compile/resource and host-model results only. No new GPU execution, numerical parity, occupancy, performance, or Gate A/B result is claimed.

## Runtime blocker

The original PR sm_75 test executable was rebuilt successfully as `.cache/sm75_tp2_q8_stile_test`. Running that pre-review-follow-up build produced:

```text
run_exit=2
CUDA ERROR tests/sm75_tp2_q8_stile_test.cu:627: CUDA driver version is insufficient for CUDA runtime version
```

Log: `.cache/logs/tp2-test-sm75-run.log`. The failure occurs before any kernel launch. No numerical, exchange/barrier, flag-off parity, occupancy, performance, accuracy/KLD, or two-rank result exists.

## Rejected experiments — do not retry unchanged

- Sharing all expert metadata on every target fixed production sm_80/86/89 but made sm_75 spill the outer `work0` induction variable.
- Sharing only `total_work` fixed sm_75/sm_80 but left the expert end offset spilled on sm_86/89.
- Adding shared `cnt` to that common form kept sm_75/sm_80 clean but moved the sm_86/89 spill to `start` and, in diagnostics, the 64-bit base pointer.
- Recomputing the outer bound directly from `n_active_ptr[0]` was optimized back to the same SASS and did not help.
- A dependent two-block launch bound made ptxas jump to 128 registers and increased spills. Production remains at three blocks.
- An 84-register cap was rejected. Register allocation has 8-register/thread granularity (256 registers/warp), so 84 rounds to 88 and permits only two 256-thread blocks on a 64K-register SM, not the original three. Sources: [2](https://forums.developer.nvidia.com/t/optimisation-of-occupancy-summary-table/265684), [9](https://pkg.go.dev/github.com/tmc/lib/nvidia/x/cudaoccupancy).
- Rescheduling independent Q8 partial-sum subtrees preserved the intended addition tree in source but increased spills on both sm_75 and sm_80. It was fully reverted; `csrc/kernels_iq_w4.cuh` matches `.cache/kernels_iq_w4.before-q8-spill-fix.cuh` byte-for-byte.
- `nvcc --cubin` with multiple gencode entries is invalid. The successful combined check used `-c` instead.

## Open blockers and scope

1. Run numerical and exchange/barrier tests on a compatible sm_75 driver/GPU, then build and run the equivalent sm_80 test. Current compilation and CPU evidence cannot substitute for these runs.
2. Resolve or explicitly accept the sm_86/89 `DEBUG=true` test-only spills before claiming every diagnostic instantiation is spill-free. Production engine instantiations are clean.
3. Measure actual occupancy and performance on hardware. The static 80-register/three-block launch bound is preserved, but achieved residency and speed are unmeasured.
4. Mixed-dispatch runtime layout/parity, flag-off token parity, two-rank exchange/reduction, accuracy/KLD, and end-to-end speculative parity remain unrun.
5. Q6_K Stage 2 remains open. Global `gtype_supports_moe_stile` and `DISPATCH_MOE_STILE_TYPE` still exclude Q8_0/Q6_K; TP2-local dispatch includes Q8_0.
6. Static H6 finding remains unresolved: TP2 does not shard intended full `moe.sh_d`; both ranks launch the full shared-down matmul while reduction consumes only `d_sh_out + rank*1024`.
7. BF16 MMA remains unsupported/trapping on sm_75. Official PTX fragment formulas matched static inspection, but lane-by-lane hardware validation remains unrun.

## Next hardware actions

1. Run `.cache/sm75_tp2_q8_stile_test` with a compatible sm_75 driver; require every stage and sentinel/negative control to pass.
2. Build and run the TP2 test for sm_80; then run mixed GU/DN dispatch and flag-off parity cases.
3. Run the two-rank exchange/reduction test and inspect barrier/zero-count expert coverage.
4. Query CUDA occupancy and collect direct latency/throughput measurements; do not infer them from register reports.
5. Only after numerical parity, run accuracy/KLD and end-to-end token-parity gates.

## Patch and status artifacts

- `.cache/current-source.diff` — complete tracked diff plus untracked source/test files.
- `.cache/logs/q8-spill-fix-final.diff` — isolated final spill-fix diff from the pre-edit backup.
- `.cache/kernels_tp2.before-q8-spill-fix.cuh` — pre-spill-fix backup.
- `.cache/logs/final-git-status.txt` — final branch/status receipt.
