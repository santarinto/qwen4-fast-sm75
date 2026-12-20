# S0: compile-only Turing support (Q4SM-6)

S0 adds ISA adapters in `csrc/kernels_iq_sm75.cuh`. The existing Ampere instructions stay in the shared helpers' `#else` branches. On sm_75, INT8 M16/K16 uses two M8/K16 operations; K32 uses four. FP16 M16/K16 uses two M16/K8 operations with FP32 accumulators. BF16 storage and conversions retain their format and range.

**Inference on sm_75 is disabled at host initialization before streams, cuBLAS, weights or graph capture.** Native BF16 MMA, BF16-TC GEMV and WY have trap-only device bodies for this target. These are explicit unsupported paths, not numerical fallbacks. S1 must implement FP32 BF16 compute and safe loader/warmup/prefill/capture dispatch before removing the host guard. Do not treat successful compilation as a validated Turing backend.

Reproduce the CPU-only checks with CUDA 13.5.1 and a supported host compiler:

```bash
(
set -euo pipefail
bash tools/check_sm75_build.sh build-isa
nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_75 --cubin \
  -Xptxas=-warn-spills csrc/engine_iq.cu -o build-isa/engine-sm75.cubin
cuobjdump --dump-resource-usage build-isa/engine-sm75.cubin > build-isa/engine-sm75.resources
python3 - <<'PY_RESOURCE'
import re
from pathlib import Path
text = Path('build-isa/engine-sm75.resources').read_text()
values = re.findall(r'(?:STACK|LOCAL):\s*(\d+)', text)
assert values and all(int(n) == 0 for n in values)
PY_RESOURCE
cuobjdump --dump-sass build-isa/engine-sm75.cubin
)
```

The script accepts extra nvcc arguments after the output directory, and `NVCC`/`CUOBJDUMP` overrides. It compiles the four probes once to a fatbin object carrying both sm_75 SASS and compute_75 PTX (including the CUDA host parsing pass), extracts PTX/SASS/resources from that object, checks the emitted INT8/FP16 PTX shapes and SASS, requires zero stack/local memory for the probes, and links the numerical test against the same object instead of recompiling the probe source. In CI, `tools/ci_compile_iq.sh` runs the sm_75 engine cubin build, `check_sm75_build.sh` and the compile-only `bench_sm75_dp4a_vs_s8tc.sh` in parallel and fails if any job fails. The compile-only workflows save disassembly/resource artifacts: sm_75 runs on every PR and main push, sm_80 runs when CUDA/build paths change, and sm_86/sm_89 run daily or through the extended manual workflow. It does not publish sm_75 release binaries or run any executable/kernel.

A complete host executable can be linked without running it:

```bash
(
set -euo pipefail
nvcc -O3 -std=c++17 --use_fast_math -Icsrc \
  -gencode arch=compute_75,code=sm_75 \
  -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 \
  csrc/engine_iq.cu -lcublas -o qwen4_fast_iq
cuobjdump --list-elf qwen4_fast_iq
)
```

The historical [local compilation receipt](../benchmarks/sm75/s0_compile_receipt.txt) records the earlier S0 build with CUDA 12.8.1 and an isolated GCC 14 / glibc 2.40 host toolchain: successful cubins and host linking for sm_75/80/86/89, 686 kernel entries per architecture, all with STACK/LOCAL=0 (sm_75 includes explicit unsupported trap entries), and all four probes at STACK/LOCAL=0. The fork now uses a single CUDA 13.5.1 toolchain: Linux CI runs the official `nvidia/cuda:13.5.1-devel-ubuntu22.04` image (`nvcc` 13.5.79), and the Windows release workflow installs the NVIDIA CUDA 13.5.1 network installer. The old dual 12.8.1 + 13.5 toolchain setup is retired. Numerical tile/lane tests, BF16 edge cases, Gate A/B, sampling, occupancy and memory checks remain separate stand validation (internal report §7, Q4SM-13). Fork validation covers sm_75/80/86/89. Historical upstream Blackwell resource logs are retained as references; this workflow neither builds sm_120a nor claims that gate passed. Metal/Blackwell release exclusion is handled separately.

## CI cadence and required checks (Q4SM-18)

`compile-iq-sm75.yml` runs for every PR targeting main, every push to main, and
manual dispatch. It always reports the `compile (75)` and `compile (80)` gates.
The expensive sm_75/sm_80 CUDA jobs run on PRs only for CUDA/build changes;
pushes to main and manual dispatch always run them. Documentation, benchmark,
dashboard and CodeRabbit configuration changes on a PR skip those CUDA jobs.
Missing PR diff endpoints or an unavailable diff conservatively require the
build.

The detector covers `csrc/**`, CUDA source/headers anywhere, CMake/Make/native
build files, installer build paths, the CI helpers and workflow/action files
(including `compile-iq-sm75.yml` itself). PR paths are compared from the merge
base. Renames include both old and new names, so moving a CUDA source into
documentation does not bypass the guard.

`compile-iq-extended.yml` contains sm_86/sm_89 only. It runs daily at 03:17 UTC
and through workflow_dispatch; it does not run on PRs. All architecture builds
remain offline cubin/SASS/resource checks with zero STACK/LOCAL required.
Metal and Blackwell builds stay disabled, and release target support is unchanged.

Configure the main ruleset to require these exact job names:

- `lint-and-test`
- `compile (75)`
- `compile (80)`

Each `compile (75)` / `compile (80)` gate runs after detection and its optional
build, even if a dependency fails or is skipped. It passes only after a
successful required build or an explicit no-CUDA-change skip. Do not require
the optional `Build sm_75 when CUDA/build changes` or
`Build sm_80 when CUDA/build changes` jobs, the detector, or `compile (86)` and
`compile (89)` on PRs. The stable gates propagate detection/build failures;
conditional architecture jobs therefore cannot leave a required check waiting.
Ruleset changes are left to the repository owner.
