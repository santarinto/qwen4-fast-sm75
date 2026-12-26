# Experimental native GLM-5.3-Flash S24

This is a greedy text backend in the IQ engine for exactly two **Quadro RTX 6000 SM75** GPUs with bidirectional peer access. The qualification system had 24 GiB per card and active NV2. Verify topology separately. The executable checks device identity and peer access. Qwen's normal build, serving selection and `--pp2` mode remain separate.

Use three complete, ordered Maya-S24 IQ2_XXS_S GGUF shards from `peasantsmith/GLM-5.3-Flash-Maya-GGUF` revision `6f6c6a8394c32f556c09bea0a06dce0b76a3dc37` (94,701,676,224 bytes). Obtain weights separately under their own terms. No repack, Maya server or external inference runtime is required.

The repository's [Apache-2.0 license](../LICENSE) applies alongside the existing GGML and Arm MIT notices. See the [codebooks](../csrc/ggml_iq_tables.cuh), [vector coefficients](../csrc/glm_s24_exp.hpp) and [scalar coefficients](../csrc/glm_s24_scalar_exp.hpp).

## Build and limits

Run from the root on Linux x86-64 with CUDA including SM75 support, NVTX3 headers, cuBLAS, GNU Make and a C++17 compiler. The linked CPU lane targets AVX2/FMA. Host tests use Python 3, NumPy and Jinja2.

```sh
make -C exp/glm53-sm75 pp2 pp2-long
make -C exp/glm53-sm75 check-pp2
```

|Executable in exp/glm53-sm75/.build|Positions|Maximum outputs|
|---|---:|---:|
|pp2|144|17|
|pp2-long|512|64|

The prompt plus output count minus one must fit. The extended CLI reproduces the qualification build's larger buffers. Its generic usage error still mentions the standard count. The loopback [chat smoke adapter](../exp/glm53-sm75/pp2_gateway.py) uses the standard limits and one restricted ASCII paragraph, model `glm-5.3-flash`, route `/v1/chat/completions`. The model's 1,048,576-position metadata does not establish support beyond these windows. Every causal MLA group fits the indexer budget here. Sparse long-context selection, MTP and general chat serving remain outside qualification.

With the two devices reserved, set `S1`, `S2`, `S3` to shard paths and `IDS` to a nonempty comma-separated list of raw GLM IDs.

```sh
exp/glm53-sm75/.build/pp2 --glm-s24-pp2 "$S1" "$S2" "$S3" --ids "$IDS" --tokens 2
```

Rank 0 handles layers 0–23, rank 1 handles 24–44 and the head. The four-stream residual crosses the peer link. Pipeline prefill can overlap adjacent positions. Decode is dependent. The CPU probes and GGML oracle in the [technical notes](../exp/glm53-sm75/README.md) are separate from generation.

## Frozen 48-worker profile

All acceleration flags below are opt-in. The CPU lane is off by default and its worker count defaults to 28 when enabled. The measured system had two 14-core sockets with SMT. Workers used logical CPUs `0-11,28-39,14-25,42-53`. Verify numbering and privileges first. Budget for a pinned, row-split host bank, roughly 86 GiB process RSS plus OS and filesystem headroom. The measured free VRAM minima were 3316/3422 MiB. Avoid using this profile on constrained hosts.

```sh
export OMP_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export Q4SM_S24_EXPERT_SLOTS=96 Q4SM_S24_CACHE_POLICY=lfu Q4SM_S24_STILE=1
export Q4SM_S24_PINNED=1 Q4SM_S24_COPY_LANE=1 Q4SM_S24_HOST_BANK=1
export Q4SM_S24_GROUPED_DP4A=1 Q4SM_S24_EXPERT_PARALLEL=1 Q4SM_S24_Q4K_DP4A=1
export Q4SM_S24_PIPELINE=1 Q4SM_S24_GUARDED_RMS=1 Q4SM_S24_WARP_Q8K=1
export Q4SM_S24_PARALLEL_GREEDY=1 Q4SM_S24_PARALLEL_ROUTE=1
export Q4SM_S24_CPU_LANE=1 Q4SM_S24_CPU_GROUP=1 Q4SM_S24_CPU_THREADS=48
export Q4SM_S24_PROFILE=0 Q4SM_S24_LOG_IO=1 Q4SM_S24_VERIFY_GROUPS=0
numactl --physcpubind=26,27,54,55 exp/glm53-sm75/.build/pp2-long \
  --glm-s24-pp2 "$S1" "$S2" "$S3" --serve
```

Send one `GEN N CSV` line per request on stdin. The worker resets sequence state and retains expert residency. Each routed layer has 96 logical LFU slots with home storage and 16 allocated peer locations. The CPU path queues shared and resident GPU work, groups cold expert jobs across both sockets and promotes reused entries at home. It restores top-eight order before accumulation. It does not turn the peer allocation into 112 logical slots.

## Historical measurements

These are **frozen pre-integration results**. The rebuilt branch still needs a two-GPU correctness run. Values are warm prefill / decode tokens per second with original raw IDs, batch one, no speculation or prefix reuse. First output belongs to prefill. Decode covers 16 or 63 steps. Setup, preload and HTTP are excluded.

|Prompt/output|Grouped 28 control|Grouped 48|48 repeat|
|---|---:|---:|---:|
|128/17|20.944 / 12.501|25.160 / 13.778|25.406 / 14.019|
|243/64|20.423 / 11.770|24.792 / 13.396|25.055 / 13.375|

The first two columns average individual warm rates in ABBA order with four observations per cell. First-request setup took 125–129 seconds for the 48-worker runs. Worker count **and** affinity changed together. The final column averages two unprofiled warm rates per workload in a separate baseline study. Each ABBA arm matched 24/24 saved generations across five prompts. The repeat matched 12/12 sequences across six unprofiled and six instrumented requests. A separate 128/17 capture matched 17 IDs, 6048 ordered routes, state, router and wire hashes. These are fixture-specific regression results. The independent GGML floating-point checks use the [documented tolerances](../exp/glm53-sm75/README.md#pp2-long-parity-test).

Sequential cold CPU dispatch and split rank pools underperformed. Using all 56 logical workers, switching to 112 home slots, and changing the CPU sign table failed qualification. Dense KDA batching and graph capture stopped at feasibility review. No such changes are enabled by this profile.

`make -C exp/glm53-sm75 pp2-fixtures` builds optional qualification tools without running them. The CPU self-tests take three ordered shard paths and a private Q140FIX1 fixture. They expect CPUs 0,2,4,6. The grouped GPU parity tool also requires reference captures. Raw prompts, model slices and qualification dumps are excluded.
