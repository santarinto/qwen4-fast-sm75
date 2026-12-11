# qwen4-fast-sm75

A fork of [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast), licensed under the [Apache License 2.0](LICENSE). Thanks to **chenwainuo** for the original inference engines, kernels, documentation, and benchmark work. Upstream attribution and the license are retained.

The goal of this fork is to explore and implement a port of the inference engine to **NVIDIA Turing, compute capability sm_75**: GeForce RTX 20xx, Quadro RTX, and TITAN RTX GPUs. Multi-GPU support is a longer-term goal.

> **Preliminary S1: first end-to-end decode on a single Quadro RTX 6000 (sm_75).**
>
> `nospec`, B=1, BF16 KV, temp=0: **104.2 tok/s**, 10-token prompt / 32 output tokens, SHA `4553ca0`. See the [first measured run](benchmarks/sm75/s1-first-decode-4553ca0.json). Correctness/repeatability and the 2051 boundary are still being verified; long-context speed has not been measured yet.
>
> This is a preliminary source-build result, not a release qualification. The upstream installers and prebuilt binaries do not provide sm_75 support; multi-GPU inference is not implemented.

Apart from the explicitly linked Turing measurements above, benchmark figures in the inherited documentation and web dashboard are **upstream results**. NVIDIA results were obtained on **Ampere or newer architectures**; separate Apple Silicon results use Metal. Those upstream results have not been verified on Turing and must not be used as sm_75 performance or compatibility claims.

The original upstream README, including its feature descriptions, benchmark tables, and setup instructions, is preserved in [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md). Promotional media has been removed and relative links adjusted. Those setup instructions describe supported upstream hardware, not the unfinished Turing port.

## Current work

- The [sm_75 research report](docs/REPORT-sm75.md) is complete; [S0 compile-only checks](docs/SM75_BUILD.md) document the first implementation step.
- Preserve the project's speculative parity, accuracy, and memory verification requirements throughout implementation.
- Evaluate multi-GPU options separately after establishing a viable Turing path.

## Documentation

- [S0 compile-only build checks and remaining runtime work](docs/SM75_BUILD.md)
- [Turing sm_75 port research and staged plan](docs/REPORT-sm75.md)
- [Archived upstream README](docs/UPSTREAM_README.md)
- [Upstream benchmark methodology and results](docs/BENCHMARKS.md)
- [Historical upstream engineering report](BENCHMARK_REPORT.md)
- [Architecture, build commands, and verification gates](AGENTS.md)
- [Upstream troubleshooting](docs/TROUBLESHOOTING.md)
- [Safety and security](docs/SAFETY.md)

## License

[Apache License 2.0](LICENSE), inherited from upstream. Thank you to chenwainuo and the upstream contributors.
