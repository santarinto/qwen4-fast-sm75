<!-- coderabbit-ai-generated:v1 -->

# Q4SM-10: linear DFlash2 on Turing

**Hardware Gate A is open.** Reserve one sm_75 GPU, the target IQ weights, PLE GGUF and matching DFlash2 weights. From the checkout run:

```sh
tools/verify_sm75_s4_linear.sh build MODEL PLE_GGUF DFLASH
```

Set `NVCC` to select the compiler, or replace `build` with the engine path. Install Compute Sanitizer on the stand. The script removes temporary token streams, binaries and sanitizer logs on exit. Save its summary with the GPU, driver, CUDA version, weight revisions, commit and matmul mode.

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:0e4e514182600bf4ce42970f74190927ebdbf30d21fbb46c4c0be7bfcb9a2186 -->

The reference is greedy nospec. Both eager and graph verify must match every token on the three S1 board prompts and three long prompts, including decode across position 2051 and prefill beyond it. Each row reports measured decode tok/s and mean tokens committed per verify step. The stop case must match the serial prefix through the first stop token. Continued generation after partial acceptance exercises GDN replay and overwriting rejected KV positions. The fixed-seed sampling smoke compares nospec and DFlash2 with temperature, top-k and top-p enabled. Memcheck must report zero errors.

<!-- /coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated:v1 -->

<!-- coderabbit-ai-generated-section:v1:fa29ac63ae1eb3042f15517aecde5b6170b94097b06b20cb9e388ae8c3816dc6 -->

For a parity bisect, set `Q4SM_SM75_EAGER_VERIFY=1` with `--mode dflash2 --dflash DFLASH`. This runs verify and commit eagerly; T=1 decode graphs remain available. Normal operation captures dense and sparse T=8 verify and the eight linear commit lengths. The drafter runs eagerly in both configurations. The existing prefill and matmul overrides still apply. WY, adaptive verify, tree/suffix/hybrid speculation and draft mega-graphs are outside this phase.

### Stream and state audit

The auxiliary GDN and QSA projections read the same prepared Q8 activations as the main stream. A fork event orders those reads after quantization, and the main stream waits for the join event before consuming the projections. Context commit uses the drafter's own Q8 scratch and joins before the next draft. The BF16 coefficient and selector projections run on the main stream and take the FP32 accumulation branch before activation quantization. The main-stream-only scratch fallback therefore needs no relaxed stream check.

Verification saves per-row GDN inputs. Commit replays only accepted rows, advances the KV cursor by that count, and updates the drafter from the corresponding target taps. Rejected linear KV slots are overwritten on the next forward. At the attention transition, a dense verify block can contribute only its dense prefix; verification restarts at the sparse cursor. Stop tokens and the output budget likewise bound the prefix before commit.

<!-- /coderabbit-ai-generated:v1 -->
