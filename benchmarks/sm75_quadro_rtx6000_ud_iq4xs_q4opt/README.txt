sm_75 (Quadro RTX 6000) Gate A / Gate B records for q4opt
=========================================================

Source revision: c9112c892e7a6599d72770273834553d42e59b69 (c9112c8)
Engine sha256:   23f1a95ecc268ccd77b73078e1f5d0d6ae5abf576c4c1342c55a243e659663e8

Gate A and Gate B were run on the engine built from source revision c9112c8.
Files in this directory:
- qwen4_gate_a_parity.log: Gate A parity summary (11 prompts, 0 mismatches);
  gate_a_{nospec,dflash2,hybrid}.engine.log are the underlying mode logs.
- gate_b_ud_iq4xs_gsm8k200_dflash2_bf16_ple.json/.txt: Gate B, dflash2,
  BF16 PLE.
- gate_b_ud_iq4xs_gsm8k200_nospec_bf16_ple.json/.txt: Gate B, nospec,
  BF16 PLE.
- gate_b_ud_iq4xs_gsm8k200_nospec_iq4nl_ple.json/.txt: Gate B, nospec,
  IQ4_NL PLE baseline protocol.
- q4sm32-gsm8k200.json: saved baseline GSM8K-200 record (197/200, IQ4_NL
  PLE, nospec protocol).
- engine_sha256.txt: engine hash and source revision.
- hw_info.txt: GPU, driver, CUDA toolkit and OS.

Gate A command template (run from the repository root; sources:
tests/sm75_s1_prompts.json for 3 board prompts and synthetic deterministic
prompts of lengths 2049, 2050, 2051, 2052, 2116, 4093, 8192, 32768, where
token i is 198 + (31*i + n) % 8192; 11 prompts, 55414 prompt tokens):
  ./qwen4_fast_iq --model <models>/qwen4_ud_iq4xs.q4iq \
    --ple-gguf <models>/Qwen4-35B-A3B-engram-BF16.gguf_file \
    --embed-uva --kv int8 --max-seq 65536 --max-new 32 --temp 0 --seed 42 \
    --stop-ids -1 --ids-file <prompt_ids_file> --mode nospec
  ./qwen4_fast_iq ... --mode dflash2 --dflash <models>/dflash2_q4.q4iq
  ./qwen4_fast_iq ... --mode hybrid  --dflash <models>/dflash2_q4.q4iq
All three modes exited 0 and matched token-for-token (0 mismatches for
dflash2 and hybrid vs nospec across all 11 prompts).

Gate B commands (run from the repository root with the eval_accuracy.py
virtualenv; output files were sanitized by replacing local paths with
<models>/ placeholders, numeric results unchanged; provenance.git_commit is
null because the harness ran outside a git checkout, and the source revision
is c9112c8):
  # dflash2, BF16 PLE
  python tools/eval_accuracy.py --suite gsm8k --mode dflash2 \
    --configs CUSTOM --bin ./qwen4_fast_iq \
    --tokenizer <models>/tokenizer --max-new-gsm 512 --gsm-limit 200 \
    --out-prefix gate_b_out/dflash2_bf16 \
    --extra-flags "--model <models>/qwen4_ud_iq4xs.q4iq --ple-gguf <models>/Qwen4-35B-A3B-engram-BF16.gguf_file --dflash <models>/dflash2_q4.q4iq --max-seq 4096 --kv bf16"
  # nospec, BF16 PLE
  python tools/eval_accuracy.py --suite gsm8k --mode nospec \
    --configs CUSTOM --bin ./qwen4_fast_iq \
    --tokenizer <models>/tokenizer --max-new-gsm 512 --gsm-limit 200 \
    --out-prefix gate_b_out/nospec_bf16 \
    --extra-flags "--model <models>/qwen4_ud_iq4xs.q4iq --ple-gguf <models>/Qwen4-35B-A3B-engram-BF16.gguf_file --dflash <models>/dflash2_q4.q4iq --max-seq 4096 --kv bf16"
  # nospec, IQ4_NL PLE (baseline protocol)
  python tools/eval_accuracy.py --suite gsm8k --mode nospec \
    --configs CUSTOM --bin ./qwen4_fast_iq \
    --tokenizer <models>/tokenizer --max-new-gsm 512 --gsm-limit 200 \
    --out-prefix gate_b_out/nospec_iq4nl \
    --extra-flags "--model <models>/qwen4_ud_iq4xs.q4iq --ple-gguf <models>/Qwen4-35B-A3B-ngram-IQ4_NL.gguf --max-seq 4096 --kv bf16 --temp 0 --seed 42"

Results:
- BF16 PLE: dflash2 196/200 (98.00%) and nospec 196/200 (98.00%) with the
  same wrong indices [5, 119, 147, 174] and zero per-row prediction/length
  differences between the two logs.
- IQ4_NL PLE (baseline protocol): nospec 197/200 (98.50%), wrong indices
  [87, 119, 147], matching the saved q4sm32-gsm8k200.json baseline
  (197/200, same wrong indices). The 196 vs 197 difference is due to PLE
  precision (BF16 vs IQ4_NL), not an engine quality regression.
