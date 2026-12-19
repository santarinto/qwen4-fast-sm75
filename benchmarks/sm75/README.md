# sm_75 measurements

Q4SM-7 is an S1 bring-up, not a release qualification. Store directly measured,
sanitized artifacts here using the S1 measurement protocol.
A build or a skipped GPU run is not an inference result. The first real model
measurement is preliminary; long-context performance and release quality
qualification remain unmeasured or unvalidated.

Recorded evidence:

- [Initial sm_75 linked executable and busy GPU skip](s1-build-4553ca0.json):
  686 kernels, zero STACK/LOCAL; no model inference or decode speed.
- [CI compilation and resources](s1-ci-b2323a0.json):
  sm_75/80/86/89 pass with zero STACK/LOCAL.
- [sm_90 comparison against main](s1-sm90-baseline-4553ca0.json):
  all 686 resource entries match; five existing templates spill in both builds.
  The sm_90 zero-spill gate remains failed.

Measured single-GPU S1 runs (source `4553ca0`):

- [First rough decode](s1-first-decode-4553ca0.json): **104.2 tok/s**, 10 prompt
  IDs / 32 output IDs (31 timed decode tokens), nospec, B=1, BF16 KV, temp=0.
  This snapshot was saved before the full suite completed.
- [Complete repeatability suite](s1-nospec-4553ca0.json): five prompts, 15 requests,
  480 output IDs; 320 reset/fresh-process comparisons, zero mismatches.
  The 2050/2052-token prompts exercise the 2051 boundary. max_seq=4096 is a
  scratch/configuration limit here, not a validated long-context limit.
- [Additional S1 checks](s1-extra-4553ca0.json): serial recomputation of the same
  prefixes at 2051/2052 agrees with graph continuation; a 10-row full-vocabulary
  logits dump contains 2,483,200 finite FP16 values and its last argmax matches
  decode. Unsupported Turing modes are rejected explicitly.

These are bring-up checks. They do not establish speculative Gate A,
KLD/accuracy Gate B, sampling distribution equivalence or long-context quality.
The rough decode rate includes token streaming and host synchronization.

Review follow-up on source `0c0bf6a`:

- [S1 retest and hybrid-dump regression](s1-hybrid-dump-0c0bf6a.json): all 480
  output IDs match the earlier build. A frontend including the production dump
  implementation measures 400 CPU work epochs with forced hybrid offload; its
  logits match the resident production executable byte-for-byte.
- [Review checks and initial GSM8K-200 baseline](s1-review-0c0bf6a.json):
  195/200 correct (97.5%), greedy, thinking off, max_new=512; one capped output.
  Dataset/tokenizer/template hashes and all output IDs are recorded. This is a
  measured initial baseline; Ampere/BF16 regression acceptance remains open.

Saved 2× NVLink TP2 short3-panel records (Q4SM-51):

- [TP2 Stage B.1.1 short3 panel](q4sm51-tp2-stage-b1-1.json): UD-IQ4_XS
  control, UD-Q6_K and Q8_0 prefill/decode/E2E/accept with protocol hashes and
  the full engine sha256.
- [Q8_0 TP2 stile short3 panel](q4sm51-q8-tp2-stile.json): base / `gu` /
  `gu+dn` measurements, deltas and Gate A parity for the PR #36 Q8_0 stile
  path (base Q8_0 pack, not the Uncensored fine-tune).
- [Q6_K TP2 stile short3 panel](q4sm51-q6-tp2-stile.json): base / `gu` /
  `gu+dn` measurements, deltas, coverage, memcheck and Gate A parity for the
  PR #40 Q6_K stile path; `gu+dn` is the default on TP2 after the follow-up
  (disable with `Q4SM_TP2_Q6_STILE=0`).
