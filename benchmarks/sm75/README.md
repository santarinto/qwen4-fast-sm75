# sm_75 measurements

Q4SM-7 is an S1 bring-up, not a release qualification. Store directly measured,
sanitized artifacts here using the protocol in [SM75-S1.md](../../docs/SM75-S1.md).
A build or a skipped GPU run is not an inference result. No decode speed is
claimed until a real model run has produced and saved a measurement.

Recorded evidence:

- [sm_75 linked executable and busy GPU skip](s1-build-4553ca0.json):
  686 kernels, zero STACK/LOCAL; no model inference or decode speed.
- [CI compilation and resources](s1-ci-b2323a0.json):
  sm_75/80/86/89 pass with zero STACK/LOCAL.
- [sm_90 comparison against main](s1-sm90-baseline-4553ca0.json):
  all 686 resource entries match; five existing templates spill in both builds.
  The sm_90 zero-spill gate remains failed.
