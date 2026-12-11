#!/usr/bin/env bash
# Compare identical probes built against main and the current CUDA loaders.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?Usage: verify_iq_opt1_opt2.sh NEW_RESULTS_DIRECTORY}
mkdir "$out"
out=$(cd "$out" && pwd)
exec > >(tee "$out/verification.log") 2>&1
git archive ad487046788bf6c6e01d1645e8d43538fa489328 csrc | tar -x -C "$out"
nvcc --version
nvidia-smi --query-gpu=index,name,compute_cap,driver_version --format=csv
for gpu in 0 1; do
  cc=$(nvidia-smi -i "$gpu" --query-gpu=compute_cap --format=csv,noheader,nounits)
  [[ $cc == 7.5 ]] || { echo "Expected sm_75 on GPU $gpu, got $cc" >&2; exit 1; }
done
for rev in base candidate; do
  inc=$PWD/csrc; [[ $rev == candidate ]] || inc=$out/csrc
  for p in iq_mmvq_load iq2_xs_prefill; do
    nvcc -O3 --use_fast_math -std=c++17 -arch=sm_75 -I"$inc" "tests/${p}_test.cu" -o "$out/$rev-$p"
  done
done
export CUDA_DEVICE_ORDER=PCI_BUS_ID
for gpu in 0 1; do
  export CUDA_VISIBLE_DEVICES=$gpu
  for rev in base candidate; do
    compute-sanitizer --tool memcheck --padding 32 --error-exitcode 3 \
      "$out/$rev-iq_mmvq_load" "$out/$rev-$gpu-load.bin"
    # Two formats x two alignments x four bytes per output, summed across the cases.
    load_bytes=$((2 * 2 * 4 * (3 * 5 * 3 + 2 * 20 * 3 + 20 * 8 + 5 * 3 + 8 * 2048)))
    test "$(wc -c < "$out/$rev-$gpu-load.bin")" -eq "$load_bytes"
    for b in 5 6 7 8 63 64 65; do
      compute-sanitizer --tool memcheck --padding 32 --error-exitcode 3 \
        "$out/$rev-iq2_xs_prefill" "$b" "$out/$rev-$gpu-$b.bin"
      test "$(wc -c < "$out/$rev-$gpu-$b.bin")" -eq $((64 * b * 16 * 36))
    done
  done
  for case in load 5 6 7 8 63 64 65; do
    cmp "$out/base-$gpu-$case.bin" "$out/candidate-$gpu-$case.bin"
  done
done
