#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?Usage: bench_sm75_dp4a_vs_s8tc.sh OUTPUT_DIRECTORY}
mkdir -p "$out"
"${NVCC:-nvcc}" -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_75 -Xptxas=-v \
    tests/sm75_dp4a_vs_s8tc_bench.cu -lcublas -o "$out/bench" 2>"$out/ptxas.log"
python3 tools/check_ptxas_spills.py "$out/ptxas.log"
if [[ ${2:-} == --compile-only ]]; then exit 0; fi
"$out/bench" | tee "$out/latency.csv"
