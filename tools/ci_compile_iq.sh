#!/usr/bin/env bash
# Offline compilation/disassembly only; this script never opens a CUDA context.
set -euo pipefail
SM="${1:?Usage: ci_compile_iq.sh <75|80|86|89> <output-directory>}"
OUT="${2:?An output directory is required}"
case "$SM" in 75|80|86|89) ;; *) echo 'Unsupported CI architecture' >&2; exit 2 ;; esac
cd "$(dirname "${BASH_SOURCE[0]}")/.."
NVCC_BIN="${NVCC:-nvcc}"
CUOBJDUMP_BIN="${CUOBJDUMP:-cuobjdump}"
mkdir -p "$OUT"
"$NVCC_BIN" -O3 -std=c++17 --use_fast_math -Icsrc \
  -arch="sm_$SM" --cubin -Xptxas=-warn-spills \
  csrc/engine_iq.cu -o "$OUT/engine.cubin"
"$CUOBJDUMP_BIN" --dump-resource-usage "$OUT/engine.cubin" > "$OUT/engine.resources"
"$CUOBJDUMP_BIN" --dump-sass "$OUT/engine.cubin" > "$OUT/engine.sass"
if [[ "$SM" == 75 ]]; then
  bash tools/check_sm75_build.sh "$OUT"
  bash tools/bench_sm75_dp4a_vs_s8tc.sh "$OUT/opt3" --compile-only
fi
python3 - "$OUT/engine.resources" <<'PY'
import re, sys
from pathlib import Path
text = Path(sys.argv[1]).read_text()
values = re.findall(r'(?:STACK|LOCAL):\s*(\d+)', text)
assert values and all(int(n) == 0 for n in values), 'Nonzero STACK/LOCAL in IQ kernels'
print('IQ engine STACK/LOCAL=0')
PY
