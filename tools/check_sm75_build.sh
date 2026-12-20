#!/usr/bin/env bash
# CPU-only ISA checks. No executable or kernel is launched.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
NVCC_BIN="${NVCC:-nvcc}"
CUOBJDUMP_BIN="${CUOBJDUMP:-cuobjdump}"
OUTPUT_DIR="${1:?Usage: check_sm75_build.sh <output-directory> [extra nvcc arguments...]}"
shift
if ! command -v python3 >/dev/null 2>&1; then
  echo "ERROR: python3 is required for the sm_75 PTX/SASS checks." >&2
  exit 127
fi
mkdir -p "${OUTPUT_DIR}"
# Compile the probe source once: the object embeds both sm_75 SASS and
# compute_75 PTX, so the ISA/resource checks and tile test reuse it instead of
# compiling tests/sm75_isa_probe.cu three separate times.
"${NVCC_BIN}" -O3 -std=c++17 --use_fast_math -Icsrc "$@" \
  -gencode=arch=compute_75,code=sm_75 \
  -gencode=arch=compute_75,code=compute_75 \
  -Xptxas=-warn-spills -c tests/sm75_isa_probe.cu -o "${OUTPUT_DIR}/probe-sm75.o"
"${CUOBJDUMP_BIN}" --dump-resource-usage "${OUTPUT_DIR}/probe-sm75.o" > "${OUTPUT_DIR}/probe-sm75.resources"
"${CUOBJDUMP_BIN}" --dump-sass "${OUTPUT_DIR}/probe-sm75.o" > "${OUTPUT_DIR}/probe-sm75.sass"
"${CUOBJDUMP_BIN}" --dump-ptx "${OUTPUT_DIR}/probe-sm75.o" > "${OUTPUT_DIR}/probe-sm75.ptx"
# Compile and link the numerical test as part of the compile-only gate.
"${NVCC_BIN}" -O3 -std=c++17 --use_fast_math -Icsrc "$@" -arch=sm_75 \
  tests/sm75_tile_probe_test.cu "${OUTPUT_DIR}/probe-sm75.o" -o "${OUTPUT_DIR}/sm75-tile-test"
python3 - "${OUTPUT_DIR}" <<'PY'
import re, sys
from pathlib import Path
p = Path(sys.argv[1])
ptx = (p / 'probe-sm75.ptx').read_text()
assert '.target sm_75' in ptx
assert 'mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32' in ptx
assert 'mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32' in ptx
assert not re.search(r'mma\.[^;]*\.bf16', ptx)
assert not re.search(r'mma\.[^;]*\.m16n8k(?:16|32)\.', ptx)
res = (p / 'probe-sm75.resources').read_text()
functions = re.split(r'Function\s+\S+:', res)[1:]
assert len(functions) == 4
for function in functions:
    for field in ('STACK', 'LOCAL'):
        values = re.findall(rf'\b{field}:\s*(\d+)\b', function)
        assert len(values) == 1 and int(values[0]) == 0, (field, values)
sass = (p / 'probe-sm75.sass').read_text()
assert 'IMMA' in sass and 'HMMA' in sass
print('sm_75 probes: INT8/FP16 MMA and BF16 storage compiled; STACK/LOCAL=0. Numerical tests pending.')
PY
