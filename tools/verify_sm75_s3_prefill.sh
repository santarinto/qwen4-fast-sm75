#!/usr/bin/env bash
# Run on one reserved sm_75 GPU. Private logs and logits stay in temporary storage.
set -euo pipefail
engine=${1:?Usage: verify_sm75_s3_prefill.sh ENGINE MODEL PLE_GGUF}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
args=(--model "${2:?missing model}" --ple-gguf "${3:?missing PLE}" --mode nospec
      --kv bf16 --max-seq 4096 --temp 0 --stop-ids -1 --max-new 8 --ids-file "$scratch/ids")
export Q4SM_IQ_MATMUL_MODE=auto
python3 - >"$scratch/ids" <<'PY'
for n in (1, 7, 8, 16, 63, 64, 65, 129):
    print(','.join(str(198 + (31*i + n) % 8192) for i in range(n)))
PY
for chunk in 1 64; do
    export Q4SM_PF_CHUNK=$chunk
    "$engine" "${args[@]}" >"$scratch/run.$chunk"
    grep -q "^sm_75 S3: pf_chunk=$chunk " "$scratch/run.$chunk"
    "$engine" "${args[@]}" --dump-logits "$scratch/logits.$chunk" >"$scratch/dump.$chunk"
done
python3 - "$scratch" <<'PY'
from pathlib import Path
import re, struct, sys
import numpy as np

root = Path(sys.argv[1])
lengths = [1, 7, 8, 16, 63, 64, 65, 129]
runs, rates, logits = [], [], []
for chunk in (1, 64):
    text = (root / f'run.{chunk}').read_text()
    rows = re.findall(r'^ALL_NOSPEC_IDS:([0-9,]+)$', text, re.M)
    if len(rows) != len(lengths) or any(len(r.split(',')) != 8 for r in rows):
        sys.exit('Incomplete token outputs')
    runs.append(rows)
    rates.append([float(x) for x in re.findall(r'^\[NOSPEC\].*prefill=([0-9.]+) tok/s', text, re.M)])
    path = root / f'logits.{chunk}'
    with path.open('rb') as f:
        header = struct.unpack('<4I', f.read(16))
    if header != (0x474c3451, sum(lengths), 248320, 16) or path.stat().st_size != 16 + 2*header[1]*header[2]:
        sys.exit('Incomplete logits dump')
    logits.append(np.memmap(path, dtype='<f2', mode='r', offset=16, shape=header[1:3]))
if any(len(r) != len(lengths) or not all(x > 0 for x in r) for r in rates):
    sys.exit('Missing prefill throughput')
print('prompt_tokens,serial_tok_s,batched_tok_s,speedup')
pos = 0
for i, n in enumerate(lengths):
    if runs[0][i] != runs[1][i]:
        sys.exit(f'Greedy token mismatch at prompt length {n}')
    for j in range(pos, pos+n):
        a, b = (m[j] for m in logits)
        if not np.isfinite(a).all() or not np.array_equal(a,b):
            sys.exit(f'Logits mismatch or nonfinite value at prompt length {n}, row {j-pos}')
    pos += n
    print(f'{n},{rates[0][i]},{rates[1][i]},{rates[1][i]/rates[0][i]:.3f}')
PY
compute-sanitizer --tool memcheck --padding 32 --error-exitcode 3 --log-file "$scratch/memcheck" \
    "$engine" "${args[@]}" >"$scratch/checked"
grep -F 'ERROR SUMMARY: 0 errors' "$scratch/memcheck"
