"""Cold payload of the 5-token trace, without prefetch, overlap or timing."""
import argparse
import json
from pathlib import Path

import numpy as np

from block3 import IDS, read_dump
from s24 import schema, GGML_INFO


def account(probe):
    sizes = {}
    dense = 0
    for name, kind, ne in schema():
        if name.startswith("blk.45.") or name == "token_embd.weight" or not kind:
            continue
        _, block, size = GGML_INFO[kind]
        nbytes = int(np.prod(ne))//block*size
        if "_exps.weight" in name:
            layer = int(name.split(".")[1])
            sizes[layer] = sizes.get(layer,0)+nbytes//ne[-1]
        else:
            dense += nbytes
    if set(sizes) != set(range(3,45)):
        raise ValueError("wrong trunk schema")
    slots = np.zeros((len(IDS),2),np.int64)
    cold = np.zeros_like(slots)
    unique = np.zeros_like(slots)
    pp2 = np.zeros_like(slots)
    for layer, size in sizes.items():
        ids = read_dump(probe, f"ffn_moe_topk-{layer}", "<i4").reshape(len(IDS),8)
        seen = set()
        for t, row in enumerate(ids):
            if row.min()<0 or row.max()>=288 or len(set(row)) != 8:
                raise ValueError("invalid expert trace")
            for expert in row:
                rank = expert%2
                slots[t,rank] += 1
                if expert not in seen:
                    seen.add(expert)
                    unique[t,rank] += 1
                    cold[t,rank] += size
                    pp2[t,int(layer>=24)] += size
    return dict(ids=IDS,slots_per_token=slots.tolist(),new_slots_per_token=unique.tolist(),
                new_expert_bytes=cold.tolist(), routed_by_parity=cold.sum(0).tolist(),
                routed_by_stage=pp2.sum(0).tolist(), dense_and_head_bytes=dense,
                unique=int(unique.sum()), total=int(slots.sum()),
                repeated_bytes=sum(sizes.values())*len(IDS)*8-int(cold.sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("probe",type=Path)
    print(json.dumps(account(parser.parse_args().probe),indent=2))
