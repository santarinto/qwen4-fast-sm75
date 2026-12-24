"""Reconstruct PP2 expert inputs for raw token 25 from the pinned GGML trunk oracle."""
import argparse
import json
from pathlib import Path

import numpy as np

from s24 import Model
from test_engine_block7 import block7_reference
from test_engine_input import IDS
from test_engine_mla import mla_reference_merge
from test_engine_moe import base_digest, block4_routing_reference


def write_inputs(model, trunk, output):
    hashes = json.loads((trunk / "hashes.json").read_text())
    ids = IDS[-1:]
    if list(ids) != [25]:
        raise ValueError("expected the raw ID 25 fixture")
    for layer in (8, 23, 24, 41, 44):
        if base_digest(model, layer) != hashes[str(layer)][0]:
            raise ValueError(f"base weights mismatch at layer {layer}")
        if layer == 8:
            incoming = block7_reference(model, [IDS, ids])[1][7]["out"]
        else:
            with np.load(trunk / f"ref{layer-1}.npz") as previous:
                incoming = previous["out"]
        if layer % 4 == 3:
            routing = mla_reference_merge(model, ids, layer, incoming)[0]
        else:
            routing = block4_routing_reference(model, ids, layer, incoming)
        with np.load(trunk / f"ref{layer}.npz") as oracle:
            for key in ("router_ids", "router_weights"):
                np.testing.assert_array_equal(routing[key], oracle[key])
            with (output / f"{layer}.input").open("xb") as dst:
                for array, count in ((routing["ffn_norm"], 4096), (oracle["router_weights"], 8),
                                     (oracle["routed"], 4096)):
                    if array.size != count or not np.isfinite(array).all() or not array.any():
                        raise ValueError(f"invalid input at layer {layer}")
                    dst.write(array.astype("<f4").tobytes())
            print(layer, routing["router_ids"].tolist(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "trunk", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with Model(sorted(args.model.glob("GLM-*.gguf"))) as model:
        write_inputs(model, args.trunk, args.output)
