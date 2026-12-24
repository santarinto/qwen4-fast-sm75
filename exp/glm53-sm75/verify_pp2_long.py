"""Teacher-force the candidate IDs through pinned GGML, checking every prefix.

The only inputs to the oracle are the model and the prompt plus previous
candidate IDs. Device tensors are read solely by the comparison code.
"""
import argparse
from pathlib import Path

import numpy as np

from block3 import select
from parity import Block
from s24 import Model
from test_engine_dense import dense_layer_reference
from test_engine_kda import Oracle
from test_engine_mla import mla_reference_merge
from test_engine_moe import block4_routing_reference, moe_ffn_reference
from test_engine_trunk import head_reference


class StateOracle(Oracle):
    def run(self, x):
        self.snapshot = super().run(x)
        return self.snapshot


def verify(model, prompt, outputs, dump, routes):
    ids = prompt + outputs[:-1]
    n = len(ids)
    if (len(prompt), len(outputs)) != (128, 17):
        raise ValueError("expected 128 prompt IDs and 17 greedy predictions")
    for length in range(1, n+1):
        # Every possible ranking retains all complete groups, then the tail.
        np.testing.assert_array_equal(select(np.arange(length//4), length), np.arange(length))
    with open(routes) as f:
        records = [list(map(int, line.split()[2:])) for line in f if line.startswith("s24 route ")]
    records = np.asarray(records).reshape(n, 42, 10)
    np.testing.assert_array_equal(records[:, :, 0], np.repeat(np.arange(n)[:, None], 42, axis=1))
    np.testing.assert_array_equal(records[:, :, 1], np.tile(np.arange(3, 45), (n, 1)))
    data = np.memmap(dump, dtype="<f4", mode="r")
    at = n*45*4096
    projections = data[:at].reshape(n, 45, 4096)
    failures = []

    def compare(label, actual, expected, tol=1e-4):
        err = np.abs(actual-expected)
        ok = np.isfinite(actual).all() and np.isfinite(expected).all()
        ok = ok and np.allclose(actual, expected, atol=tol, rtol=tol)
        print(layer, label, "max_abs", float(err.max()), "ok", bool(ok), flush=True)
        if not ok:
            failures.append((layer, label, np.unravel_index(err.argmax(), err.shape)))

    residual = Block(model).embedding(ids).astype("<f4")[:, None, :].repeat(4, axis=1)
    for layer in range(45):
        oracle = StateOracle(model, layer)
        if layer < 3:
            _, _, residual = dense_layer_reference(model, residual, layer, oracle)
        elif layer % 4 == 3:
            a, mid, post, comb = mla_reference_merge(model, ids, layer, residual)
            a.update(mid=mid, post=post, comb=comb)
            compare("mla_kv", data[at:at+n*512].reshape(n, 512), a["kv"])
            at += n*512
            compare("mla_out", projections[:, layer], a["output"])
        else:
            a = block4_routing_reference(model, ids, layer, residual, oracle)
        if layer % 4 != 3:
            ref = oracle.snapshot
            compare("kda_out", projections[:, layer], ref["output"])
            compare("history", data[at:at+9*8192], ref["raw"][-3:].ravel(), 2e-5)
            at += 9*8192
            compare("scan", data[at:at+8192*128], ref["state"])
            at += 8192*128
        if layer >= 3:
            bad = np.flatnonzero((a["router_ids"] != records[:, layer-3, 2:]).any(axis=1))
            if len(bad):
                print(layer, "routing mismatch positions", bad.tolist(), flush=True)
                failures.append((layer, "routing", int(bad[0])))
            residual = moe_ffn_reference(model, layer, oracle, a["ffn_norm"], a["mid"],
                                         a["post"], a["comb"], a["router_ids"],
                                         a["router_weights"])["out"]
    if at != data.size:
        raise ValueError("trailing state data")
    greedy = []
    for i in range(len(outputs)):
        _, logits = head_reference(model, residual[:len(prompt)+i])
        if not np.isfinite(logits).all():
            raise ValueError("non-finite reference logits")
        greedy.append(int(logits.argmax()))
    print("GGML conditioned on candidate prefixes", greedy, "native", outputs, flush=True)
    if failures or greedy != outputs:
        raise AssertionError((failures, "mismatched predictions",
                              [i for i, (x, y) in enumerate(zip(greedy, outputs)) if x != y]))
    print("LONG PARITY PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("wire", type=Path)
    parser.add_argument("dump", type=Path)
    parser.add_argument("routes", type=Path)
    parser.add_argument("shards", nargs=3, type=Path)
    args = parser.parse_args()
    cmd, answer = args.wire.read_text().splitlines()
    if not cmd.startswith("GEN 17 "):
        raise ValueError(cmd)
    with Model(args.shards) as model:
        verify(model, list(map(int, cmd[7:].split(","))), list(map(int, answer.split())),
               args.dump, args.routes)
