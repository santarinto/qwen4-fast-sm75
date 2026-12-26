"""Layers 5..7 KDA/MLA + MoE fixture against the pinned GGML CPU oracle."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from s24 import Model
from test_engine_input import ENGINE, IDS
from test_engine_kda import Oracle
from test_engine_mla import mla_reference_merge
from test_engine_moe import (
    BLOCK4_FIELDS,
    base_digest,
    block4_reference,
    block4_routing_reference,
    expert_digest,
    moe_ffn_reference,
)
from test_glm import sparse_shards


LAYERS = (5, 6, 7)
RECORD_BYTES = sum(np.dtype(dtype).itemsize * count for _, count, dtype in BLOCK4_FIELDS)
BASE_DIGESTS = {
    5: "939f0f1a0c4132f8000cb1191e744ed1f3691bd1ce3cd386014881a923ea33d5",
    6: "917c22ea35622b078b73801264a6419d677eebebbdcf09c643f5af8041bd4859",
    7: "27f27c279f17297cf2e81d6ccb91c5d41f7521db449d40242e6193c0e0ec2936",
}
EXPERTS_DIGESTS = {
    5: "1f4eb360a3a24837619ab670ee956a8d65ab7b0aa2e0d91eaf4d881522dde662",
    6: "5fc9888cae4d34807a63d4ea6c1862583bdbe8564a14d6ab28d68c4eb2e2bb69",
    7: "e083b94c5fc588a38e8823b756232bf1d1974d4963c473c695584675375439a9",
}


def invoke(paths, ids):
    return subprocess.run(
        [ENGINE, "--glm-s24-block7", *paths, "--ids", ",".join(map(str, ids))],
        capture_output=True, timeout=900)


def unpack(data, n):
    total = n * len(LAYERS) * RECORD_BYTES
    if len(data) != total:
        raise ValueError(f"expected {total} bytes, got {len(data)}")
    out = {layer: {name: np.empty((n, count), dtype=dtype)
                   for name, count, dtype in BLOCK4_FIELDS}
           for layer in LAYERS}
    offset = 0
    for token in range(n):
        for layer in LAYERS:
            for name, count, dtype in BLOCK4_FIELDS:
                size = np.dtype(dtype).itemsize * count
                out[layer][name][token] = np.frombuffer(
                    data, dtype=dtype, count=count, offset=offset)
                offset += size
    if offset != total:
        raise ValueError((offset, total))
    for layer in LAYERS:
        out[layer]["out"] = out[layer]["out"].reshape(n, 4, 4096)
    return out


def block7_reference(model, sequences):
    current = [block4_reference(model, ids)["out"] for ids in sequences]
    results = [{} for _ in sequences]
    for layer in LAYERS:
        routings = []
        for ids, incoming in zip(sequences, current):
            if layer == 7:
                mla, mid, post, comb = mla_reference_merge(
                    model, ids, layer=layer, incoming=incoming)
                routings.append(dict(mla, mid=mid, post=post, comb=comb))
            else:
                routings.append(block4_routing_reference(
                    model, ids, layer=layer, incoming=incoming))
        selected = sorted({int(x) for routing in routings
                           for x in routing["router_ids"].ravel()})
        digest = expert_digest(model, selected, layer)
        if digest != EXPERTS_DIGESTS[layer]:
            raise AssertionError(f"layer{layer} experts digest mismatch: {digest}")
        print(f"layer={layer} experts={len(selected)} digest={digest}", flush=True)
        for i, routing in enumerate(routings):
            oracle = Oracle(model, layer)
            got = moe_ffn_reference(
                model, layer, oracle, routing["ffn_norm"], routing["mid"],
                routing["post"], routing["comb"], routing["router_ids"],
                routing["router_weights"])
            results[i][layer] = dict(
                router_ids=routing["router_ids"],
                router_weights=routing["router_weights"], **got)
            current[i] = got["out"]
    return results


@unittest.skipUnless(ENGINE, "set Q4IQ_ENGINE to a built engine_iq binary")
class Block7Tests(unittest.TestCase):
    def test_reject_bad_down_bank(self):
        with tempfile.TemporaryDirectory() as tmp:
            key = "blk.7.ffn_down_exps.weight"
            run = invoke(sparse_shards(Path(tmp), bad=key), [0])
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(key.encode(), run.stderr)
            self.assertEqual(run.stdout, b"")

    def test_reject_ninth(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = invoke(sparse_shards(Path(tmp)), IDS + IDS[:3])
            self.assertNotEqual(run.returncode, 0)
            self.assertEqual(run.stdout, b"")
            self.assertTrue(run.stderr.strip())


@unittest.skipUnless(ENGINE and os.environ.get("GLM_MODEL_DIR"), "requires engine and real S24")
class RealBlock7(unittest.TestCase):
    def test_six_ids_and_fresh_last(self):
        paths = sorted(Path(os.environ["GLM_MODEL_DIR"]).glob(
            "GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf"))
        with Model(paths) as model:
            for layer in LAYERS:
                self.assertEqual(base_digest(model, layer), BASE_DIGESTS[layer])
            sequences = (IDS, IDS[-1:])
            references = block7_reference(model, sequences)
            for index, ids in enumerate(sequences):
                run = invoke(paths, ids)
                self.assertEqual(run.returncode, 0, run.stderr)
                got_all = unpack(run.stdout, len(ids))
                for layer in LAYERS:
                    got = got_all[layer]
                    want = references[index][layer]
                    for name, _, _ in BLOCK4_FIELDS:
                        value, expected = got[name], want[name]
                        with self.subTest(n=len(ids), layer=layer, field=name):
                            if name == "router_ids":
                                np.testing.assert_array_equal(value, expected)
                                print(f"n={len(ids)} layer={layer} {name} exact", flush=True)
                                continue
                            value = value.reshape(len(ids), -1)
                            expected = expected.reshape(len(ids), -1)
                            err = float(np.abs(value - expected).max())
                            print(f"n={len(ids)} layer={layer} {name} "
                                  f"max_abs={err:.9g}", flush=True)
                            self.assertTrue(np.isfinite(value).all() and np.any(value))
                            self.assertTrue(np.isfinite(expected).all() and np.any(expected))
                            np.testing.assert_allclose(value, expected, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
