"""Complete recurrent+dense block zero and dense stack 0..2 on S24."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from parity import Block
from s24 import Model
from test_engine_input import ENGINE, IDS
from test_engine_kda import F32, HASHES, Oracle
from test_glm import sparse_shards


DENSE_HASHES = {
    "ffn_down.weight": "62ad3546b549681eb4d3102a8f62c1542de6e6cc82268d832c09cfe5b44837a5",
    "ffn_gate.weight": "39a077e09fb1a48ee4aed5bb9b9620be22cf7f516c1cebc54db49f5a0e61b2ab",
    "ffn_norm.weight": "a5d8e2968138f59edc1bdaf0d7877a7c2db9ab062dd271f6f9258cc2d29d85db",
    "ffn_up.weight": "196e7818cb904b03caaabfaaa27439349843f9c34de8838a07aae2d46b9aeac0",
    "hc_ffn_base.weight": "40776827910d6aba05204588d22523080d8c494b5383e076033af62b7e23b67d",
    "hc_ffn_fn.weight": "f5d984ed3cb920f5c4bec28aff52a1f3366f99112cd1491bf2886a134bd9a276",
    "hc_ffn_scale.weight": "0a3ae64d1efb29172aa8b4b45afe354a34393a3a880fee2f7306a13d94633daf",
}
LAYERS = (0, 1, 2)
LAYER_DIMS = (4, 4096)
LAYER_HASHES = {
    1: "79a50821070ff3704f37317cfd6a33dddb52c986b65572d3234c6198f3064ee0",
    2: "eae37150109a0ed85575c17a0051b58e7c783bf431ab0f060790f0f6e114ecf6",
}


def invoke(paths, ids):
    return subprocess.run([ENGINE, "--glm-s24-block0", *paths, "--ids", ",".join(map(str, ids))],
                          capture_output=True, timeout=90)


def invoke_dense(paths, ids):
    return subprocess.run([ENGINE, "--glm-s24-dense", *paths, "--ids", ",".join(map(str, ids))],
                          capture_output=True, timeout=120)


def unpack_dense(data, n):
    rows = np.frombuffer(data, "<f4")
    assert rows.size == n * len(LAYERS) * 4 * 4096, rows.size
    return rows.reshape(n, len(LAYERS), *LAYER_DIMS)


def attention_reference(model, inputs, layer, oracle):
    weights = [np.frombuffer(model.read(f"blk.{layer}.{name}.weight"), "<f4")
               for name in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "attn_norm")]
    n = len(inputs)
    norm = np.empty((n, 4096), np.float32)
    post = np.empty((n, 4), np.float32)
    comb = np.empty((n, 16), np.float32)
    oracle.ops.mix.argtypes = [ct.c_int] + [F32]*8
    if oracle.ops.mix(n, inputs, *weights, norm, post, comb):
        raise RuntimeError(f"attention mix layer {layer}")
    return dict(norm=norm, post=post, comb=comb)


def dense_layer_reference(model, inputs, layer, oracle):
    ops = oracle.ops
    ops.merge_hc.argtypes = [ct.c_int] + [F32]*5
    ops.mix.argtypes = [ct.c_int] + [F32]*8
    ops.swiglu.argtypes = [ct.c_int]*2 + [F32]*3
    n = len(inputs)
    attn = attention_reference(model, inputs, layer, oracle)
    projected = oracle.run(attn["norm"])["output"]
    mid = np.empty_like(inputs)
    if ops.merge_hc(n, projected, inputs, attn["post"], attn["comb"], mid):
        raise RuntimeError(f"attention merge layer {layer}")
    weights = [np.frombuffer(model.read(f"blk.{layer}.{key}.weight"), "<f4")
               for key in ("hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale", "ffn_norm")]
    norm = np.empty_like(projected)
    post, comb = np.empty_like(attn["post"]), np.empty_like(attn["comb"])
    if ops.mix(n, mid, *weights, norm, post, comb):
        raise RuntimeError(f"ffn mix layer {layer}")
    act = np.empty((n, 12288), np.float32)
    if ops.swiglu(n, 12288, oracle.rows("ffn_gate", norm), oracle.rows("ffn_up", norm), act):
        raise RuntimeError(f"swiglu layer {layer}")
    out = np.empty_like(inputs)
    if ops.merge_hc(n, oracle.rows("ffn_down", act), mid, post, comb, out):
        raise RuntimeError(f"ffn merge layer {layer}")
    return mid, norm, out


def dense_reference(model, ids, layer=0):
    inputs = Block(model).embedding(ids).astype("<f4")[:, None, :].repeat(4, axis=1)
    mid, norm, out = dense_layer_reference(model, inputs, layer, Oracle(model, layer))
    n = len(ids)
    return mid.reshape(n, -1), norm, out.reshape(n, -1)


def dense_stack_reference(model, ids, layers=LAYERS):
    inputs = Block(model).embedding(ids).astype("<f4")[:, None, :].repeat(4, axis=1)
    outputs = []
    for layer in layers:
        _, _, out = dense_layer_reference(model, inputs, layer, Oracle(model, layer))
        outputs.append(out)
        inputs = out
    return np.stack(outputs, axis=1)


def layer_digest(model, layer):
    digest = hashlib.sha256()
    for name in sorted(k for k in model.tensors if k.startswith(f"blk.{layer}.")):
        digest.update(model.read(name))
    return digest.hexdigest()


@unittest.skipUnless(ENGINE, "set Q4IQ_ENGINE")
class DenseTests(unittest.TestCase):
    def test_wrong_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = invoke(sparse_shards(Path(tmp), bad="blk.0.ffn_down.weight"), [0])
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(b"ffn_down.weight", run.stderr)
            self.assertEqual(run.stdout, b"")

    def test_wrong_layer2_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = invoke_dense(sparse_shards(Path(tmp), bad="blk.2.ffn_down.weight"), [0])
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(b"ffn_down.weight", run.stderr)
            self.assertEqual(run.stdout, b"")


@unittest.skipUnless(ENGINE and os.environ.get("GLM_MODEL_DIR"), "requires engine and real S24")
class RealDense(unittest.TestCase):
    def test_block(self):
        paths = sorted(Path(os.environ["GLM_MODEL_DIR"]).glob("GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf"))
        with Model(paths) as model:
            for name, digest in {**HASHES, **DENSE_HASHES}.items():
                self.assertEqual(hashlib.sha256(model.read("blk.0."+name)).hexdigest(), digest, name)
            for ids in (IDS, IDS[-1:]):
                run = invoke(paths, ids)
                self.assertEqual(run.returncode, 0, run.stderr)
                got = np.split(np.frombuffer(run.stdout, "<f4").reshape(len(ids), 36864), [16384, 20480], axis=1)
                for key, value, want in zip(("mid", "norm", "out"), got, dense_reference(model, ids)):
                    with self.subTest(n=len(ids), field=key):
                        print(f"n={len(ids)} {key} max_abs={np.abs(value-want).max():.9g}", flush=True)
                        self.assertTrue(np.isfinite(value).all() and np.any(value))
                        np.testing.assert_allclose(value, want, atol=1e-4, rtol=1e-4)


@unittest.skipUnless(ENGINE and os.environ.get("GLM_MODEL_DIR"), "requires engine and real S24")
class RealDenseStack(unittest.TestCase):
    def check_layer_hashes(self, model):
        for layer, expected in LAYER_HASHES.items():
            actual = layer_digest(model, layer)
            self.assertEqual(actual, expected, layer)

    def test_six_ids_and_standalone_last(self):
        paths = sorted(Path(os.environ["GLM_MODEL_DIR"]).glob("GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf"))
        with Model(paths) as model:
            self.check_layer_hashes(model)
            for ids in (IDS, IDS[-1:]):
                run = invoke_dense(paths, ids)
                self.assertEqual(run.returncode, 0, run.stderr)
                got = unpack_dense(run.stdout, len(ids))
                want = dense_stack_reference(model, ids, LAYERS)
                for layer in LAYERS:
                    value, expected = got[:, layer], want[:, layer]
                    with self.subTest(n=len(ids), layer=layer):
                        print(f"n={len(ids)} layer={layer} max_abs={np.abs(value-expected).max():.9g}", flush=True)
                        self.assertTrue(np.isfinite(value).all() and np.any(value))
                        self.assertTrue(np.isfinite(expected).all() and np.any(expected))
                        np.testing.assert_allclose(value, expected, atol=1e-4, rtol=1e-4)

    def test_prefix_causality(self):
        paths = sorted(Path(os.environ["GLM_MODEL_DIR"]).glob("GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf"))
        with Model(paths) as model:
            self.check_layer_hashes(model)
        full_run = invoke_dense(paths, IDS)
        self.assertEqual(full_run.returncode, 0, full_run.stderr)
        full = unpack_dense(full_run.stdout, len(IDS))
        for n in (1, 3):
            run = invoke_dense(paths, IDS[:n])
            self.assertEqual(run.returncode, 0, run.stderr)
            part = unpack_dense(run.stdout, n)
            for layer in LAYERS:
                with self.subTest(n=n, layer=layer):
                    err = np.abs(part[:, layer] - full[:n, layer]).max()
                    print(f"prefix={n} layer={layer} max_abs={err:.9g}", flush=True)
                    self.assertEqual(part[:, layer].tobytes(), full[:n, layer].tobytes())


if __name__ == "__main__":
    unittest.main()
