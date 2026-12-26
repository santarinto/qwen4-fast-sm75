"""Block-0 S24 causal attention against the pinned GGML CPU graph."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from s24 import Model
from test_engine_input import ENGINE, IDS
from test_engine_mhc import native, reference
from test_engine_query import DIGEST
from test_glm import sparse_shards


HASHES = {
    "attn_q.weight": DIGEST,
    "attn_k.weight": "964d58466e17da0e7859d3d61c9c441f354e7d52c1747f24121eed20b637d2c3",
    "attn_v.weight": "1d6c321715d073191a60293754df399c7ed6cc036896fd8de8a5d20479dcef80",
    "attn_output.weight": "9a8cff56e3efc04435a48c7714692e6f8da1394b8aff7d8f30f011b6316ea32e",
    "ssm_a": "07a5d3293f7537e521b9276c7b9245806280e9e17a50534714fcb15aadc3500d",
    "ssm_beta.weight": "061deec2fe4f1a860014feb943926c4c23b6b638206e3aceb11c209059fcfce9",
    "ssm_conv1d_k.weight": "20f9097d3a35d79172e17420189096072d985a9702d0813d6565d615c376b451",
    "ssm_conv1d_q.weight": "873beae9e4fca9413dbc3bcceb56da54fa38f42ab0c5e424f1ef7ac68358ba86",
    "ssm_conv1d_v.weight": "9b3703307ceafae0c6c06002f4de9675a6399697578c731a2a7bd61edab8388d",
    "ssm_dt.bias": "6acb4588a9ec1c2f8e936c4b003860adbdc09aebf9f015114f4f9888473ddb64",
    "ssm_f_a.weight": "93dc9dca3888c0c9ecb81893dba77044d1d8d1b7c3cc8989c53f0436435897c9",
    "ssm_f_b.weight": "8ba624175b9abe8202e93a07846549d9a38932bbf2f511cdb6695b67114266bd",
    "ssm_g_a.weight": "1e8156bd9a0a3d66aba2bf7b4fd91c7bbf98914497cfe77cf6d47fb18a463614",
    "ssm_g_b.weight": "849841f0790b135a2d09f42970e3bb44360a3843920c99f41e15b25a15f73000",
    "ssm_norm.weight": "4f3c7e2ad6fbdc6d0fcad5548e7f5db98337abeb5b8cb511d7598e12571b6589",
}
F32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
U8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")


def invoke(paths, ids):
    return subprocess.run([ENGINE, "--glm-s24-kda", *paths, "--ids", ",".join(map(str, ids))],
                          capture_output=True, timeout=60)


def unpack(data, n):
    rows = np.frombuffer(data, "<f4")
    tokens = rows[:-64*128*128].reshape(n, 7*8192+4096)
    qkv, filtered, gated, out = np.split(tokens, [3*8192, 6*8192, 7*8192], axis=1)
    return dict(raw=qkv.reshape(n, 3, 8192), filtered=filtered.reshape(n, 3, 8192),
                gated=gated, output=out, state=rows[-64*128*128:])


class Oracle:
    def __init__(self, model, layer=0):
        self.model = model
        self.layer = layer
        ops = self.ops = ct.CDLL(os.environ.get("GLM_MIX_ORACLE", str(Path(__file__).with_name("q8_ops.so"))))
        for fn in (ops.quantize_row_q8_K, ops.quantize_row_q8_0):
            fn.argtypes = [F32, U8, ct.c_int64]
            fn.restype = None
        ops.dots.argtypes = [ct.c_int]*4 + [U8, U8, F32]
        ops.filter_trace.argtypes = [ct.c_int]*2 + [F32]*3
        ops.recurrence.argtypes = [ct.c_int] + [F32]*10

    def rows(self, name, x):
        key = f"blk.{self.layer}." + name + ".weight"
        t = self.model.tensors[key]
        cols, rows = t.ne
        assert x.shape[1] == cols
        w = np.frombuffer(self.model.read(key), np.uint8)
        encode, group, size = {14: (self.ops.quantize_row_q8_K, 256, 292),
                               12: (self.ops.quantize_row_q8_K, 256, 292),
                               8: (self.ops.quantize_row_q8_0, 32, 34)}[t.kind]
        codes = np.empty(x.size//group*size, np.uint8)
        encode(np.ascontiguousarray(x), codes, x.size)
        y = np.empty((len(x), rows), np.float32)
        if self.ops.dots(t.kind, cols, rows, len(x), w, codes, y):
            raise RuntimeError(key)
        return y

    def run(self, x):
        def f32(name):
            return np.frombuffer(self.model.read(f"blk.{self.layer}." + name), "<f4")

        def lowrank(p):
            return self.rows(f"ssm_{p}_b", self.rows(f"ssm_{p}_a", x))

        n = len(x)
        qkv = np.stack([self.rows("attn_"+p, x) for p in "qkv"], axis=1)
        padded = np.ascontiguousarray(np.pad(qkv.transpose(1, 2, 0), ((0, 0), (0, 0), (3, 0))))
        taps = np.stack([f32(f"ssm_conv1d_{p}.weight") for p in "qkv"])
        filtered = np.empty((3, n, 8192), np.float32)
        for i in range(3):
            if self.ops.filter_trace(n, i < 2, padded[i], taps[i], filtered[i]):
                raise RuntimeError("conv")
        gated = np.empty((n, 8192), np.float32)
        state = np.zeros(64*128*128, np.float32)
        if self.ops.recurrence(n, padded, taps, lowrank("f"), f32("ssm_dt.bias"), f32("ssm_a"),
                               self.rows("ssm_beta", x), lowrank("g"), f32("ssm_norm.weight"), gated, state):
            raise RuntimeError("recurrence")
        return dict(raw=qkv, filtered=filtered.transpose(1, 0, 2), gated=gated,
                    output=self.rows("attn_output", gated), state=state)


@unittest.skipUnless(ENGINE, "set Q4IQ_ENGINE")
class KdaTests(unittest.TestCase):
    def test_wrong_shape(self):
        for key in ("attn_k.weight", "attn_v.weight", "ssm_conv1d_v.weight",
                    "ssm_beta.weight", "attn_output.weight"):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                paths = sparse_shards(Path(tmp), bad="blk.0."+key)
                run = invoke(paths, [0])
                self.assertNotEqual(run.returncode, 0)
                self.assertIn(key.encode(), run.stderr)
                self.assertEqual(run.stdout, b"")

    def test_zero_and_invalid_tap(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = sparse_shards(Path(tmp))
            run = invoke(paths, [0, 0])
            self.assertEqual(run.returncode, 0, run.stderr)
            for field in unpack(run.stdout, 2).values():
                self.assertFalse(field.any())
            with Model(paths) as m:
                t = m.tensors["blk.0.ssm_conv1d_k.weight"]
            with paths[t.shard].open("r+b") as f:
                f.seek(t.offset + t.nbytes - 4)
                f.write(np.float32(np.inf).tobytes())
            run = invoke(paths, [0])
            self.assertIn(b"nonfinite blk.0.ssm_conv1d_k", run.stderr)
            self.assertNotEqual(run.returncode, 0)
            self.assertEqual(run.stdout, b"")


@unittest.skipUnless(ENGINE and os.environ.get("GLM_MODEL_DIR"), "requires engine and real S24")
class RealKda(unittest.TestCase):
    def test_kda(self):
        paths = sorted(Path(os.environ["GLM_MODEL_DIR"]).glob("GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf"))
        with Model(paths) as model:
            for name, digest in HASHES.items():
                self.assertEqual(hashlib.sha256(model.read("blk.0."+name)).hexdigest(), digest, name)
            oracle = Oracle(model)
            for ids in (IDS, IDS[-1:]):
                run = invoke(paths, ids)
                self.assertEqual(run.returncode, 0, run.stderr)
                got = unpack(run.stdout, len(ids))
                for label, x in (("native", native(paths, ids)["norm"]),
                                 ("ggml", reference(model, ids)["norm"])):
                    want = oracle.run(x)
                    for key, value in got.items():
                        with self.subTest(n=len(ids), source=label, field=key):
                            tol = 2e-5 if key in ("raw", "filtered") else 1e-4
                            err = np.abs(value - want[key])
                            maxima = err.max(axis=(0, 2)) if err.ndim == 3 else err.max()
                            print(f"n={len(ids)} input={label} {key} max_abs={maxima}", flush=True)
                            self.assertTrue(np.isfinite(value).all() and np.any(value))
                            np.testing.assert_allclose(value, want[key], atol=tol, rtol=tol)


if __name__ == "__main__":
    unittest.main()
