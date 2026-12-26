"""Block-0 CPU mHC checks. Only the real-data comparison needs the GGML oracle."""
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
from test_glm import sparse_shards

# Fields in each token record, (width, absolute tolerance, relative tolerance).
FIELDS = {"pre": (4, 1e-5, 0), "post": (4, 1e-5, 0), "comb": (16, 1e-5, 0),
          "read": (4096, 2e-6, 2e-5), "norm": (4096, 2e-5, 2e-5)}
WEIGHTS = {
    "hc_attn_fn": "96a938c3340f1d43377a70bc32c7619027b7ded3d86025e213611fdeb20c7042",
    "hc_attn_base": "a2b04183e857d67954da49658f141f9d7546487ce0da3a86ea10292398c157d8",
    "hc_attn_scale": "d098b90c82c458eaac09c2bd3a167234056ba9c83f0fa219ecfa337dcd22c79d",
    "attn_norm": "4edda8b30b1aaad14b8c87ecbb4369479be9e7318ca02b4b76a80aa78d615cf9",
}


def invoke(paths, ids):
    return subprocess.run([ENGINE, "--glm-s24-mhc", *paths, "--ids", ",".join(map(str, ids))],
                          capture_output=True, timeout=30)


def native(paths, ids):
    run = invoke(paths, ids)
    if run.returncode:
        raise RuntimeError(run.stderr.decode())
    widths = [f[0] for f in FIELDS.values()]
    records = np.frombuffer(run.stdout, "<f4").reshape(len(ids), sum(widths))
    return dict(zip(FIELDS, np.split(records, np.cumsum(widths)[:-1], axis=1)))


def reference(model, ids):
    block = Block(model)
    inputs = block.embedding(ids).astype("<f4")[:, None, :].repeat(4, axis=1)
    weights = [block.f32(name + ".weight").astype("<f4") for name in WEIGHTS]
    out = {key: np.empty((len(ids), size), "<f4") for key, (size, _, _) in FIELDS.items()}
    oracle = ct.CDLL(os.environ.get("GLM_MIX_ORACLE", str(Path(__file__).with_name("q8_ops.so"))))
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    oracle.mix_trace.argtypes = [ct.c_int] + [f32]*10
    rc = oracle.mix_trace(len(ids), inputs, *weights, out["norm"], out["post"],
                          out["comb"], out["pre"], out["read"])
    if rc:
        raise RuntimeError(f"mix_trace rc={rc}")
    return out


@unittest.skipUnless(ENGINE, "set Q4IQ_ENGINE")
class MixTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = sparse_shards(self.root)
        with Model(self.paths) as m:
            self.tensors = m.tensors

    def write(self, name, data):
        t = self.tensors[f"blk.0.{name}.weight"]
        with self.paths[t.shard].open("r+b") as f:
            f.seek(t.offset)
            f.write(np.asarray(data, "<f4").tobytes())

    def reject(self, reason):
        run = invoke(self.paths, [0])
        self.assertNotEqual(run.returncode, 0)
        self.assertEqual(run.stdout, b"")
        self.assertIn(reason, run.stderr.decode())

    def test_zero_and_asymmetric_comb(self):
        logits = np.array([[7, 1, -2, 3], [1, -5, 6, 0], [2, 4, 2, -1], [5, 4, 1, -7]], float)
        self.write("hc_attn_base", [0]*8 + logits.ravel().tolist())
        out = native(self.paths, [0])
        np.testing.assert_allclose(out["pre"], 0.500001, atol=1e-7)
        np.testing.assert_array_equal(out["post"], 1)
        np.testing.assert_array_equal(out["read"], 0)
        np.testing.assert_array_equal(out["norm"], 0)
        comb = np.exp(logits)
        comb = comb / comb.sum(axis=1, keepdims=True) + 1e-6
        for step in range(20):
            if step:
                comb /= comb.sum(axis=1, keepdims=True) + 1e-6
            comb /= comb.sum(axis=0, keepdims=True) + 1e-6
        np.testing.assert_allclose(out["comb"].reshape(4, 4), comb, atol=1e-6, rtol=0)

    def test_nonfinite(self):
        self.write("hc_attn_scale", [np.nan])
        self.reject("nonfinite")
        # The old embedding probe must not read any of the new F32 tensors.
        result = subprocess.run([ENGINE, "--glm-s24-embed", *self.paths, "--ids", "0"],
                                capture_output=True, timeout=30, check=True)
        self.assertEqual(len(result.stdout), 4 * 4096 * 4)

    def test_bad_epsilon(self):
        with self.paths[0].open("r+b") as f:
            key = b"glm5-next.attention.layer_norm_rms_epsilon"
            f.seek(f.read(4096).index(key) + len(key) + 4)
            f.write(bytes(4))
        self.reject("layer_norm_rms_epsilon")

    def test_bad_shape(self):
        self.paths = sparse_shards(self.root, bad="blk.0.hc_attn_fn.weight")
        self.reject("hc_attn_fn")

    def test_bad_iterations(self):
        with self.paths[0].open("r+b") as f:
            key = b"glm5-next.hyper_connection.sinkhorn_iterations"
            f.seek(f.read(4096).index(key) + len(key) + 4)
            f.write((19).to_bytes(4, "little"))
        self.reject("sinkhorn_iterations")


@unittest.skipUnless(ENGINE and os.environ.get("GLM_MODEL_DIR"), "requires engine and real S24")
class RealMix(unittest.TestCase):
    def test_pinned(self):
        paths = sorted(Path(os.environ["GLM_MODEL_DIR"]).glob("GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf"))
        with Model(paths) as model:
            for key, digest in WEIGHTS.items():
                data = model.read(f"blk.0.{key}.weight")
                self.assertEqual(hashlib.sha256(data).hexdigest(), digest, key)
            inputs = Block(model).embedding(IDS).astype("<f4")[:, None, :].repeat(4, axis=1)
            self.assertEqual(hashlib.sha256(inputs.tobytes()).hexdigest(),
                             "dfb53fcd306ce1dd64a6bbe9b782d188c7d8ac00f093e65104d5fe30b7e32d81")
            batch = native(paths, IDS)
            for ids in (IDS, IDS[-1:]):
                ref = reference(model, ids)
                got = batch if ids == IDS else native(paths, ids)
                for key, (_, atol, rtol) in FIELDS.items():
                    with self.subTest(ids=ids, tensor=key):
                        a, b = got[key], ref[key]
                        self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all())
                        print(f"n={len(ids)} {key} max_abs={np.max(np.abs(a-b)):.9g}", flush=True)
                        np.testing.assert_allclose(a, b, atol=atol, rtol=rtol)
                        np.testing.assert_array_equal(a[-1], batch[key][-1])


if __name__ == "__main__":
    unittest.main()
