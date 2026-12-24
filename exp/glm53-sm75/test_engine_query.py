"""Raw block-0 Q before causal convolution. GGML is only a test oracle."""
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
from test_glm import sparse_shards


KEY = "blk.0.attn_q.weight"
DIGEST = "ccd92065248eb568dd91c6d1197b92ec032bb6661b1e54f52c882eaa51da101a"


def invoke(paths, ids):
    return subprocess.run([ENGINE, "--glm-s24-q", *paths, "--ids", ",".join(map(str, ids))],
                          capture_output=True, timeout=30)


def project(raw, norm):
    # Same pinned CPU codec and vec_dot path as Q8._matmul, no GPU libraries.
    ops = ct.CDLL(os.environ.get("GLM_MIX_ORACLE", str(Path(__file__).with_name("q8_ops.so"))))
    u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    ops.quantize_row_q8_K.argtypes = [f32, u8, ct.c_int64]
    ops.quantize_row_q8_K.restype = None
    ops.dots.argtypes = [ct.c_int]*4 + [u8, u8, f32]
    n = len(norm)
    weights = np.frombuffer(raw, np.uint8).reshape(8192, 2304)
    encoded = np.zeros((n, 16*292), np.uint8)
    ops.quantize_row_q8_K(np.ascontiguousarray(norm), encoded, norm.size)
    out = np.empty((n, 8192), np.float32)
    if ops.dots(12, 4096, 8192, n, weights, encoded, out):
        raise RuntimeError("GGML Q4_K dot failed")
    return out


@unittest.skipUnless(ENGINE, "set Q4IQ_ENGINE")
class QueryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_wrong_shape(self):
        paths = sparse_shards(self.root, bad=KEY)
        run = invoke(paths, [0])
        self.assertNotEqual(run.returncode, 0)
        self.assertIn(KEY.encode(), run.stderr)
        self.assertEqual(run.stdout, b"")

    def test_zero_and_invalid_min(self):
        paths = sparse_shards(self.root)
        with Model(paths) as model:
            t = model.tensors[KEY]
        run = invoke(paths, [0])
        self.assertEqual(run.returncode, 0, run.stderr)
        np.testing.assert_array_equal(np.frombuffer(run.stdout, "<f4"), np.zeros(8192))
        with paths[t.shard].open("r+b") as f:
            f.seek(t.offset + t.nbytes - 144 + 2)
            f.write((0x7c00).to_bytes(2, "little"))
        run = invoke(paths, [0])
        self.assertNotEqual(run.returncode, 0)
        self.assertIn(b"nonfinite Q4_K", run.stderr)
        self.assertEqual(run.stdout, b"")
        # Earlier stages never read Q weights.
        self.assertTrue(np.isfinite(native(paths, [0])["norm"]).all())


@unittest.skipUnless(ENGINE and os.environ.get("GLM_MODEL_DIR"), "requires engine and real S24")
class RealQuery(unittest.TestCase):
    def test_projection(self):
        paths = sorted(Path(os.environ["GLM_MODEL_DIR"]).glob("GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf"))
        with Model(paths) as model:
            raw = model.read(KEY)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), DIGEST)
            for ids in (IDS, IDS[-1:]):
                run = invoke(paths, ids)
                self.assertEqual(run.returncode, 0, run.stderr)
                got = np.frombuffer(run.stdout, "<f4").reshape(len(ids), 8192)
                self.assertTrue(np.isfinite(got).all())
                for label, norm in (("native", native(paths, ids)["norm"]),
                                    ("ggml", reference(model, ids)["norm"])):
                    want = project(raw, norm)
                    self.assertTrue(np.isfinite(want).all() and np.any(want))
                    print(f"n={len(ids)} input={label} max_abs={np.max(np.abs(got-want)):.9g} "
                          f"unequal_bits={np.count_nonzero(got.view('u4') != want.view('u4'))}/{got.size}", flush=True)
                    np.testing.assert_allclose(got, want, atol=2e-5, rtol=2e-5)
                if len(ids) > 1:
                    last = got[-1]
                else:
                    np.testing.assert_array_equal(got[-1].view("u4"), last.view("u4"))


if __name__ == "__main__":
    unittest.main()
