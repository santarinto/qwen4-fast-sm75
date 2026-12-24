"""CPU path through the real qwen4_fast_iq executable, before CUDA init."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from parity import Block
from s24 import Model
from test_glm import sparse_shards


ENGINE = os.environ.get("Q4IQ_ENGINE")
IDS = [154822, 154824, 154826, 25062, 287, 25]


def compare(paths, ids):
    with Model(paths) as model:
        rows = Block(model).embedding(ids).astype("<f4")
        expected = rows[:, None, :].repeat(4, axis=1)
    result = subprocess.run([ENGINE, "--glm-s24-embed", *paths, "--ids", ",".join(map(str, ids))],
                            check=True, capture_output=True, timeout=30)
    actual = np.frombuffer(result.stdout, dtype="<f4").reshape(expected.shape)
    np.testing.assert_array_equal(actual.view("<u4"), expected.view("<u4"))
    return actual


@unittest.skipUnless(ENGINE, "set Q4IQ_ENGINE to a built engine_iq binary")
class EngineInput(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = sparse_shards(Path(tmp.name))

    def reject(self, ids, error, paths=None):
        p = subprocess.run([ENGINE, "--glm-s24-embed", *(paths or self.paths), "--ids", ids],
                           capture_output=True, timeout=30)
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(p.stdout, b"")
        self.assertIn(error, p.stderr.decode())

    def test_q6_k(self):
        ids = [0, *IDS, 154879, 0]
        with Model(self.paths) as model:
            table = model.tensors["token_embd.weight"]
        rng = np.random.default_rng(89)
        with self.paths[table.shard].open("r+b") as f:
            for token in sorted(set(ids)):
                data = rng.integers(0, 256, size=(16, 210), dtype=np.uint8)
                # Cover sign, subnormal and negative zero in d, signed integer scales.
                data[:, 208:] = np.array([1, -0.5, 2**-24, -0.0] * 4, "<f2").view("u1").reshape(16, 2)
                f.seek(table.offset + token * table.row_bytes)
                f.write(data.tobytes())
        compare(self.paths, ids)

    def test_bad_ids(self):
        for ids, error in (("154880", "outside"), ("-1", "outside"), ("", "empty"),
                           ("0junk", "malformed"), (",".join(["0"]*513), "exceeds")):
            with self.subTest(ids=ids):
                self.reject(ids, error)

    def test_bad_shards(self):
        self.reject("0", "split.no", [self.paths[0], self.paths[0], self.paths[2]])
        self.paths[2].write_bytes(b"GGUF")
        self.reject("0", "header")

    def test_wrong_architecture(self):
        self.reject("0", "general.architecture", sparse_shards(self.paths[0].parent, arch="qwen4exp"))

    def test_nonfinite_with_no_partial_output(self):
        with Model(self.paths) as model:
            table = model.tensors["token_embd.weight"]
        with self.paths[table.shard].open("r+b") as f:
            f.seek(table.offset + table.row_bytes + 208)
            f.write(b"\x00\x7c")
        self.reject("0,1", "nonfinite")

    def test_overlapping(self):
        self.reject("0", "overlap", sparse_shards(self.paths[0].parent, overlap=True))

    def test_wrong_embedding(self):
        self.reject("0", "token_embd", sparse_shards(self.paths[0].parent, bad="token_embd.weight"))

    def test_truncated_data(self):
        with self.paths[0].open("r+b") as f:
            f.truncate(1 << 20)
        self.reject("0", "bounds")


@unittest.skipUnless(ENGINE and os.environ.get("GLM_MODEL_DIR"), "requires the three real S24 shards")
class RealS24(unittest.TestCase):
    def test_reference(self):
        paths = sorted(Path(os.environ["GLM_MODEL_DIR"]).glob("GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf"))
        self.assertEqual(len(paths), 3)
        out = compare(paths, IDS)
        self.assertEqual(hashlib.sha256(out.tobytes()).hexdigest(),
                         "dfb53fcd306ce1dd64a6bbe9b782d188c7d8ac00f093e65104d5fe30b7e32d81")
        compare(paths, [0, 154879, 154822, 154822])


if __name__ == "__main__":
    unittest.main()
