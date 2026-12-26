"""Layer-4 KDA + MoE fixture against the pinned GGML CPU oracle."""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from s24 import Model
from test_engine_input import ENGINE, IDS
from test_engine_moe import (
    BLOCK4_FIELDS,
    base_digest,
    block4_reference,
    expert_digest,
    invoke,
    selected_experts,
    unpack,
)
from test_glm import sparse_shards


BASE_DIGEST = "fc075dbd69e26c13003b43a0b679a1ec96da10b9cb83a95c9408469fa4763aff"
EXPERTS_DIGEST = "f931719b0b7890c15b973a8085344045d2abbed79ebadf97581c01be3011ed0f"


@unittest.skipUnless(ENGINE, "set Q4IQ_ENGINE to a built engine_iq binary")
class Block4Tests(unittest.TestCase):
    def test_reject_bad_expert_bank(self):
        with tempfile.TemporaryDirectory() as tmp:
            key = "blk.4.ffn_up_exps.weight"
            run = invoke(sparse_shards(Path(tmp), bad=key), [0], layer=4)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(key.encode(), run.stderr)
            self.assertEqual(run.stdout, b"")

    def test_reject_ninth(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = invoke(sparse_shards(Path(tmp)), IDS + IDS[:3], layer=4)
            self.assertNotEqual(run.returncode, 0)
            self.assertEqual(run.stdout, b"")
            self.assertTrue(run.stderr.strip())


@unittest.skipUnless(os.environ.get("GLM_MODEL_DIR"), "requires the three real S24 shards")
class RealBlock4Oracle(unittest.TestCase):
    def test_reference(self):
        paths = sorted(Path(os.environ["GLM_MODEL_DIR"]).glob(
            "GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf"))
        with Model(paths) as model:
            digest = base_digest(model, 4)
            self.assertEqual(digest, BASE_DIGEST)
            print(f"layer4_base_digest={digest}", flush=True)
            selected = selected_experts(model, layer=4)
            experts_digest = expert_digest(model, selected, layer=4)
            self.assertEqual(experts_digest, EXPERTS_DIGEST)
            print(f"selected_experts={len(selected)} experts_digest={experts_digest}", flush=True)
            with self.assertRaises(ValueError):
                block4_reference(model, [IDS[0]] * 145)
            for ids in (IDS, IDS[-1:]):
                got = block4_reference(model, ids)
                for name, count, _ in BLOCK4_FIELDS:
                    value = got[name].reshape(len(ids), -1)
                    self.assertEqual(value.shape, (len(ids), count))
                    if name == "router_ids":
                        self.assertTrue(((value >= 0) & (value < 288)).all())
                    else:
                        self.assertTrue(np.isfinite(value).all(), (len(ids), name))
                        self.assertTrue(np.any(value), (len(ids), name))
                print(f"n={len(ids)} router_ids={got['router_ids'].tolist()} "
                      f"router_weights_absmax={float(np.abs(got['router_weights']).max()):.9g} "
                      f"routed_absmax={float(np.abs(got['routed']).max()):.9g} "
                      f"shared_absmax={float(np.abs(got['shared']).max()):.9g} "
                      f"out_absmax={float(np.abs(got['out']).max()):.9g} finite=1", flush=True)


@unittest.skipUnless(ENGINE and os.environ.get("GLM_MODEL_DIR"), "requires engine and real S24")
class RealBlock4(unittest.TestCase):
    def test_six_ids_and_fresh_last(self):
        paths = sorted(Path(os.environ["GLM_MODEL_DIR"]).glob(
            "GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf"))
        with Model(paths) as model:
            self.assertEqual(base_digest(model, 4), BASE_DIGEST)
            self.assertEqual(expert_digest(model, selected_experts(model, layer=4), layer=4),
                             EXPERTS_DIGEST)
            for ids in (IDS, IDS[-1:]):
                run = invoke(paths, ids, layer=4)
                self.assertEqual(run.returncode, 0, run.stderr)
                got = unpack(run.stdout, len(ids), layer=4)
                want = block4_reference(model, ids)
                for name, _, _ in BLOCK4_FIELDS:
                    value, expected = got[name], want[name]
                    with self.subTest(n=len(ids), field=name):
                        if name == "router_ids":
                            np.testing.assert_array_equal(value, expected)
                            print(f"n={len(ids)} {name} exact", flush=True)
                            continue
                        err = float(np.abs(value - expected).max())
                        print(f"n={len(ids)} {name} max_abs={err:.9g}", flush=True)
                        self.assertTrue(np.isfinite(value).all() and np.any(value))
                        self.assertTrue(np.isfinite(expected).all() and np.any(expected))
                        np.testing.assert_allclose(value, expected, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
