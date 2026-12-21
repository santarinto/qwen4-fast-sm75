import unittest
from pathlib import Path

import numpy as np

from block3 import (GGML, Native, GGML_INFO, boundary, compare, dense_mla, latent_mla,
                    pool_and_score, route, select, tile)


class Block3Tests(unittest.TestCase):
    def test_router_bias_and_ties(self):
        logits = np.zeros((1, 288), np.float32)
        logits[0, 287] = -2
        bias = np.zeros(288, np.float32)
        bias[287] = 1
        ids, weights = route(logits, bias)
        np.testing.assert_array_equal(ids, [[287,0,1,2,3,4,5,6]])
        np.testing.assert_allclose(weights.sum(axis=1), 2.5)
        self.assertAlmostEqual(float(weights[0,0]/weights[0,1]), 2/(1+np.exp(2)), places=6)

    def test_compressor(self):
        # Orthogonal channels, signed weights. ReLU precedes the weighted sum.
        k = np.zeros((5,128))
        k[0,0] = 4
        k[1,1] = 6
        k[4] = 1e6
        ape = np.zeros((4,128))
        ape[0,0] = np.log(3)
        q = np.zeros((5,32,128))
        q[:,0,0], q[:,1,1], q[:,2,0] = 1,1,-1
        weights = np.zeros((5,32))
        weights[:,:3] = [64,-32,32]
        pooled, scores = pool_and_score(q, k, np.zeros_like(k), ape, weights)
        np.testing.assert_allclose(pooled[0,:2], [2, 1.5])
        np.testing.assert_allclose(scores, 1.25)

    def test_causal_selection(self):
        for n in [1,2,3,4,5,7,8,2047,2048,2049,2050,2051]:
            np.testing.assert_array_equal(select(np.zeros(n//4), n), np.arange(n))
        for n in [2052,2053,2054,2055]:
            scores = np.arange(n//4, dtype=float)
            np.testing.assert_array_equal(select(scores, n), np.arange(4,n))
        with self.assertRaises(ValueError):
            select(np.zeros(1), 3)
        self.assertEqual(boundary(Native())["retained"], 2051)

    def test_mla_against_expanded(self):
        rng = np.random.default_rng(23)
        q = rng.normal(size=(7,3,256))
        latent = rng.normal(size=(7,512))
        wk = rng.normal(size=(3,512,256))*.04
        wv = rng.normal(size=(3,256,512))*.04
        chosen = [np.arange(t+1) for t in range(len(q))]
        ref = dense_mla(q, latent, wk, wv, chosen)
        absorbed = np.einsum("thd,hkd->thk", q, wk)
        combined = latent_mla(absorbed, latent, chosen, Native(), 0)
        np.testing.assert_allclose(ref, np.einsum("thk,hdk->thd",combined,wv), atol=1e-12)

    def test_iq_dot(self):
        path = Path(".ref/bin/libggml-base.so")
        if not path.exists():
            self.skipTest("run bash build-ref.sh to enable GGML oracle")
        ggml = GGML(path)
        engine = Native()
        rng = np.random.default_rng(36)
        for fmt in (16,18,22):
            for cols in (2048,4096):
                with self.subTest(fmt=fmt, cols=cols):
                    raw = rng.integers(256,size=(32,cols//256,GGML_INFO[fmt][2]),dtype=np.uint8)
                    raw[:,:,:2] = np.array([.0001],np.float16).view(np.uint8)
                    x = rng.standard_normal((3,cols),dtype=np.float32)
                    expected = ggml.project(raw,fmt,x)
                    packed = np.frombuffer(tile(raw,fmt,32,cols),np.uint8).reshape(32,-1)
                    got = engine.matmul(packed,fmt,x,0)
                    compare(dict(dot=expected),dict(dot=got))
