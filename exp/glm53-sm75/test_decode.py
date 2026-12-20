import unittest

import numpy as np

from block3 import pool_and_score
from decode import Divergence, History, verify


class DecodeTests(unittest.TestCase):
    def test_groups_and_tails(self):
        h = History(3)
        rng = np.random.default_rng(82)
        def rand(*dims):
            return rng.standard_normal(dims,dtype=np.float32)
        kv, iq, k, g = rand(13,512), rand(13,32,128), rand(13,128), rand(13,128)
        ape, weights = rand(4,128), rand(13,32)
        for end in (1,3,4,5,6,8,13):
            start = h.length
            sl = slice(start,end)
            cache,pool,scores,sel = h.append(kv[sl],iq[sl],k[sl],g[sl],ape,weights[sl])
            np.testing.assert_array_equal(cache,kv[:end])
            ref, ref_scores = pool_and_score(iq[sl],k[:end],g[:end],ape,weights[sl])
            np.testing.assert_array_equal(ref,pool)
            np.testing.assert_array_equal(ref_scores,scores)
            np.testing.assert_array_equal(h.keys,k[end-end%4:end])
            np.testing.assert_array_equal(h.gates,g[end-end%4:end])
            for t,selected in enumerate(sel,start+1):
                np.testing.assert_array_equal(selected,np.arange(t))

    def test_stop(self):
        x = np.array([1,2],np.float32)
        verify("ok",x,x)
        for bad in (x[::-1], x[:1], np.array([1,np.nan])):
            with self.assertRaises(Divergence):
                verify("bad",bad,x)
