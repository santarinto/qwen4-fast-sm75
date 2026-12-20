"""Run explicitly under gpu-lock with S24 shards. Compare a layer against variant E."""
import sys

import numpy as np

from q8 import Q8, Stage, s24
from test_device_expert import compare


def regression(model):
    b = Q8(True)
    b.load_dense(model, expert_vram_bytes=64*7536640, group_experts=True)
    rng = np.random.default_rng(89)
    for layer, n in ((4,1), (8,8)):
        state = rng.standard_normal((n,4,4096),dtype=np.float32)
        b.group_experts = False
        ref, ids = Stage(model,b,layer).step(state)
        b.expert_cache.clear()
        b.group_experts = True
        got, routes = Stage(model,b,layer).step(state)
        np.testing.assert_array_equal(routes,ids)
        for name in ("logits","weights","slots","routed","shared","out"):
            compare(name,got[name],ref[name])
        print(f"layer={layer} rows={n} routes, expert slots, ordered sum, output exact")

    stage = Stage(model,b,8)
    x = rng.standard_normal((8,4096),dtype=np.float32)
    # A rank with no work, repeated IDs across tokens, and replacement at capacity.
    b.expert_cache.clear()
    b.expert_cache.limit = 8
    for offset in (0,1,16):
        ids = np.stack([rng.permutation(2*np.arange(8)+offset) for _ in range(8)])
        b.group_experts = False
        want = stage.expert_slots(x,ids)
        b.group_experts = True
        compare("single rank",stage.expert_slots(x,ids),want)
    assert b.expert_cache.evictions >= 8
    b.expert_cache.clear()
    b.expert_cache.limit = 1
    assert b.grouped_slots(model,8,x,ids) is None and b.expert_cache.misses == 0
    compare("fallback",stage.expert_slots(x,ids),want)
    print("single rank, repeated IDs, eviction and E fallback exact")


if __name__ == "__main__":
    with s24.Model(sys.argv[1:]) as weights:
        regression(weights)
