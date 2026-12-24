"""Layers 8..44 trunk + Q6_K output head against the pinned GGML CPU oracle."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import unittest

import numpy as np

from s24 import Model
from test_engine_block7 import block7_reference
from test_engine_input import ENGINE, IDS
from test_engine_kda import F32, Oracle
from test_engine_mla import mla_reference_merge
from test_engine_moe import (
    BLOCK4_FIELDS,
    base_digest,
    block4_routing_reference,
    expert_digest,
    moe_ffn_reference,
)


LAYERS = tuple(range(8, 45))
TOKEN_IDS = IDS[-1:]
VOCAB = 154880
HEAD_CHUNK = 8192
RECORD_BYTES = sum(np.dtype(dtype).itemsize * count for _, count, dtype in BLOCK4_FIELDS)
TRUNK_HASHES = {
    8: ("c877fe982613f9a1e4a008f03d15a33eb0331ce0300c34c594bce0ccff735c92",
         "7bba34bf1c6a0b28ef9425e9786c525ca57b577d1da26ff8d45db78564540bdc"),
    9: ("d5ce1648855ee169555b817612230089fc5839ff164d79e7afd4b25c89ced048",
         "f155e9251442f33be89d0d877a6493d2d176c449b69159989a9b33da1b824598"),
    10: ("98070b092968681d6355f5439b834c3789ff030e1f7ce4a8b56fc6e173ee8fd4",
         "423b925d1cebfebbbc5c33b42f3f8742c505938196e1e93650c49eb97f89539d"),
    11: ("64d7ba64d89a27c5fd785ee4b40d1f7438fcfc32d204e18a8cde69cc802eac8a",
         "73ed135fd299393285586fb26851b9ef23d9ebb395bdb6c190957537f2d8fbae"),
    12: ("9caabfaa2fed06b75d1589c83fe4108ac6da19fba932898192162bc4f96a6d2b",
         "aed6b886e0363c72a51959981643fd1bf966ba6055a26ab78985974ac4fac412"),
    13: ("f7331b8f584db32ad5377c2b3353c99e36c2386994710e76df02bef7eb672a28",
         "1080da94f8f14eac08f7d371afb2960ee9589e39c5edbfa4fc170f3388ab1bbe"),
    14: ("c1330c1b7764af291dcaeb9e243e456ab7ef726b1d34fe37ca03cbfdbf3cbcb1",
         "798fdf8ff1e13449aa2288126bd802e1ff6a35dfb1e0189bdbc31a3119d3fef4"),
    15: ("c5ca30bd1983598bc4aaead9bd09ce1e01e3c25dbb49a39e1deac2dcb5784fb1",
         "aaa11679d76afdf94de5a781e2a7c02283ba332d23a8b7c5536f0d411438cd2f"),
    16: ("e35a40fe303af95f0b854b660339542720a49054be4c620e3472681dbd973bba",
         "8f921db3a414aabb0e53182358043143fd98ec510d8872ffdcfd71e92f01ede5"),
    17: ("08cee741bf11162bef85df7c0ec73d01cc4be0a02350ae294e41fb9f4ed9d974",
         "7f1d1b31b8e1f8608beae8efd28ff171b2a17c32f2a5a6d0d59124405cb37c12"),
    18: ("924f14088efd7593a4b33f50670ffafa922b629f359e8304b786b71efab75931",
         "fec8c551cb9252ba903ab3a0fafb3867efd722ba19666708fa44eaea09ad5929"),
    19: ("b8a7d55e42b13248cea243d2fe1647caeb01fb2a71959b59be06dfaf0d09c524",
         "5c42d4beecbb641549930f5477a331b93cc503b4bdc930b4fced9d4d62c1f347"),
    20: ("40416797bd775116671103674131d65c206faa58013bdd91f8d365ec03a13c78",
         "2d6a77f46cdf6d4ddb8a87a9f2232f860fb0021fcc5d274edaa272ddf922a6d1"),
    21: ("b32d703852ebbb0494fcf860e93b3bd904a8bc663e151f8c4ea942f252e90151",
         "a89da1e00e4291fdc4e077e2b8c5e1ed386b60de460dee219425f03802f56d76"),
    22: ("48c8ff0bc0d82fef381e928717ee2fc7295e8571c44cc162e9a950da0692a73b",
         "decbd37d4fceb5fbef9f256edc543cc56169659a0ca7d346d429ba57b651151e"),
    23: ("023ceab24e02207669c408fea7e2ad9e7551047405089ff802222c12e8c0ae94",
         "522e2bfa5063db3f2bf371a372c0d3331fe731c7cdf7de3b9feb608a9ece09c6"),
    24: ("8b15a790720f82ac89c44091bd2fb58aefec41c1ffa3a638667332d9dfdcd105",
         "622c769b3b42c2347ea017b8950d01ee1f5620bae4b3bd0c9091d36f5b188bd4"),
    25: ("9a44db27a739e1348f9fa9ea897104f8d81bcea24f97f553ff7b40f870900cbc",
         "33fce49617a8c36c45b223c2830b01ffea9dd6c96e81fefd8215b61175681a1a"),
    26: ("f76d0106e6591fb9d4e7dc8057ee8e673ef8f1c1a2f1a8adfcc407aa3557d904",
         "aad79f71350d4d6fa22b13ab0939a4a43bca4e08ee48ca0e806549c9c0f4b044"),
    27: ("0603f3ada0751d2a89a39d0306a7a4fe1bc3e8e890569d7abb3cb90653795dad",
         "466c3c671c5d74baf290b4a8fe08d8677004c145cb31ce74e32427059802a073"),
    28: ("483639ad0dc98e40a6e266cc5b01dc355fc516835d01809e057d249364e1c229",
         "afe2394c9983036bb1baf048c07cc5424d328ed317f6410d1953fb3d0225ceb3"),
    29: ("0e0410ffd18f1656ec980d9b6f927d00ad19696a2644cb60aad79884fb63fcb0",
         "6abf0af350f2d0780f2fcca660973fc88f4784e3049c9d27670355dad590632f"),
    30: ("e26b5cecbd3c869a90beebb609542e50dcac439520834efaff590d5e2362d62b",
         "fc17814bafa9148ea1e15324fab68fe2c8fae02974aa47e496edb1459bb1876c"),
    31: ("2a1e53ae08b646657e0381427b3aa964101525464e341d038dd5e330067deaa8",
         "68711b2f4a8a47fd620de90b5358da1f857d7a80e1ac1d9dd4370e2fa38dcf9e"),
    32: ("52620c6891fa2121fc759e5f23ff625237c51e41de588972955c4931e974c230",
         "86f1adc88a560e7863ae603d461f42117c82cd9de3d7a4fb1b8513874e8e8edf"),
    33: ("3d8ac2526f0f2b25059c5c3ebdafd344e32b33001e093107d4089e3937c00d2e",
         "aa753aad64e9d3880899ad4674115a57cd5b624d4341ef88dbcab8511546d04e"),
    34: ("7a093a9486744de96d882bab2b8a5e46bc6564f6108113c2c8ca96a378bb5ebf",
         "265fbac57ef781fa896afcea0797e5d7b2b60b88c3c1fd7afce2db933ab3268b"),
    35: ("e80a444e61577d9e01a41bd1dd707c87077ffa8212440c1f8a5792d51ea59b9e",
         "422106fe0ccaeb7803a0be9750615c329327621f957e0b03759de81e1a8de8a7"),
    36: ("b2b5a8eee297542cf0e776a590c107be06b182e7ff1e645772394f040453955b",
         "fcf4ecb36a37811763eb60af2bb7bf7f3d1f3dafcb429717cc352cea926bce19"),
    37: ("445d75831ff5977991bc806a65b395e76f43baa929772b62465f3089ca088515",
         "96162d550c7956f091f9ee703942c5f9c2aae04a866f46327a78e38fe0f81172"),
    38: ("90088f2e8651014c5b3558d8aec9722a83dd99fd797f57fa2b357f43c4d57f1c",
         "8a3f4ff69b9950bab0c29521aca2743e5747e2779151959283c760298b6dd746"),
    39: ("9366e2951ccbf7bf6e11d05cf0929061a25ce29a44ec2aefe92547229a27cbc2",
         "8a08733af00524ab564761381601062177621dc8205c357dd65533787e07f1b9"),
    40: ("48156cf7aec260b0ad85d8ca3de2004950dad41dc4573d76e25199b6eb99b5d1",
         "0cccef757da21329a3f7a566c836913d8ff92f43b3afa4a7ae14287c40e85661"),
    41: ("af3bea0378b12a33e52992a6945b044de962b300ce650029b49d38b397a30e1a",
         "e5c6f1c9e06d2c8a2a2ab7032acbb83a7f7e67036864db4c340af375c02c970b"),
    42: ("b276777bd2d03b4d581899a1b02dcf92c42bc43d630b9138cdb5bde51e24742d",
         "44d2838abd84868ec50e3d2e4643f1938a52b5c0c5c3efec68880166061cd898"),
    43: ("60b50895160b0ee63cb507c70e09c8af87001c267591f45ac9acbe1b239f34cc",
         "e479b5c95ad082034cd56815a33311aa680c4760bbd85cb09d22046b5fc23393"),
    44: ("ed3e812b760605aae37a7c83e931a66fba3e4f21b0815443a0b10d0e9d59a3b4",
         "7633a0a3d869aa3704c57a7837474c7b8b05b87dc87cda8cc1af140c0ee6ff50"),
}
HEAD_HASH = "bc53ea07a455e6e4a327501108164a9b5b6bd85b635f751898c4772c285aa0e5"


def invoke(paths, ids):
    return subprocess.run(
        [ENGINE, "--glm-s24-trunk", *paths, "--ids", ",".join(map(str, ids))],
        capture_output=True, timeout=900)


def unpack(data):
    total = len(LAYERS) * RECORD_BYTES + VOCAB * 4
    if len(data) != total:
        raise ValueError(f"expected {total} bytes, got {len(data)}")
    out = {}
    offset = 0
    for layer in LAYERS:
        fields = {}
        for name, count, dtype in BLOCK4_FIELDS:
            size = np.dtype(dtype).itemsize * count
            fields[name] = np.frombuffer(
                data, dtype=dtype, count=count, offset=offset).reshape(1, count)
            offset += size
        fields["out"] = fields["out"].reshape(1, 4, 4096)
        out[layer] = fields
    logits = np.frombuffer(data, dtype="<f4", count=VOCAB, offset=offset)
    offset += VOCAB * 4
    if offset != total:
        raise ValueError((offset, total))
    return out, logits


def head_digest(model):
    digest = hashlib.sha256()
    digest.update(model.read("output_norm.weight"))
    t = model.tensors["output.weight"]
    for start in range(0, t.nbytes, 8 << 20):
        digest.update(model.read("output.weight", start, min(t.nbytes - start, 8 << 20)))
    return digest.hexdigest()


def trunk_reference(model):
    residual = block7_reference(model, [IDS, TOKEN_IDS])[1][7]["out"]
    results = {}
    for layer in LAYERS:
        base, experts = TRUNK_HASHES[layer]
        digest = base_digest(model, layer)
        if digest != base:
            raise AssertionError(f"layer{layer} base digest mismatch: {digest}")
        if layer % 4 == 3:
            mla, mid, post, comb = mla_reference_merge(
                model, TOKEN_IDS, layer=layer, incoming=residual)
            routing = dict(mla, mid=mid, post=post, comb=comb)
        else:
            routing = block4_routing_reference(
                model, TOKEN_IDS, layer=layer, incoming=residual)
        selected = sorted({int(x) for x in routing["router_ids"].ravel()})
        digest = expert_digest(model, selected, layer)
        if digest != experts:
            raise AssertionError(f"layer{layer} experts digest mismatch: {digest}")
        oracle = Oracle(model, layer)
        got = moe_ffn_reference(
            model, layer, oracle, routing["ffn_norm"], routing["mid"],
            routing["post"], routing["comb"], routing["router_ids"],
            routing["router_weights"])
        results[layer] = dict(
            router_ids=routing["router_ids"],
            router_weights=routing["router_weights"], **got)
        residual = got["out"]
        print(f"layer={layer} experts={len(selected)} digest={digest} "
              f"out_absmax={float(np.abs(residual).max()):.9g}", flush=True)
    return results, residual


def head_reference(model, residual):
    oracle = Oracle(model, LAYERS[-1])
    ops = oracle.ops
    ops.norm.argtypes = [ct.c_int] * 2 + [F32] * 3
    x = np.ascontiguousarray(
        sum(residual[-1:, i] for i in range(4)) * np.float32(.25), np.float32)
    if x.shape != (1, 4096):
        raise ValueError(x.shape)
    weight = np.ascontiguousarray(
        np.frombuffer(model.read("output_norm.weight"), "<f4"), np.float32)
    normalized = np.empty_like(x)
    if ops.norm(*x.shape, x, weight, normalized):
        raise RuntimeError("output norm")
    key = "output.weight"
    t = model.tensors[key]
    if t.kind != 14 or t.ne != (4096, VOCAB):
        raise ValueError((t.kind, t.ne))
    codes = np.empty((x.size // 256) * 292, np.uint8)
    ops.quantize_row_q8_K(normalized, codes, x.size)
    logits = np.empty(VOCAB, np.float32)
    for start in range(0, VOCAB, HEAD_CHUNK):
        part = logits[start:start + HEAD_CHUNK]
        raw = np.frombuffer(
            model.read(key, start * t.row_bytes, len(part) * t.row_bytes),
            np.uint8)
        if ops.dots(t.kind, t.ne[0], len(part), 1, raw, codes, part):
            raise RuntimeError(key)
    return normalized, logits


@unittest.skipUnless(ENGINE and os.environ.get("GLM_MODEL_DIR"), "requires engine and real S24")
class RealTrunk(unittest.TestCase):
    def test_token_25_records_and_head(self):
        paths = sorted(Path(os.environ["GLM_MODEL_DIR"]).glob(
            "GLM-5.3-Flash-Maya-S24-IQ2_XXS_S-*.gguf"))
        self.assertEqual(len(paths), 3)
        with Model(paths) as model:
            self.assertEqual(head_digest(model), HEAD_HASH)
            want_records, residual = trunk_reference(model)
            _, want_logits = head_reference(model, residual)
            run = invoke(paths, TOKEN_IDS)
            self.assertEqual(run.returncode, 0, run.stderr)
            got_records, got_logits = unpack(run.stdout)
            for layer in LAYERS:
                got, want = got_records[layer], want_records[layer]
                for name, _, _ in BLOCK4_FIELDS:
                    value, expected = got[name], want[name]
                    with self.subTest(layer=layer, field=name):
                        if name == "router_ids":
                            np.testing.assert_array_equal(value, expected)
                            print(f"layer={layer} {name} exact", flush=True)
                            continue
                        value = value.reshape(1, -1)
                        expected = expected.reshape(1, -1)
                        err = float(np.abs(value - expected).max())
                        print(f"layer={layer} {name} max_abs={err:.9g}", flush=True)
                        self.assertTrue(np.isfinite(value).all() and np.any(value))
                        self.assertTrue(np.isfinite(expected).all() and np.any(expected))
                        np.testing.assert_allclose(value, expected, atol=1e-4, rtol=1e-4)
            self.assertTrue(np.isfinite(got_logits).all() and np.any(got_logits))
            self.assertTrue(np.isfinite(want_logits).all() and np.any(want_logits))
            err = float(np.abs(got_logits - want_logits).max())
            greedy = int(got_logits.argmax())
            expected_greedy = int(want_logits.argmax())
            print(f"logits max_abs={err:.9g} "
                  f"absmax={float(np.abs(got_logits).max()):.9g} "
                  f"max={float(got_logits[greedy]):.9g} "
                  f"expected_max={float(want_logits[expected_greedy]):.9g} "
                  f"greedy={greedy} expected_greedy={expected_greedy}", flush=True)
            self.assertEqual(greedy, expected_greedy)
            np.testing.assert_allclose(got_logits, want_logits, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
