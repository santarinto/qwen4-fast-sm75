"""Read-only GLM-5.3-Flash Maya-S24 adapter. Dimensions are in GGUF order."""
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
import argparse
import json
import math
import sys

# Reuse the per-file reader and block codecs, never run the Qwen packer.
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from pack_gguf_iq import GGML_INFO, GGUFReaderFast, expand_gguf_shard_paths

CONTEXT = 262144
MAX_CONTEXT = 1048576
DSA = tuple(range(3, 45, 4))
ARCH = "glm5-next"
CONFIG = {
    "block_count": 46, "nextn_predict_layers": 1, "context_length": MAX_CONTEXT,
    "embedding_length": 4096, "vocab_size": 154880, "feed_forward_length": 12288,
    "leading_dense_block_count": 3, "attention.head_count": 64,
    "attention.head_count_kv": [int(i in DSA or i == 45) for i in range(46)],
    "attention.q_lora_rank": 1536, "attention.kv_lora_rank": 512,
    "attention.key_length_mla": 256, "attention.value_length_mla": 256,
    "attention.key_length": 512, "attention.value_length": 512,
    "rope.dimension_count": 0, "attention.layer_norm_rms_epsilon": 1e-5,
    "attention.layer_norm_epsilon": 1e-6, "ssm.conv_kernel": 4,
    "kda.head_dim": 128, "kda.gate_lower_bound": -5.0,
    "hyper_connection.count": 4, "hyper_connection.sinkhorn_iterations": 20,
    "hyper_connection.epsilon": 1e-6, "attention.indexer.head_count": 32,
    "attention.indexer.key_length": 128, "attention.indexer.top_k": 2048,
    "attention.indexer.kpool": 4, "expert_count": 288, "expert_used_count": 8,
    "expert_shared_count": 1, "expert_feed_forward_length": 2048,
    "expert_shared_feed_forward_length": 2048, "expert_gating_func": 2,
    "expert_group_count": 1, "expert_group_used_count": 1,
    "expert_weights_norm": True, "expert_weights_scale": 2.5,
    "swiglu_clamp_exp": [10.0]*46, "swiglu_clamp_shexp": [10.0]*46,
}


def schema():
    """Expected (type, ne) for this specific recipe, including the separate draft."""
    yield "token_embd.weight", 14, (4096, 154880)
    yield "output.weight", 14, (4096, 154880)
    yield "output_norm.weight", 0, (4096,)
    for i in range(46):
        block = {}
        for part in ("attn", "ffn"):
            block[f"{part}_norm.weight"] = (0, (4096,))
            if i != 45:
                block[f"hc_{part}_base.weight"] = (0, (24,))
                block[f"hc_{part}_scale.weight"] = (0, (3,))
                block[f"hc_{part}_fn.weight"] = (0, (16384, 24))
        if i in DSA or i == 45:
            block.update({
                "attn_q_a.weight": (12, (4096, 1536)),
                "attn_q_a_norm.weight": (0, (1536,)),
                "attn_q_b.weight": (12, (1536, 16384)),
                "attn_kv_a_mqa.weight": (12, (4096, 512)),
                "attn_kv_a_norm.weight": (0, (512,)),
                "attn_k_b.weight": (14, (256, 512, 64)),
                "attn_v_b.weight": (14, (512, 256, 64)),
                "attn_output.weight": (12, (16384, 4096)),
                "indexer.attn_k.weight": (8, (4096, 128)),
                "indexer.attn_q_b.weight": (8, (1536, 4096)),
                "indexer.k_norm.bias": (0, (128,)),
                "indexer.k_norm.weight": (0, (128,)),
                "indexer.proj.weight": (8, (4096, 32)),
                "indexer_compressor_ape.weight": (0, (128, 4)),
                "indexer_compressor_gate.weight": (8, (4096, 128)),
            })
        else:
            for part in "qkv":
                block[f"attn_{part}.weight"] = (12, (4096, 8192))
                block[f"ssm_conv1d_{part}.weight"] = (0, (4, 1, 8192))
            for part in "fg":
                block[f"ssm_{part}_a.weight"] = (8, (4096, 128))
                block[f"ssm_{part}_b.weight"] = (8, (128, 8192))
            block["attn_output.weight"] = (12, (8192, 4096))
            block["ssm_beta.weight"] = (8, (4096, 64))
            block["ssm_norm.weight"] = (0, (128,))
            block["ssm_a"] = (0, (64,))
            block["ssm_dt.bias"] = (0, (8192,))
        if i == 45:
            block["nextn.eh_proj.weight"] = (14, (8192, 4096))
            for part in ("enorm", "hnorm", "shared_head_norm"):
                block[f"nextn.{part}.weight"] = (0, (4096,))
        if i >= 3:
            block["ffn_gate_inp.weight"] = (0, (4096, 288))
            block["exp_probs_b.bias"] = (0, (288,))
        for part in ("gate", "up", "down"):
            dims = (4096, 12288 if i < 3 else 2048)
            if part == "down":
                dims = dims[::-1]
            if i < 3:
                block[f"ffn_{part}.weight"] = (14, dims)
            else:
                block[f"ffn_{part}_shexp.weight"] = (12, dims)
                down = 18 if i < 7 or i >= 41 else 22
                if i == 45:
                    down = 11
                kind = down if part == "down" else (10 if i == 45 else 16)
                block[f"ffn_{part}_exps.weight"] = (kind, dims + (288,))
        for key, (kind, dims) in block.items():
            yield f"blk.{i}.{key}", kind, dims


@dataclass(frozen=True)
class Tensor:
    shard: int
    offset: int
    nbytes: int
    row_bytes: int
    kind: int
    ne: tuple


class Model(ExitStack):
    def __init__(self, paths):
        super().__init__()
        try:
            readers = []
            for path in expand_gguf_shard_paths(paths):
                reader = GGUFReaderFast(path)
                self.callback(reader.close)
                readers.append(reader)
            self._index(readers)
        except BaseException:
            self.close()
            raise

    def _index(self, readers):
        if len(readers) != 3 or {r.split_no for r in readers} != {0, 1, 2}:
            raise ValueError("expected S24 split.no 0..2")
        self.shards = sorted(readers, key=lambda r: r.split_no)
        self.tensors = {}
        meta = {}
        for number, reader in enumerate(self.shards):
            if reader.split_count != 3 or reader.split_tensors != 1412:
                raise ValueError("S24 split.count or split.tensors.count mismatch")
            arch = reader.kv.get("general.architecture")
            if arch != ARCH and not (number > 0 and arch == "glm5next"):
                raise ValueError(f"unexpected architecture on shard {number}: {arch}")
            for key, value in reader.kv.items():
                if key.startswith("split.") or key == "general.architecture":
                    continue
                if meta.setdefault(key, value) != value:
                    raise ValueError(f"metadata conflict: {key}")
            for name, (dims, kind, offset, size) in reader.tensors.items():
                if name in self.tensors:
                    raise ValueError(f"duplicate tensor: {name}")
                _, bs, nb = GGML_INFO[kind]
                self.tensors[name] = Tensor(number, offset, size, dims[0] // bs * nb, kind, dims)
        for key, want in CONFIG.items():
            value = meta.get(f"{ARCH}.{key}")
            if isinstance(want, float) and isinstance(value, float):
                if math.isclose(value, want, rel_tol=1e-6):
                    continue
            if value != want:
                raise ValueError(f"{key}: expected {want}, got {value}")
        for name, kind, dims in schema():
            t = self.tensors.get(name)
            if not t or (t.kind, t.ne) != (kind, dims):
                raise ValueError(f"{name}: expected {(kind, dims)}, got {t}")
        if len(self.tensors) != 1412:
            raise ValueError("extra tensors outside S24 schema")

    def read(self, name, start=0, size=None):
        t = self.tensors[name]
        size = t.nbytes - start if size is None else size
        if not (0 <= start <= start + size <= t.nbytes):
            raise ValueError(f"out of bounds: {name}")
        return self.shards[t.shard].mm[t.offset+start:t.offset+start+size]

    def expert(self, layer, expert):
        """Repack just one routed slot, byte-exact, in gate/up/down order."""
        if not (3 <= layer < 45 and 0 <= expert < 288):
            raise ValueError("invalid trunk expert")
        parts = []
        for proj in ("gate", "up", "down"):
            key = f"blk.{layer}.ffn_{proj}_exps.weight"
            stride = self.tensors[key].nbytes // 288
            parts.append(self.read(key, expert * stride, stride))
        return b"".join(parts)

    def summary(self, context=CONTEXT):
        if not 1 <= context <= MAX_CONTEXT:
            raise ValueError("context out of range")
        stages = []
        for start, end in ((0, 24), (24, 45)):
            dsa = sum(start <= i < end for i in DSA)
            dense = routed = 0
            for k, t in self.tensors.items():
                layer = int(k.split(".")[1]) if k.startswith("blk.") else (
                    0 if k == "token_embd.weight" else 44)
                if start <= layer < end:
                    if "_exps.weight" in k:
                        routed += t.nbytes
                    else:
                        dense += t.nbytes
            stages.append(dict(layers=[start, end-1], dense_bytes=dense, routed_bytes=routed,
                               kda_fp32_bytes=(end-start-dsa)*64*128*(128+3*3)*4,
                               latent_index_int8_bytes=dsa*(context*512 + ((context+3)//4)*128)))
        return dict(profile="glm53-s24-v1", context=context, tensors=len(self.tensors),
                    shards=[dict(arch=r.kv["general.architecture"], tensors=len(r.tensors),
                                 bytes=r.file_size, data_start=r.data_start) for r in self.shards],
                    dsa=DSA, mtp=45, pp2=stages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--context", type=int, default=CONTEXT)
    parser.add_argument("--map", action="store_true")
    args = parser.parse_args()
    with Model(args.paths) as model:
        info = model.summary(args.context)
        if args.map:
            info["map"] = {k: asdict(t) for k, t in sorted(model.tensors.items())}
        print(json.dumps(info, indent=2))
