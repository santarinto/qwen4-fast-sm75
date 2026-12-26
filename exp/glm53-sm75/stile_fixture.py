"""Generate raw GGUF and STile expert fixtures for selected S24 trunk layers."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from repack import expert_tiles
from s24 import Model
from test_engine_moe import base_digest, expert_digest


TOKEN_ID = 25
EXPERT_COUNT = 288
DEFAULT_LAYERS = (8, 23, 24, 41, 44)
PROJECTIONS = ("gate", "up", "down")


def parse_layers(text):
    layers = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        layer = int(part)
        if not 3 <= layer <= 44:
            raise ValueError(f"layer outside trunk range 3..44: {layer}")
        if layer in layers:
            raise ValueError(f"duplicate layer: {layer}")
        layers.append(layer)
    if not layers:
        raise ValueError("expected at least one layer")
    return layers


def load_router_ids(path):
    if not path.is_file():
        raise ValueError(f"missing reference file: {path}")
    with np.load(path, allow_pickle=False) as data:
        if "router_ids" not in data.files:
            raise ValueError(f"{path}: missing router_ids")
        router_ids = data["router_ids"]
        if router_ids.shape != (1, 8) or not np.issubdtype(router_ids.dtype, np.integer):
            raise ValueError(
                f"{path}: expected integer router_ids shape (1,8), "
                f"got {router_ids.dtype} {router_ids.shape}"
            )
        ids = [int(x) for x in router_ids[0]]
    if len(set(ids)) != 8 or any(not 0 <= x < EXPERT_COUNT for x in ids):
        raise ValueError(f"{path}: invalid or duplicate router_ids: {ids}")
    return ids


def load_expected_hash(hashes, layer):
    pair = hashes.get(str(layer))
    if not isinstance(pair, list) or len(pair) != 2:
        raise ValueError(f"missing or malformed hash entry for layer {layer}")
    for value in pair:
        if not isinstance(value, str) or len(value) != 64:
            raise ValueError(f"layer {layer}: malformed digest: {value!r}")
        try:
            int(value, 16)
        except ValueError:
            raise ValueError(f"layer {layer}: non-hex digest: {value!r}") from None
    return pair[0], pair[1]


def matrix_specs(model, layer):
    specs = []
    for proj in PROJECTIONS:
        key = f"blk.{layer}.ffn_{proj}_exps.weight"
        t = model.tensors[key]
        cols, rows, count = t.ne
        if count != EXPERT_COUNT:
            raise ValueError(f"{key}: expected {EXPERT_COUNT} experts, got {count}")
        stride = t.nbytes // count
        if stride * count != t.nbytes or stride != rows * t.row_bytes:
            raise ValueError(f"{key}: invalid expert stride")
        specs.append((proj, key, t, stride))
    return specs


def reject_sparse_range(fd, start, size, label):
    end = start + size
    hole = os.lseek(fd, start, os.SEEK_HOLE)
    if hole < end:
        raise ValueError(f"sparse hole in {label}: hole at {hole} before {end}")


def reject_sparse_holes(model, layer, ids):
    for _, key, t, stride in matrix_specs(model, layer):
        path = model.shards[t.shard].path
        with open(path, "rb") as source:
            fd = source.fileno()
            for expert in ids:
                start = t.offset + expert * stride
                reject_sparse_range(fd, start, stride, f"{key} expert {expert}")


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_written(path, data, label):
    if path.stat().st_size != len(data):
        raise ValueError(f"{label}: written size mismatch")
    with path.open("rb") as source:
        reject_sparse_range(source.fileno(), 0, len(data), label)
    expected = hashlib.sha256(data).hexdigest()
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"{label}: written hash mismatch {actual} != {expected}")


def build_layer(model, layer, ids):
    specs = matrix_specs(model, layer)
    expert_bytes = sum(stride for _, _, _, stride in specs)
    raw_chunks = []
    tile_chunks = []
    experts = []
    for expert in ids:
        raw_expert = model.expert(layer, expert)
        if len(raw_expert) != expert_bytes:
            raise ValueError(f"layer {layer} expert {expert}: short raw expert")
        try:
            tile_expert = expert_tiles(model, layer, expert, verify=True)
        except Exception as error:
            raise ValueError(
                f"layer {layer} expert {expert}: STile roundtrip failed: {error}"
            ) from error
        if len(tile_expert) != len(raw_expert):
            raise ValueError(f"layer {layer} expert {expert}: packed size mismatch")
        offset = 0
        for _, key, _, stride in specs:
            raw_part = raw_expert[offset:offset + stride]
            tile_part = tile_expert[offset:offset + stride]
            if not raw_part.strip(b"\x00"):
                raise ValueError(f"{key} expert {expert}: zero matrix")
            if not tile_part.strip(b"\x00"):
                raise ValueError(f"{key} expert {expert}: zero packed matrix")
            if tile_part == raw_part:
                raise ValueError(f"{key} expert {expert}: packed identical to raw")
            offset += stride
        if tile_expert == raw_expert:
            raise ValueError(f"layer {layer} expert {expert}: packed identical to raw")
        raw_chunks.append(raw_expert)
        tile_chunks.append(tile_expert)
        experts.append({
            "id": expert,
            "raw_bytes": len(raw_expert),
            "raw_sha256": hashlib.sha256(raw_expert).hexdigest(),
            "tile_bytes": len(tile_expert),
            "tile_sha256": hashlib.sha256(tile_expert).hexdigest(),
        })
    raw_blob = b"".join(raw_chunks)
    tile_blob = b"".join(tile_chunks)
    if raw_blob == tile_blob:
        raise ValueError(f"layer {layer}: packed identical to raw")
    return raw_blob, tile_blob, experts


def write_exclusive(path, data, created):
    with path.open("xb") as target:
        created.append(path)
        target.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", required=True, type=Path,
                        help="directory containing the three GLM-*.gguf shards")
    parser.add_argument("--trunk-dir", "--trunk", dest="trunk_dir", required=True, type=Path,
                        help="trunk directory with ref<layer>.npz and hashes.json")
    parser.add_argument("--output", "--output-dir", dest="output", required=True, type=Path,
                        help="new fixture output directory (never overwritten)")
    parser.add_argument("--layers", default=",".join(map(str, DEFAULT_LAYERS)),
                        help="comma-separated trunk layers (default: 8,23,24,41,44)")
    args = parser.parse_args()

    layers = parse_layers(args.layers)
    if args.output.exists() and not args.output.is_dir():
        raise ValueError(f"output is not a directory: {args.output}")
    targets = [args.output / f"{layer}.{ext}" for layer in layers for ext in ("raw", "tile")]
    targets.append(args.output / "manifest.json")
    for target in targets:
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")

    paths = sorted(args.model_root.glob("GLM-*.gguf"))
    if len(paths) != 3:
        raise ValueError(f"expected three GLM-*.gguf shards in {args.model_root}, got {len(paths)}")
    hashes_path = args.trunk_dir / "hashes.json"
    if not hashes_path.is_file():
        raise ValueError(f"missing hashes file: {hashes_path}")
    hashes = json.loads(hashes_path.read_text(encoding="utf-8"))
    if not isinstance(hashes, dict):
        raise ValueError(f"{hashes_path}: expected JSON object")

    created = []
    try:
        with Model(paths) as model:
            verified = []
            for layer in layers:
                ids = load_router_ids(args.trunk_dir / f"ref{layer}.npz")
                expected_base, expected_experts = load_expected_hash(hashes, layer)
                reject_sparse_holes(model, layer, ids)
                actual_base = base_digest(model, layer)
                if actual_base != expected_base:
                    raise ValueError(
                        f"layer {layer} base hash mismatch: {actual_base} != {expected_base}"
                    )
                actual_experts = expert_digest(model, sorted(set(ids)), layer)
                if actual_experts != expected_experts:
                    raise ValueError(
                        f"layer {layer} expert hash mismatch: "
                        f"{actual_experts} != {expected_experts}"
                    )
                verified.append((layer, ids, actual_base, actual_experts))

            args.output.mkdir(parents=True, exist_ok=True)
            manifest_layers = []
            for layer, ids, base_hash, experts_hash in verified:
                raw_blob, tile_blob, experts = build_layer(model, layer, ids)
                raw_name, tile_name = f"{layer}.raw", f"{layer}.tile"
                raw_path = args.output / raw_name
                tile_path = args.output / tile_name
                write_exclusive(raw_path, raw_blob, created)
                verify_written(raw_path, raw_blob, raw_name)
                write_exclusive(tile_path, tile_blob, created)
                verify_written(tile_path, tile_blob, tile_name)
                raw_sha = hashlib.sha256(raw_blob).hexdigest()
                tile_sha = hashlib.sha256(tile_blob).hexdigest()
                manifest_layers.append({
                    "layer": layer,
                    "router_ids": ids,
                    "raw": {"file": raw_name, "bytes": len(raw_blob), "sha256": raw_sha},
                    "tile": {"file": tile_name, "bytes": len(tile_blob), "sha256": tile_sha},
                    "base_digest": base_hash,
                    "expert_digest": experts_hash,
                    "experts": experts,
                })
                print(f"layer {layer}: ids={ids} raw={len(raw_blob)} {raw_sha} "
                      f"tile={len(tile_blob)} {tile_sha}", flush=True)

            manifest = {
                "format": "glm-s24-expert-fixtures-v1",
                "token_id": TOKEN_ID,
                "model_shards": [path.name for path in paths],
                "expert_layout": list(PROJECTIONS),
                "layers": manifest_layers,
            }
            manifest_data = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
            manifest_path = args.output / "manifest.json"
            write_exclusive(manifest_path, manifest_data, created)
            verify_written(manifest_path, manifest_data, "manifest.json")
            print(f"wrote {len(manifest_layers)} layers to {args.output}", flush=True)
    except BaseException:
        for path in created:
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        raise


if __name__ == "__main__":
    main()
