"""Export a linear interpolation of two compatible full safetensors checkpoints."""

import json
import math
import shutil
import struct
import tempfile
from pathlib import Path

from .artifacts import write_json
from .inference import checkpoint_identity
from .records import checksum

_INDEX = "model.safetensors.index.json"
_REQUIRED_METADATA = ("config.json", "tokenizer.json", "tokenizer_config.json")
_OPTIONAL_METADATA = (
    "generation_config.json",
    "chat_template.jinja",
    "processor_config.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "tokenizer.model",
)
_CHUNK_BYTES = 8 * 1024 * 1024


def _layout(path):
    from safetensors import safe_open

    weight_map = {}
    shards = {}
    index = path / _INDEX
    if index.is_file():
        weights = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        names = sorted(set(weights.values()))
    else:
        if not (path / "model.safetensors").is_file():
            raise ValueError("expected model.safetensors or a sharded checkpoint index")
        weights = None
        names = ["model.safetensors"]
    for name in names:
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("malformed safetensors shard name")
        file = path / name
        with safe_open(file, framework="pt", device="cpu") as tensors, file.open("rb") as source:
            length = source.read(8)
            header = length + source.read(struct.unpack("<Q", length)[0])
            info = json.loads(header[8:])
            info.pop("__metadata__", None)
            if set(info) != set(tensors.keys()) or set(info) & weight_map.keys():
                raise ValueError("invalid or duplicate weight names")
            shards[name] = (header, info)
            weight_map.update(dict.fromkeys(info, name))
    if not weight_map or (weights is not None and weight_map != weights):
        raise ValueError("checkpoint index does not describe the actual parameters")
    return weight_map, shards


def _blend(left, right, dtype, share, torch):
    if not dtype.is_floating_point:
        if left != right:
            raise ValueError("non-floating buffers differ between parents")
        return left
    a = torch.frombuffer(bytearray(left), dtype=dtype)
    b = torch.frombuffer(bytearray(right), dtype=dtype)
    precision = torch.float64 if dtype == torch.float64 else torch.float32
    blended = (a.to(precision) * (1 - share) + b.to(precision) * share).to(dtype)
    if not torch.isfinite(blended).all().item():
        raise ValueError("parameter merge produced a non-finite value")
    return blended.view(torch.uint8).numpy().tobytes()


def merge(args):
    import torch

    left, right, output = map(Path, (args.left, args.right, args.output))
    share = args.right_share
    if not 0 < share < 1 or output.exists() or output.resolve() in {left.resolve(), right.resolve()}:
        raise ValueError("choose a new output directory and a right share strictly between zero and one")
    parents = [checkpoint_identity(path) for path in (left, right)]
    left_weights, left_shards = _layout(left)
    right_weights, right_shards = _layout(right)
    if left_weights.keys() != right_weights.keys():
        raise ValueError("parent parameter names differ")
    dtypes = {
        code: getattr(torch, name)
        for code, name in (
            ("BF16", "bfloat16"),
            ("F16", "float16"),
            ("F32", "float32"),
            ("F64", "float64"),
            ("BOOL", "bool"),
            ("U8", "uint8"),
            ("I8", "int8"),
            ("I16", "int16"),
            ("I32", "int32"),
            ("I64", "int64"),
        )
    }
    files = {}
    for filename in (*_REQUIRED_METADATA, *_OPTIONAL_METADATA):
        a, b = left / filename, right / filename
        if filename in _REQUIRED_METADATA and not (a.is_file() and b.is_file()):
            raise ValueError(f"missing required parent metadata: {filename}")
        if a.is_file() and b.is_file() and checksum(a) != checksum(b):
            raise ValueError(f"incompatible parent metadata: {filename}")
        if a.is_file() or b.is_file():
            files[filename] = a if a.is_file() else b
    if (left / _INDEX).exists():
        files[_INDEX] = left / _INDEX
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".merge-", dir=output.parent) as scratch:
        stage = Path(scratch) / "export"
        stage.mkdir()
        for filename, source in files.items():
            shutil.copyfile(source, stage / filename)
        shard_hashes = {}
        for filename, (header, entries) in left_shards.items():
            print(f"Merging {filename}", flush=True)
            with (left / filename).open("rb") as a, (stage / filename).open("wb") as merged:
                merged.write(header)
                for key, meta in sorted(entries.items(), key=lambda item: item[1]["data_offsets"][0]):
                    right_filename = right_weights[key]
                    right_header, right_entries = right_shards[right_filename]
                    other = right_entries[key]
                    tag, shape = meta["dtype"], meta["shape"]
                    start, end = meta["data_offsets"]
                    other_start, other_end = other["data_offsets"]
                    if tag not in dtypes or (tag, shape) != (other["dtype"], other["shape"]):
                        raise ValueError(f"incompatible parameter type or shape: {key}")
                    dtype = dtypes[tag]
                    if (
                        end - start != other_end - other_start
                        or end - start != math.prod(shape) * dtype.itemsize
                    ):
                        raise ValueError("incompatible parameter size")
                    if merged.tell() != len(header) + start:
                        raise ValueError("noncontiguous source tensor layout")
                    a.seek(len(header) + start)
                    with (right / right_filename).open("rb") as b:
                        b.seek(len(right_header) + other_start)
                        for position in range(start, end, _CHUNK_BYTES):
                            size = min(_CHUNK_BYTES, end - position)
                            first, second = a.read(size), b.read(size)
                            if len(first) != size or len(second) != size:
                                raise ValueError("truncated source tensor")
                            merged.write(_blend(first, second, dtype, share, torch))
            shard_hashes[filename] = checksum(stage / filename)
        exported_weights, _ = _layout(stage)
        if exported_weights != left_weights or parents != [
            checkpoint_identity(p) for p in (left, right)
        ]:
            raise ValueError("checkpoint layout changed during export")
        receipt = {
            "parents": parents,
            "weights": [1 - share, share],
            "parameters": len(left_weights),
            "shard_sha256": shard_hashes,
        }
        write_json(stage / "merge_manifest.json", receipt)
        stage.rename(output)
    return {"output": str(output), "parameters": len(left_weights), "weights": receipt["weights"]}
