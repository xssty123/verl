# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stream the live Qwen4 PLE embedding under its checkpoint shard names."""

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch.distributed.tensor import DTensor, Shard


@lru_cache(maxsize=16)
def checkpoint_parts(model_dir, name, rows, width):
    """Read only the index and tensor headers. vLLM addresses shards by numeric ID."""
    root = Path(model_dir)
    weights = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = name.removesuffix(".weight") + ".shard_"
    files = defaultdict(list)
    for key, filename in weights.items():
        if key.startswith(prefix) and key.endswith(".weight"):
            index = key[len(prefix) : -len(".weight")]
            if index.isdecimal():
                files[filename].append((int(index), key))

    parts = []
    for filename, keys in files.items():
        with safe_open(root / filename, framework="pt", device="cpu") as checkpoint:
            for index, key in keys:
                header = checkpoint.get_slice(key)
                parts.append((index, key, tuple(header.get_shape()), header.get_dtype()))
    parts.sort()
    if not parts:
        raise ValueError(f"Missing Qwen4 PLE checkpoint shards for {name} in {root}")
    rows_per_part = (rows + len(parts) - 1) // len(parts)
    layout = []
    for expected, (index, key, shape, dtype) in enumerate(parts):
        start = expected * rows_per_part
        size = min(rows_per_part, rows - start)
        if index != expected or shape != (size, width) or size <= 0 or dtype != "BF16":
            raise ValueError(f"Invalid Qwen4 PLE checkpoint shard {key}: shape={shape}, dtype={dtype}")
        layout.append((key, start, size))
    return tuple(layout)


def iter_ple_shards(name, param, model_dir, device, trace=False):
    """Broadcast only the actor rows needed for one vLLM checkpoint shard at a time."""
    rows, width = param.shape
    parts = checkpoint_parts(model_dir, name, rows, width)
    group = None
    rank = 0
    world = 1
    local = param
    if isinstance(param, DTensor):
        axes = [i for i, p in enumerate(param.placements) if not p.is_replicate()]
        if axes:
            placement = param.placements[axes[0]]
            if len(axes) != 1 or type(placement) is not Shard or placement.dim != 0:
                raise ValueError(f"Unsupported Qwen4 PLE placements for {name}: {param.placements}")
            group = param.device_mesh.get_group(axes[0])
            rank, world = dist.get_rank(group), dist.get_world_size(group)
        local = param.to_local()
    local = local.detach()
    rank_rows = (rows + world - 1) // world
    expected_rows = max(0, min(rank_rows, rows - rank * rank_rows))
    if tuple(local.shape) != (expected_rows, width):
        raise ValueError(f"Unexpected Qwen4 PLE local shape on rank {rank}: {local.shape}")

    for key, start, size in parts:
        stop = start + size
        chunk = torch.empty((size, width), dtype=torch.bfloat16, device=device)
        for owner in range(start // rank_rows, (stop - 1) // rank_rows + 1):
            base = owner * rank_rows
            left, right = max(start, base), min(stop, base + rank_rows)
            target = chunk.narrow(0, left - start, right - left)
            if rank == owner:
                target.copy_(local.narrow(0, left - base, right - left))
            if world > 1:
                dist.broadcast(target, src=dist.get_global_rank(group, owner), group=group)
        if trace and rank == 0:
            print(f"[Q4_SYNC_PLE] {key} rows=[{start},{stop}) shape={tuple(chunk.shape)} dtype={chunk.dtype}", flush=True)
        yield key, chunk
