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

"""Load Qwen4 PLE and describe its live rollout layout."""

import json
import logging
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import SafetensorError, safe_open
from torch.distributed.tensor import DTensor


@lru_cache(maxsize=16)
def _weight_map(model_dir):
    root = Path(model_dir)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        weights = json.loads(index_path.read_text())["weight_map"]
    else:
        candidates = list(root.glob("*.safetensors"))
        if len(candidates) != 1:
            raise ValueError(f"Expected a safetensors index or a single weights file in {root}")
        with safe_open(candidates[0], framework="pt", device="cpu") as checkpoint:
            weights = dict.fromkeys(checkpoint.keys(), candidates[0].name)
    if not isinstance(weights, dict):
        raise ValueError("Expected a safetensors weight_map dictionary")
    return weights


@lru_cache(maxsize=16)
def checkpoint_parts(model_dir, name, rows, width, expected_parts, *, split_direct=True):
    """Check HF headers and plan the row partitions required by the rollout loader."""
    if type(expected_parts) is not int or expected_parts <= 0:
        raise ValueError(f"Invalid split_ngram_parts for {name}: {expected_parts}")
    rows_per_part = (rows + expected_parts - 1) // expected_parts
    if rows_per_part * (expected_parts - 1) >= rows:
        raise ValueError(f"Empty PLE output part for {rows} rows and split_ngram_parts={expected_parts}")
    root = Path(model_dir)
    weights = _weight_map(model_dir)
    prefix = name.removesuffix(".weight") + ".shard_"
    files = defaultdict(list)
    for key, filename in weights.items():
        if key.startswith(prefix) and key.endswith(".weight"):
            index = key[len(prefix) : -len(".weight")]
            if not index.isascii() or not index.isdecimal() or index != str(int(index)):
                raise ValueError(f"Invalid Qwen4 PLE shard name {key}")
            files[filename].append((int(index), key))

    if name in weights:
        if files:
            raise ValueError(f"Mixed direct and sharded Qwen4 PLE weights for {name}")
        with safe_open(root / weights[name], framework="pt", device="cpu") as checkpoint:
            header = checkpoint.get_slice(name)
            if tuple(header.get_shape()) != (rows, width) or header.get_dtype() not in ("BF16", "F32"):
                raise ValueError(f"Invalid direct Qwen4 PLE weight {name}")
        if not split_direct:
            return None
        # Use the receiver's row layout without gathering a direct VP weight.
        return tuple(
            (f"{prefix}{i}.weight", start, min(rows_per_part, rows - start))
            for i, start in enumerate(range(0, rows, rows_per_part))
        )

    parts = []
    for filename, keys in files.items():
        with safe_open(root / filename, framework="pt", device="cpu") as checkpoint:
            for index, key in keys:
                header = checkpoint.get_slice(key)
                parts.append((index, key, tuple(header.get_shape()), header.get_dtype()))
    parts.sort()
    if not parts:
        raise ValueError(f"Missing Qwen4 PLE checkpoint shards for {name} in {root}")
    if len(parts) != expected_parts:
        raise ValueError(f"Expected {expected_parts} Qwen4 PLE shards for {name}, found {len(parts)}")
    layout = []
    for expected, (index, key, shape, dtype) in enumerate(parts):
        start = expected * rows_per_part
        size = min(rows_per_part, rows - start)
        if index != expected or shape != (size, width) or size <= 0 or dtype != "BF16":
            raise ValueError(f"Invalid Qwen4 PLE checkpoint shard {key}: shape={shape}, dtype={dtype}")
        layout.append((key, start, size))
    return tuple(layout)


def iter_ple_shards(name, param, model_dir, expected_parts, device):
    """Resolve the checkpoint inside Turbo's collective layout validation."""
    from fsdp_turbo.distributed.vocab_parallel import iter_vocab_weight_parts

    def distributed_parts():
        try:
            yield from checkpoint_parts(model_dir, name, *param.shape, expected_parts)
        except SafetensorError as exc:
            raise ValueError(f"Unreadable Qwen4 PLE header for {name}: {exc}") from exc

    if isinstance(param, DTensor):
        parts = distributed_parts()
    else:
        parts = checkpoint_parts(model_dir, name, *param.shape, expected_parts, split_direct=False)
        if parts is None:
            yield name, param
            return
    yield from iter_vocab_weight_parts(param, parts, device=device, dtype=torch.bfloat16)


def restore_ple_device(model: torch.nn.Module) -> None:
    """Restore non-FSDP PLE shards to their VP mesh after whole-model CPU offload."""
    for name, embedding in model.named_modules():
        if not name.endswith(".ple.ple_embedding.ngram_embedding"):
            continue
        weight = embedding.weight
        # DTensor.to_local() sends gradients to the mesh device, even for a CPU shard.
        if isinstance(weight, DTensor) and weight.device.type != weight.device_mesh.device_type:
            embedding.to(weight.device_mesh.device_type)


_PLE_SUFFIX = ".ple.ple_embedding.ngram_embedding.weight"
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def _source_parts(model_dir, name, shape, count):
    layout = checkpoint_parts(model_dir, name, *shape, count, split_direct=False)
    return layout if layout is not None else ((name, 0, shape[0]),)


def _check_ranks(error, stage, *, tables=None):
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, (error, tables))
    errors = [message for message, _ in reports]
    if any(errors):
        raise ValueError(f"Qwen4 {stage} failed: {errors}")
    if any(names != tables for _, names in reports):
        raise ValueError(f"Qwen4 {stage} failed: PLE tables differ across ranks")


def load_regular_hf_weights(model, model_dir, dtype):
    """Use Transformers 5.26's normal converters while PLE remains on meta."""
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.modeling_utils import LoadStateDictConfig

    names = {name: param for name, param in model.named_parameters() if name.endswith(_PLE_SUFFIX)}
    if not names or any(not table.is_meta for table in names.values()):
        raise ValueError("Expected deferred meta PLE tables")
    count = model.config.text_config.split_ngram_parts
    deferred = {
        key for name, table in names.items() for key, _, _ in _source_parts(model_dir, name, table.shape, count)
    }
    files = defaultdict(list)
    for key, filename in _weight_map(model_dir).items():
        if key not in deferred:
            files[filename].append(key)
    config = LoadStateDictConfig(
        pretrained_model_name_or_path=str(model_dir),
        dtype=dtype,
        dtype_plan=model._get_dtype_plan(dtype),
        weight_mapping=get_model_conversion_mapping(model, None, None),
        use_safetensors=True,
    )
    with ExitStack() as stack:
        state = {}
        for filename, keys in files.items():
            source = stack.enter_context(safe_open(Path(model_dir) / filename, framework="pt", device="cpu"))
            for key in keys:
                state[key] = source.get_slice(key)
        info, _ = model._load_pretrained_model(model, state, None, config)
    # HF would otherwise allocate and randomize the deferred full parameter.
    if not set(names).issubset(info.missing_keys):
        raise ValueError("A deferred PLE table was unexpectedly loaded by Transformers")
    info.missing_keys.difference_update(names)
    for table in names.values():
        table._is_hf_initialized = True
    info = model._finalize_model_loading(model, config, info)
    if info.missing_keys or info.mismatched_keys or info.conversion_errors or info.error_msgs:
        raise ValueError(f"Incomplete ordinary checkpoint load: {info}")
    if not all(model.get_parameter(name).is_meta for name in names):
        raise RuntimeError("Unexpected full PLE allocation during HF load")
    model.set_use_kernels(False)
    logger.info("[Q4_VP_INIT] rank=0 deferred=%d HF keys, tables=%d on meta", len(deferred), len(names))


def init_ple_model(model_cls, config, model_dir, dtype):
    """Build the same meta model on all ranks and load only regular HF weights on rank zero."""
    error = None
    try:
        with torch.device("meta"):
            model = model_cls._from_config(deepcopy(config), dtype=dtype).eval()
        if dist.get_rank() == 0:
            load_regular_hf_weights(model, model_dir, dtype)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    _check_ranks(error, "HF initialization")
    return model


def materialize_ple_shards(model):
    """Materialize rank zero's local meta shards before verl calls model.to(device)."""
    error = None
    try:
        names = [key for key, _ in model.named_parameters() if key.endswith(_PLE_SUFFIX)]
        if not names:
            raise ValueError("No PLE table after Turbo wrapping")
        for name in names:
            param = model.get_parameter(name)
            if not isinstance(param, DTensor) or not param.is_meta:
                raise ValueError(f"Expected a meta VP DTensor for {name}")
            if dist.get_rank() == 0:
                model.get_submodule(name.removesuffix(".weight")).to_empty(
                    device=param.device_mesh.device_type, recurse=False
                )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    _check_ranks(error, "VP materialization")


@torch.no_grad()
def load_state_dict_with_sharded_ple(model, full_state, *, options, model_dir, expected_parts, chunk_bytes=64 << 20):
    """Restore ordinary DCP weights, then read this rank's PLE rows from the original files."""
    from dataclasses import replace

    from fsdp_turbo.distributed.vocab_parallel import load_vocab_weight_
    from torch.distributed.checkpoint.state_dict import set_model_state_dict

    state = model.state_dict(keep_vars=True)
    names = sorted(name for name in state if name.endswith(_PLE_SUFFIX))
    error = None
    try:
        if not names or not options.full_state_dict or not options.broadcast_from_rank0:
            raise ValueError("Expected full-state broadcast and PLE tables")
        if dist.get_rank() == 0:
            missing = set(state) - set(full_state)
            unexpected = set(full_state) - set(state)
            if missing or unexpected:
                raise ValueError(f"State dict mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
        for name in names:
            if not isinstance(state[name], DTensor):
                raise ValueError(f"{name} must be a row-sharded 2D DTensor")
    except ValueError as exc:
        error = str(exc)
    _check_ranks(error, "ordinary state validation", tables=names)
    regular = {name: value for name, value in full_state.items() if name not in names}
    result = set_model_state_dict(model, regular, options=replace(options, strict=False))
    error = None
    try:
        missing = set(result.missing_keys) - set(names)
        if missing or result.unexpected_keys:
            raise RuntimeError(f"State dict mismatch: missing={sorted(missing)}, unexpected={result.unexpected_keys}")
        state = model.state_dict(keep_vars=True)
        weights = _weight_map(model_dir)
        # No worker may enter Turbo's VP collective until all headers are available.
        layouts = {name: _source_parts(model_dir, name, state[name].shape, expected_parts) for name in names}
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    _check_ranks(error, "local row loading preparation")

    for name, layout in layouts.items():
        error = None
        try:
            weight = state[name]
            with ExitStack() as stack:
                handles = {}

                def read_rows(key, start, stop, handles=handles, stack=stack):
                    filename = weights[key]
                    if filename not in handles:
                        opened = safe_open(Path(model_dir) / filename, framework="pt", device="cpu")
                        handles[filename] = stack.enter_context(opened)
                    return handles[filename].get_slice(key)[start:stop]

                rows = load_vocab_weight_(weight, layout, read_rows, max_chunk_bytes=chunk_bytes)
                logger.info(
                    "[Q4_VP_INIT] rank=%s table=%s rows=%d files=%d dtype=%s",
                    dist.get_rank(),
                    name,
                    rows,
                    len(handles),
                    weight.dtype,
                )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        _check_ranks(error, f"local row loading for {name}")
    return result
