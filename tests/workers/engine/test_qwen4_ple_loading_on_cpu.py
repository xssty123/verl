# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""CPU distributed regression tests for opt-in PLE initialization."""

import importlib.util
import json
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file
from torch.distributed.checkpoint.state_dict import StateDictOptions
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor


def _load_helper():
    path = Path(__file__).resolve().parents[3] / "verl/workers/engine/fsdp/qwen4_ple.py"
    spec = importlib.util.spec_from_file_location("ple_loader_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _worker(rank, world, rendezvous):
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world, timeout=timedelta(seconds=60)
    )
    try:
        mesh = init_device_mesh("cpu", (2, 2))
        ple = _load_helper()
        root = Path(rendezvous).parent
        name = "layer.ple.ple_embedding.ngram_embedding.weight"
        options = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, cpu_offload=True)
        original_broadcast = dist.broadcast
        from torch.distributed.checkpoint.state_dict import set_model_state_dict

        # Verify the actual meta -> VP -> rank-zero to_empty path before the state loader.
        mesh1d = init_device_mesh("cpu", (world,))
        deferred = torch.nn.Module()
        deferred.layer = torch.nn.Module()
        deferred.layer.ple = torch.nn.Module()
        deferred.layer.ple.ple_embedding = torch.nn.Module()
        embedding = torch.nn.Embedding(7, 3, device="meta")
        deferred.layer.ple.ple_embedding.ngram_embedding = embedding
        embedding.weight = torch.nn.Parameter(distribute_tensor(embedding.weight.detach(), mesh1d, [Shard(0)]))
        ple.materialize_ple_shards(deferred)
        assert embedding.weight.is_meta == (rank != 0)
        if rank:
            deferred.to_empty(device="cpu")
        assert not embedding.weight.is_meta
        assert embedding.weight.to_local().shape == (2 if rank < 3 else 1, 3)

        for rows in (7, 1):
            count = 3 if rows == 7 else 1
            directory = root if rows == 7 else root / "one"
            loader = partial(ple.load_state_dict_with_sharded_ple, model_dir=directory, expected_parts=count)
            for dtype in (torch.float32, torch.bfloat16):
                source = torch.arange(rows * 3, dtype=torch.float32).reshape(rows, 3)
                shard_rows = (rows + 1) // 2
                start = min(rows, mesh.get_coordinate()[1] * shard_rows)
                stop = min(rows, start + shard_rows)
                local = torch.full((stop - start, 3), -1, dtype=dtype)
                param = DTensor.from_local(
                    local, mesh, [Replicate(), Shard(0)], shape=source.shape, stride=source.stride()
                )
                model = torch.nn.Module()
                model.layer = torch.nn.Module()
                model.layer.ple = torch.nn.Module()
                model.layer.ple.ple_embedding = torch.nn.Module()
                model.layer.ple.ple_embedding.ngram_embedding = torch.nn.Module()
                model.layer.ple.ple_embedding.ngram_embedding.register_parameter("weight", torch.nn.Parameter(param))
                model.register_parameter("ordinary", torch.nn.Parameter(torch.zeros(2)))
                full = (
                    {name: torch.empty_like(source, device="meta"), "ordinary": torch.tensor([5.0, 9.0])}
                    if rank == 0
                    else {}
                )
                seen = []

                def broadcast(tensor, *args, seen=seen, **kwargs):
                    seen.append(tensor.numel() * tensor.element_size())
                    return original_broadcast(tensor, *args, **kwargs)

                def regular_load(module, state, **kwargs):
                    assert name not in state
                    return set_model_state_dict(module, state, **kwargs)

                with (
                    patch.object(dist, "broadcast", broadcast),
                    # Simulate the Ascend DTensor detach failure after device migration.
                    patch.object(DTensor, "detach", side_effect=RuntimeError("DTensor detach device mismatch")),
                    patch("torch.distributed.checkpoint.state_dict.set_model_state_dict", regular_load),
                ):
                    loader(model, full, options=options, chunk_bytes=24)
                actual = dict(model.named_parameters())[name].to_local()
                torch.testing.assert_close(actual, source[start:stop].to(dtype))
                assert actual.dtype == dtype
                torch.testing.assert_close(model.ordinary, torch.tensor([5.0, 9.0]))
                assert seen and max(seen) <= 24

                if rows == 7:
                    # VP splits rows 4+3, while the three checkpoint parts use 3+3+1.
                    # The second part therefore needs live data from two owners.
                    with torch.no_grad():
                        actual.add_(1)
                    with patch.object(DTensor, "full_tensor", side_effect=AssertionError("unexpected gather")):
                        loader(model, full, options=options, model_dir=root / "direct", chunk_bytes=24)
                    actual = dict(model.named_parameters())[name].to_local()
                    torch.testing.assert_close(actual, source[start:stop].to(dtype))
                    with torch.no_grad():
                        actual.add_(1)
                    prefix = name.removesuffix(".weight")
                    with patch.object(DTensor, "full_tensor", side_effect=AssertionError("full PLE allocation")):
                        for folder in (root, root / "direct"):
                            live = dict(model.named_parameters())[name]
                            parts = list(ple.iter_ple_shards(name, live, folder, 3, "cpu"))
                            assert [key for key, _ in parts] == [f"{prefix}.shard_{i}.weight" for i in range(3)]
                            torch.testing.assert_close(torch.cat([part for _, part in parts]), (source + 1).bfloat16())
                    # One local file failure must surface on all ranks.
                    with (
                        patch("fsdp_turbo.distributed.vocab_parallel.load_vocab_weight_") as vp_load,
                        pytest.raises(ValueError, match="local row loading preparation"),
                    ):
                        loader(model, full, options=options, model_dir=root if rank else root / "absent")
                    vp_load.assert_not_called()
                    # Only one member of each VP group fails to read its local checkpoint.
                    folder = root if rank % 2 else root / "inaccessible"
                    with pytest.raises(ValueError, match="Invalid vocabulary"):
                        next(ple.iter_ple_shards(name, live, folder, 3, "cpu"))

                # A missing CPU source must fail on all ranks before tensor broadcasts.
                with pytest.raises(ValueError, match="State dict mismatch"):
                    loader(model, {}, options=options, chunk_bytes=24)

                # Ordinary missing keys must not be silently swallowed by strict=False.
                missing_regular = {name: source} if rank == 0 else {}
                with pytest.raises(ValueError, match="ordinary"):
                    loader(model, missing_regular, options=options, chunk_bytes=24)

        with pytest.raises(ValueError, match="PLE tables differ"):
            ple._check_ranks(None, "table order", tables=[name] if rank else [name, "extra"])

        # A read failure on one rank must stop every worker before the next VP collective.
        from fsdp_turbo.distributed.vocab_parallel import load_vocab_weight_

        second = "other.ple.ple_embedding.ngram_embedding.weight"
        state = {name: param, second: param}
        entered = []

        def load_table(weight, layout, read_rows, **kwargs):
            entered.append(layout[0][0])
            if rank == 0:

                def read_rows(*args):
                    raise OSError("read failed")

            return load_vocab_weight_(weight, layout, read_rows, **kwargs)

        with (
            patch.object(model, "state_dict", return_value=state),
            patch(
                "torch.distributed.checkpoint.state_dict.set_model_state_dict",
                return_value=SimpleNamespace(missing_keys=list(state), unexpected_keys=[]),
            ),
            patch.object(ple, "_source_parts", side_effect=lambda _dir, key, *_: ((key, 0, 1),)),
            patch.object(ple, "_weight_map", return_value={name: "model.safetensors"}),
            patch("fsdp_turbo.distributed.vocab_parallel.load_vocab_weight_", side_effect=load_table),
            pytest.raises(ValueError, match="read failed"),
        ):
            loader(model, state if rank == 0 else {}, options=options)
        assert entered == [name]

        # Replicated PLE is explicitly unsupported: there is no bounded local shard.
        model.layer.ple.ple_embedding.ngram_embedding.weight = torch.nn.Parameter(torch.zeros(1, 3))
        with pytest.raises(ValueError, match="row-sharded"):
            loader(model, {}, options=options)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("sharded_load", [False, True])
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("layout", ["direct", "sharded", "mixed", "missing"])
def test_ple_export_layout(tmp_path, sharded_load, indexed, layout):
    from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead

    engine = object.__new__(FSDPTurboEngineWithLMHead)
    config = SimpleNamespace(model_type="qwen4_moe", text_config=SimpleNamespace(split_ngram_parts=3))
    engine.model_config = SimpleNamespace(hf_config=config, local_path=str(tmp_path))
    engine.engine_config = SimpleNamespace(qwen4_ple_sharded_load=sharded_load)
    prefix = "layer.ple.ple_embedding.ngram_embedding"
    name = f"{prefix}.weight"
    weight = torch.zeros(7, 3, dtype=torch.bfloat16)
    shards = {f"{prefix}.shard_{i}.weight": part for i, part in enumerate(weight.chunk(3))}
    tensors = {name: weight} if layout == "direct" else shards.copy()
    if layout == "mixed":
        tensors[name] = weight.clone()
    if layout == "missing":
        del tensors[f"{prefix}.shard_2.weight"]
    save_file(tensors, tmp_path / "model.safetensors")
    if indexed:
        index = {"weight_map": dict.fromkeys(tensors, "model.safetensors")}
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

    # The checkpoint supplies only the layout. Export the updated actor values.
    live = torch.arange(21, dtype=torch.float32).reshape(7, 3)
    stream = engine._export_weight(name, live, "cpu")
    if layout in ("mixed", "missing"):
        with pytest.raises(ValueError, match="Mixed|Expected 3"):
            next(stream)
    elif layout == "direct":
        [(key, value)] = stream
        assert key == name and value is live
    else:
        keys, values = zip(*stream, strict=True)
        assert list(keys) == list(shards)
        torch.testing.assert_close(torch.cat(values), live.bfloat16())


def test_ple_streaming_distributed(tmp_path):
    keys = {
        f"layer.ple.ple_embedding.ngram_embedding.shard_{i}.weight": part
        for i, part in enumerate(torch.arange(21, dtype=torch.bfloat16).view(7, 3).chunk(3))
    }
    save_file(keys, tmp_path / "weights.safetensors")
    index = {"weight_map": dict.fromkeys(keys, "weights.safetensors")}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    (tmp_path / "direct").mkdir()
    save_file(
        {"layer.ple.ple_embedding.ngram_embedding.weight": torch.arange(21, dtype=torch.bfloat16).view(7, 3)},
        tmp_path / "direct/model.safetensors",
    )
    (tmp_path / "one").mkdir()
    save_file(
        {"layer.ple.ple_embedding.ngram_embedding.weight": torch.arange(3, dtype=torch.bfloat16).view(1, 3)},
        tmp_path / "one/model.safetensors",
    )
    mp.spawn(_worker, args=(4, str(tmp_path / "rendezvous")), nprocs=4, join=True)


@pytest.mark.parametrize("parts", [0, None, -1, 5])
def test_bad_export_count(tmp_path, parts):
    with pytest.raises(ValueError, match="split_ngram_parts"):
        _load_helper().checkpoint_parts(tmp_path, "layer.weight", 7, 3, parts)


@pytest.mark.parametrize("bad", [torch.zeros(6, 3), torch.zeros(7, 3, dtype=torch.int64)])
def test_invalid_direct_header(tmp_path, bad):
    save_file({"layer.weight": bad}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="Invalid direct"):
        _load_helper().checkpoint_parts(tmp_path, "layer.weight", 7, 3, 3)


def test_numbered_parts_in_multiple_files(tmp_path):
    name = "layer.ple.ple_embedding.ngram_embedding"
    parts = {f"{name}.shard_{i}.weight": torch.zeros(2, 3, dtype=torch.bfloat16) for i in range(12)}
    weight_map = {}
    for i in range(2):
        filename = f"model-{i}.safetensors"
        tensors = {k: parts[k] for k in sorted(parts)[i::2]}
        tensors[f"ordinary.{i}"] = torch.ones(3)
        save_file(tensors, tmp_path / filename)
        weight_map.update(dict.fromkeys(tensors, filename))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    layout = _load_helper().checkpoint_parts(tmp_path, name + ".weight", 24, 3, 12)
    assert layout == tuple((key, 2 * i, 2) for i, key in enumerate(parts))


@pytest.mark.parametrize("direct", [False, True])
def test_hf_load_defers_only_ple(tmp_path, direct):
    from copy import deepcopy

    pytest.importorskip("transformers.models.qwen4_moe")
    from fsdp_turbo.models.qwen.qwen4_moe import Qwen4MoeForConditionalGeneration
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig

    config = Qwen4MoeConfig(
        text_config=dict(
            vocab_size=256,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            hc_lowrank=8,
            ple_layer_ids=[2],
            ngram_vocab_size_base=20,
            heads_per_ngram=2,
            ple_embed_dim=16,
            split_ngram_parts=4,
            make_ngram_vocab_size_divisible_by=4,
            eos_token_id=2,
        ),
        vision_config=dict(
            depth=1, hidden_size=32, out_hidden_size=32, num_heads=2, intermediate_size=64, num_position_embeddings=16
        ),
    )
    cls = Qwen4MoeForConditionalGeneration
    config._attn_implementation = "sdpa"
    original = cls._from_config(deepcopy(config), dtype=torch.bfloat16)
    weights = original.state_dict()
    name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    table = weights.pop(name)
    if direct:
        weights[name] = table
    else:
        for i, part in enumerate(table.chunk(4)):
            weights[f"{name.removesuffix('.weight')}.shard_{i}.weight"] = part
    save_file(weights, tmp_path / "model.safetensors")
    original.generation_config.save_pretrained(tmp_path)
    reference = cls.from_pretrained(str(tmp_path), config=deepcopy(config), dtype=torch.float32)
    with torch.device("meta"):
        model = cls._from_config(deepcopy(config), dtype=torch.float32)
    ple = _load_helper()
    from transformers import core_model_loading

    convert = core_model_loading.Concatenate.convert

    def no_ple_concat(self, *args, **kwargs):
        if "ngram_embedding" in str(kwargs.get("full_layer_name", "")):
            raise AssertionError("HF concatenated a deferred vocabulary")
        return convert(self, *args, **kwargs)

    with patch.object(core_model_loading.Concatenate, "convert", no_ple_concat):
        ple.load_regular_hf_weights(model, tmp_path, torch.float32)
    assert model.get_parameter(name).is_meta
    torch.testing.assert_close(reference.get_parameter(name), table.float())
    for key, value in list(model.named_parameters()) + list(model.named_buffers()):
        if key != name:
            torch.testing.assert_close(value, reference.get_parameter_or_buffer(key), rtol=0, atol=0, msg=key)
