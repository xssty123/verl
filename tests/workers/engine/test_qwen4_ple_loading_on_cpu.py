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

"""Qwen4 checkpoint layout and the verl / Turbo VP boundary."""

import json
from datetime import timedelta
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file
from torch import nn
from torch.distributed.checkpoint.state_dict import StateDictOptions
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

from verl.workers.engine.fsdp import qwen4_ple as ple
from verl.workers.engine.fsdp import transformer_impl
from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead
from verl.workers.engine.fsdp.utils import fsdp_utils

TABLES = [f"layers.{i}.ple.ple_embedding.ngram_embedding" for i in range(2)]


def _parts(prefix, table, count):
    return {f"{prefix}.shard_{i}.weight": part for i, part in enumerate(table.chunk(count))}


def test_indexed_parts_are_sorted_numerically(tmp_path):
    parts = _parts("table", torch.zeros(24, 3, dtype=torch.bfloat16), 12)
    index = {}
    for i in range(2):
        filename = f"model-{i}.safetensors"
        tensors = {k: parts[k] for k in sorted(parts)[i::2]}
        save_file(tensors, tmp_path / filename)
        index.update(dict.fromkeys(tensors, filename))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    layout = ple.checkpoint_parts(tmp_path, "table.weight", 24, 3, 12)
    assert layout.source == layout.rollout == tuple((key, 2 * i, 2) for i, key in enumerate(parts))


@pytest.mark.parametrize("parts", [0, None, -1, 5])
def test_bad_count(tmp_path, parts):
    with pytest.raises(ValueError, match="split_ngram_parts"):
        ple.checkpoint_parts(tmp_path, "table.weight", 7, 3, parts)


@pytest.mark.parametrize("layout", ["mixed", "missing", "misnumbered", "shape", "dtype"])
def test_invalid_checkpoint_headers(tmp_path, layout):
    table = torch.zeros(7, 3, dtype=torch.bfloat16)
    tensors = _parts("table", table, 3)
    if layout == "mixed":
        tensors["table.weight"] = table.clone()
    elif layout == "missing":
        tensors.pop("table.shard_1.weight")
    elif layout == "misnumbered":
        tensors["table.shard_01.weight"] = tensors.pop("table.shard_1.weight")
    else:
        tensors = {"table.weight": table[:-1] if layout == "shape" else table.long()}
    save_file(tensors, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="Mixed|Expected 3|Invalid Qwen4 PLE weight"):
        ple.checkpoint_parts(tmp_path, "table.weight", 7, 3, 3)


def _worker(rank, root):
    from fsdp_turbo import fsdp_turbo
    from fsdp_turbo.distributed import vocab_parallel as vp
    from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, VPPlanConfig

    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=(root / "init").as_uri(), timeout=timedelta(seconds=60)
    )
    try:
        mesh = init_device_mesh("cpu", (2,))

        class LocalTurbo(fsdp_turbo.FSDPTurbo):
            def __init__(self, config, model):
                nn.Module.__init__(self)
                self.model = vp.vocab_parallelize_modules(model, mesh, VPPlanConfig(apply_modules=TABLES))

        engine = object.__new__(FSDPTurboEngineWithLMHead)
        config = SimpleNamespace(model_type="qwen4_moe", text_config=SimpleNamespace(split_ngram_parts=3))
        engine.model_config = SimpleNamespace(hf_config=config, local_path=str(root), lora={})
        engine.fsdp_turbo_config = FSDPTurboConfig()
        engine._is_lora = False
        engine._rollout_weight_quantizer = None
        source = torch.arange(21).reshape(7, 3)
        for ref in (False, True):
            dtype = torch.bfloat16 if ref else torch.float32
            model = nn.Module()
            model.config, model.layers = config, nn.ModuleList([nn.Module(), nn.Module()])
            model.ordinary = nn.Parameter(torch.tensor([5.0, 9.0]) if rank == 0 else torch.zeros(2))
            for layer in model.layers:
                table = nn.Embedding(7, 3, device="meta", dtype=dtype)
                layer.ple = nn.ModuleDict({"ple_embedding": nn.ModuleDict({"ngram_embedding": table})})
            engine.engine_config = SimpleNamespace(
                offload_policy=not ref, forward_only=ref, qwen4_ple_sharded_load=True
            )
            with (
                patch.object(fsdp_turbo, "FSDPTurbo", LocalTurbo),
                patch.object(fsdp_utils, "get_device_id", return_value="cpu"),
                patch.object(ple, "restore_ple_device", wraps=ple.restore_ple_device) as restore,
            ):
                engine.module = engine._build_fsdp_module(model)
                restore.assert_called_once_with(model)
            torch.testing.assert_close(model.ordinary, torch.tensor([5.0, 9.0]))
            for i, prefix in enumerate(TABLES):
                local = model.get_submodule(prefix).weight.to_local()
                torch.testing.assert_close(local, (source + i).to(dtype).chunk(2)[rank])
            if not ref:
                _check_exports(engine, source)

        # Stop all ranks before entering the first or the next table on local failure.
        options = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, cpu_offload=True)
        full = model.state_dict(keep_vars=True) if not rank else {}
        load = partial(ple.load_state_dict_with_sharded_ple, model, full_state=full, options=options, expected_parts=3)
        with patch.object(vp, "load_vocab_weight_") as read, pytest.raises(ValueError, match="preparation"):
            load(model_dir=root if rank else root / "absent")
        read.assert_not_called()
        with pytest.raises(ValueError, match="State dict mismatch"):
            load(model_dir=root, full_state={})
        tables = TABLES if rank else TABLES[::-1]
        with pytest.raises(ValueError, match="PLE tables differ"), ple._check_ranks("order", tables=tables):
            pass

        # Fail a payload read after header validation on one rank.
        load_weight = vp.load_vocab_weight_

        def load_table(weight, parts, reader, **kwargs):
            if rank == 0:
                reader = Mock(side_effect=OSError("read failed"))
            return load_weight(weight, parts, reader, **kwargs)

        with patch.object(vp, "load_vocab_weight_", side_effect=load_table) as read:
            with pytest.raises(ValueError, match="read failed"):
                load(model_dir=root)
        assert read.call_count == 1
    finally:
        dist.destroy_process_group()


def _check_exports(engine, source):
    # VP split 4+3 crosses the middle of the HF split 3+3+1.
    with (
        patch.object(DTensor, "full_tensor", side_effect=AssertionError("unexpected full gather")),
        patch.object(transformer_impl, "get_device_id", return_value="cpu"),
        patch.object(transformer_impl, "log_gpu_memory_usage"),
        torch.no_grad(),
    ):
        for prefix in TABLES:
            engine.module.get_submodule(prefix).weight.to_local().add_(1)
        for getter in (engine.get_per_tensor_param, engine._get_hf_export_per_tensor_param):
            stream, _ = getter()
            actual = dict(stream)
            for i, prefix in enumerate(TABLES):
                for key, part in _parts(prefix, (source + i + 1).bfloat16(), 3).items():
                    torch.testing.assert_close(actual[key], part)


def test_ple_streaming_distributed(tmp_path):
    vp = pytest.importorskip("fsdp_turbo.distributed.vocab_parallel")
    if not hasattr(vp, "load_vocab_weight_") or not hasattr(vp, "iter_vocab_weight_parts"):
        pytest.skip("Requires FSDPTurbo VP loading and export")
    table = torch.arange(21, dtype=torch.bfloat16).reshape(7, 3)
    tensors = {TABLES[0] + ".weight": table, **_parts(TABLES[1], table + 1, 3)}
    save_file(tensors, tmp_path / "model.safetensors")
    mp.spawn(_worker, args=(tmp_path,), nprocs=2, join=True)


@pytest.mark.parametrize("direct", [False, True])
def test_hf_load_defers_only_ple(tmp_path, direct):
    from copy import deepcopy

    pytest.importorskip("transformers.models.qwen4_moe")
    cls = pytest.importorskip("fsdp_turbo.models.qwen.qwen4_moe").Qwen4MoeForConditionalGeneration
    from transformers import core_model_loading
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
    config._attn_implementation = "sdpa"
    original = cls._from_config(deepcopy(config), dtype=torch.bfloat16)
    weights = original.state_dict()
    name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    table = weights[name]
    if not direct:
        del weights[name]
        weights.update(_parts(name.removesuffix(".weight"), table, 4))
    save_file(weights, tmp_path / "model.safetensors")
    original.generation_config.save_pretrained(tmp_path)
    reference = cls.from_pretrained(str(tmp_path), config=deepcopy(config), dtype=torch.float32)
    with torch.device("meta"):
        model = cls._from_config(deepcopy(config), dtype=torch.float32)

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
