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
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.fsdp import fsdp_turbo_impl as backend
from verl.workers.rollout.qwen4_r3 import supports_qwen4_r3_build, validate_qwen4_routes


@pytest.mark.parametrize(
    "release,model,router,aux,ok",
    [
        ("0.1.dev7", "qwen4_moe", True, True, True),
        ("0.21.0", "qwen4_moe", True, True, False),
        ("0.1.dev7", "other", True, True, False),
        ("0.1.dev7", "qwen4_moe", True, False, False),
        ("0.1.dev7", "qwen4_moe", False, True, False),
    ],
)
def test_source_capabilities(release, model, router, aux, ok):
    from packaging.version import Version

    fields = {"enable_return_routed_experts": router, "aux_output_config": aux}
    cls = SimpleNamespace(__dataclass_fields__={k: None for k, enabled in fields.items() if enabled})
    assert supports_qwen4_r3_build(Version(release), SimpleNamespace(model_type=model), cls) is ok


def test_active_routing_rows():
    config = SimpleNamespace(num_hidden_layers=40, num_experts_per_tok=8, num_experts=256)
    routes = np.tile(np.arange(248, 256, dtype=np.uint8), (5, 40, 1))
    prompt = [11, 12, 13]
    validate_qwen4_routes(routes, config, prompt, 3)
    for bad in (None, routes[1:], routes[:, :-1], routes.astype(float), routes.astype(int) + 1, np.zeros_like(routes)):
        with pytest.raises(ValueError):
            validate_qwen4_routes(bad, config, prompt, 3)


def test_fp32_head_reuses_weight_and_supports_chunk_loss():
    original = nn.Linear(4, 6, bias=False, dtype=torch.bfloat16)
    head = backend._Float32LMHead(4, 6, bias=False, device="meta")
    head.weight = original.weight
    x = torch.randn(3, 4, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = head(x)
    torch.testing.assert_close(logits, nn.functional.linear(x.float(), original.weight.float()))
    logits.sum().backward()
    assert original.weight.grad is not None
    assert head(x, lambda h, w, b, y: w, None) is original.weight


def test_qwen4_vl_processor_inputs():
    from verl.utils.tokenizer import build_multimodal_processor_inputs
    from verl.workers.rollout.utils import dedup_image_tokens

    class Qwen4VLProcessor(SimpleNamespace):
        def __call__(self, **kwargs):
            return kwargs

    processor = Qwen4VLProcessor(image_token_id=248056, video_token_id=248057)
    for count in (1, 72, 256):
        actor = [12, 13] + [248056] * count + [14, 24]
        request = dedup_image_tokens(actor, processor)
        assert request == [12, 13, 248056, 14, 24]

    assert build_multimodal_processor_inputs(processor, input_ids=request)["input_ids"] == request
    assert build_multimodal_processor_inputs(processor, text=["legacy"])["text"] == ["legacy"]


def test_fp32_rollout_dtype_and_mask():
    from verl.workers.rollout.vllm.patch.model_patch import monkey_patch_compute_logits

    model = SimpleNamespace(compute_logits=lambda x: x.clone())
    monkey_patch_compute_logits(model, 4, [1], check_fp32=True)
    with pytest.raises(RuntimeError, match="FP32"):
        model.compute_logits(torch.ones(2, 6, dtype=torch.bfloat16))
    result = model.compute_logits(torch.ones(2, 6))
    assert torch.isneginf(result[:, [1, 4, 5]]).all() and (result[:, [0, 2, 3]] == 1).all()


@pytest.mark.parametrize("target,n,tp", [("a3", 16, 8), ("a5", 8, 4)])
def test_launcher(target, n, tp, monkeypatch):
    from hydra import compose, initialize_config_dir

    from verl.utils.misc.config import omega_conf_to_dataclass

    root = Path(__file__).resolve().parents[3]
    for key in ("NDEVICES_PER_NODE", "GEN_TP", "GEN_PP", "EP_SIZE", "VP_SIZE", "FSDP_SIZE", "NNODES"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TRUST_REMOTE_CODE", str(target == "a3"))
    cmd = ["bash", "grpo_trainer/run_qwen4_35b_fsdp_turbo.sh", target, "--dry-run"]
    args = subprocess.check_output(cmd, cwd=root / "examples/ascend_extras", text=True).splitlines()
    with initialize_config_dir(config_dir=str(root / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=args).actor_rollout_ref
    assert cfg.model.trust_remote_code == (target == "a3")
    assert cfg.rollout.enable_rollout_routing_replay and cfg.rollout.tensor_model_parallel_size == tp
    assert cfg.model.override_config.head_dtype == cfg.rollout.engine_kwargs.vllm.hf_overrides.head_dtype == "float32"
    for worker, mode in [(cfg.actor, "R3"), (cfg.ref, "disabled")]:
        fsdp = omega_conf_to_dataclass(worker.fsdp_config)
        assert worker.strategy == "fsdp_turbo" and fsdp.qwen4_ple_sharded_load
        assert fsdp.router_replay.mode == mode
        assert fsdp.turbo_config["distributed"]["vocab_parallel_size"] == n
    plan = cfg.actor.fsdp_config.turbo_config.rl_accelerate.router_replay_plan
    assert "mode" not in plan and "rl_accelerate" not in cfg.ref.fsdp_config.turbo_config
    assert plan.num_experts == 256 and plan.apply_modules == ["model.language_model.layers.{*}.mlp.gate"]


def test_qwen4_native_replay(monkeypatch):
    from tensordict import TensorDict

    turbo = pytest.importorskip("fsdp_turbo.fsdp_turbo")
    pytest.importorskip("fsdp_turbo.rl_accelerate.router_replay")
    pytest.importorskip("transformers.models.qwen4_moe")
    from fsdp_turbo.models.qwen.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextTopKRouter

    text = SimpleNamespace(
        num_experts=4, num_experts_per_tok=2, num_hidden_layers=2, hidden_size=2, norm_topk_prob=True
    )
    config = SimpleNamespace(model_type="qwen4_moe", head_dtype="float32", text_config=text)
    state = SimpleNamespace(get_cp_group_size=lambda: 1)

    class LocalTurbo(turbo.FSDPTurbo):
        def __init__(self, cfg, model):
            nn.Module.__init__(self)
            self.config, self.model, self.parallel_state = cfg, model, state
            self.apply_router_replay_modules()

    class Model(nn.Module):
        def forward(self, input_ids, **kwargs):
            hidden = torch.ones(input_ids.numel(), text.hidden_size)
            return torch.stack([layer.mlp.gate(hidden)[2] for layer in self.model.language_model.layers], dim=1)

    monkeypatch.setattr(turbo, "FSDPTurbo", LocalTurbo)
    monkeypatch.setattr("fsdp_turbo.utils.device.set_accelerator_compatible", lambda: None)
    monkeypatch.setattr("fsdp_turbo.distributed.parallel_state.init_parallel_state", lambda cfg: None)
    monkeypatch.setattr("fsdp_turbo.distributed.parallel_state.get_parallel_state", lambda: state)
    monkeypatch.setattr(backend, "fsdp2_load_full_state_dict", lambda *args: None)
    engine = object.__new__(backend.FSDPTurboEngineWithLMHead)
    plan = {"apply_modules": ["model.language_model.layers.{*}.mlp.gate"], "num_experts": 4}
    engine.engine_config = SimpleNamespace(
        turbo_config={"rl_accelerate": {"router_replay_plan": plan}},
        router_replay={"mode": "R3"},
        offload_policy=False,
        forward_only=False,
    )
    engine.model_config = SimpleNamespace(hf_config=config, use_fused_kernels=False, use_remove_padding=True)
    engine.use_ulysses_sp, engine.pad_to_length, engine.rank = False, False, 0
    engine._init_turbo_config()
    model = Model()
    model.config, model.lm_head = config, nn.Linear(2, 4, bias=False)
    layers = nn.ModuleList(
        nn.ModuleDict({"mlp": nn.ModuleDict({"gate": Qwen4MoeTextTopKRouter(text)})}) for _ in range(2)
    )
    model.model = nn.ModuleDict({"language_model": nn.ModuleDict({"layers": layers})})
    with patch.object(layers[1].mlp, "gate", layers[0].mlp.gate), pytest.raises(ValueError, match="distinct gate"):
        engine._build_fsdp_module(model)
    with patch.object(text, "num_experts_per_tok", 1), pytest.raises(ValueError, match="top_k"):
        engine._build_fsdp_module(model)
    weight = model.lm_head.weight
    engine.module = engine._build_fsdp_module(model)
    assert model.lm_head.weight is weight and engine._turbo.model is model

    ids = torch.nested.as_nested_tensor([torch.arange(2)], layout=torch.jagged)
    routes = torch.tensor([[[[0, 1], [1, 2]], [[2, 3], [3, 0]]]])
    batch = TensorDict(dict(input_ids=ids, position_ids=ids, routed_experts=routes), batch_size=[1])
    tu.assign_non_tensor(batch, temperature=1.0, enable_routing_replay=True)
    for bad, error in ((routes.float(), "integer"), (routes[..., :1], "top-k")):
        with pytest.raises(ValueError, match=error):
            engine.prepare_model_inputs(batch.clone(False).set("routed_experts", bad))
    inputs, args = engine.prepare_model_inputs(batch)
    output = SimpleNamespace(logits=torch.ones(1))
    with pytest.raises(RuntimeError, match="replayed 0"):
        engine.prepare_model_outputs(output, args.copy(), batch, None)
    torch.testing.assert_close(model(**inputs), routes[0])
    with patch.object(backend.FSDPEngineWithLMHead, "prepare_model_outputs", return_value=None):
        engine.prepare_model_outputs(output, args, batch, None)
    with patch.object(backend.FSDPEngineWithLMHead, "forward_backward_batch", side_effect=RuntimeError("interrupted")):
        with pytest.raises(RuntimeError, match="interrupted"):
            engine.forward_backward_batch(batch, None)
    assert not engine._turbo.router_replay_controller.is_active
