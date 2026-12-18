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
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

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

    fields = {}
    if router:
        fields["enable_return_routed_experts"] = None
    if aux:
        fields["aux_output_config"] = None
    cls = SimpleNamespace(__dataclass_fields__=fields)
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
    from verl.workers.engine.fsdp.fsdp_turbo_impl import _Float32LMHead

    original = nn.Linear(4, 6, bias=False, dtype=torch.bfloat16)
    head = _Float32LMHead(4, 6, bias=False, device="meta")
    head.weight = original.weight
    x = torch.randn(3, 4, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = head(x)
    torch.testing.assert_close(logits, nn.functional.linear(x.float(), original.weight.float()))
    logits.sum().backward()
    assert original.weight.grad is not None
    assert head(x, lambda h, w, b, y: w, None) is original.weight


def test_qwen4_vl_expanded_prompt_roundtrip():
    from verl.workers.rollout.utils import dedup_image_tokens

    class Qwen4VLProcessor(SimpleNamespace):
        pass

    processor = Qwen4VLProcessor(image_token_id=248056, video_token_id=248057)
    for count in (1, 72, 256):
        actor = [12, 13] + [248056] * count + [14, 24]
        request = dedup_image_tokens(actor, processor)
        assert request == [12, 13, 248056, 14, 24]
        assert request[:2] + [248056] * count + request[3:] == actor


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
    import subprocess
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    from verl.utils.misc.config import omega_conf_to_dataclass

    for name in ("NDEVICES_PER_NODE", "GEN_TP", "EP_SIZE", "VP_SIZE", "FSDP_SIZE", "NNODES", "PROFILE_STEP"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("TRUST_REMOTE_CODE", raising=False)
    root = Path(__file__).resolve().parents[3]
    script = root / "examples/ascend_extras/grpo_trainer/run_qwen4_35b_fsdp_turbo.sh"
    args = subprocess.check_output(["bash", str(script), target, "--dry-run"], text=True).splitlines()
    with initialize_config_dir(config_dir=str(root / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=args)
        ar = cfg.actor_rollout_ref
        fsdp = omega_conf_to_dataclass(ar.actor.fsdp_config)
        assert ar.actor.strategy == "fsdp_turbo" and fsdp.router_replay.mode == "R3"
        assert omega_conf_to_dataclass(ar.ref.fsdp_config).router_replay.mode == "disabled"
        assert ar.rollout.enable_rollout_routing_replay and ar.rollout.enable_prefix_caching
        assert ar.rollout.tensor_model_parallel_size == tp
        assert ar.model.override_config.head_dtype == ar.rollout.engine_kwargs.vllm.hf_overrides.head_dtype == "float32"
        assert not ar.actor.use_kl_loss and not ar.model.use_fused_kernels and not fsdp.use_torch_compile
        assert ar.model.trust_remote_code is False
        assert fsdp.qwen4_ple_sharded_load
        dist = ar.actor.fsdp_config.turbo_config.distributed
        assert dist.fsdp_plan.output_dtype is None
        assert (
            cfg.trainer.n_gpus_per_node
            == dist.fully_shard_parallel_size
            == dist.expert_parallel_size
            == dist.vocab_parallel_size
            == n
        )
        assert "router_replay_plan" not in dist
        plan = fsdp.turbo_config["rl_accelerate"]["router_replay_plan"]
        assert plan == {"apply_modules": ["model.language_model.layers.{*}.mlp.gate"], "num_experts": 256}
        assert "rl_accelerate" not in ar.ref.fsdp_config.turbo_config


def test_relative_launcher_profile_and_trust(monkeypatch):
    import subprocess
    from pathlib import Path

    cwd = Path(__file__).resolve().parents[3] / "examples/ascend_extras"
    script = "grpo_trainer/run_qwen4_35b_fsdp_turbo.sh"
    monkeypatch.setenv("PROFILE_STEP", "5")
    monkeypatch.setenv("TRUST_REMOTE_CODE", "True")
    monkeypatch.delenv("PROFILE_DIR", raising=False)

    def dry_run(*overrides):
        args = subprocess.check_output(["bash", script, "a3", "--dry-run", *overrides], cwd=cwd, text=True)
        assert "actor_rollout_ref.model.trust_remote_code=True" in args.splitlines()
        return dict(arg.split("=", 1) for arg in args.splitlines())["global_profiler.save_path"]

    assert Path(dry_run()).parent == cwd / "grpo_trainer/profiles"
    monkeypatch.setenv("PROFILE_DIR", "/tmp/env-profile")
    assert dry_run() == "/tmp/env-profile"
    assert dry_run("global_profiler.save_path=/tmp/cli-profile") == "/tmp/cli-profile"


def test_qwen4_processor_receives_ids_without_decode():
    from verl.utils.tokenizer import build_multimodal_processor_inputs

    ids = [101, 2, 102]
    result = build_multimodal_processor_inputs(lambda **kw: kw, input_ids=ids, images=["sample"])
    assert result["input_ids"] == ids and "text" not in result
    legacy = build_multimodal_processor_inputs(lambda **kw: kw, text=["abc"])
    assert legacy["text"] == ["abc"] and "input_ids" not in legacy


@pytest.fixture
def qwen4_engine(monkeypatch):
    """Run actual Turbo replay without creating a process group or sharding model weights."""
    from tensordict import TensorDict

    from verl.utils.tensor import tensordict_utils as tu
    from verl.workers.engine.fsdp import fsdp_turbo_impl as backend

    turbo = pytest.importorskip("fsdp_turbo.fsdp_turbo")
    parallel = pytest.importorskip("fsdp_turbo.distributed.parallel_state")
    device = pytest.importorskip("fsdp_turbo.utils.device")
    pytest.importorskip("transformers.models.qwen4_moe")
    from fsdp_turbo.models.qwen.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextTopKRouter

    state = SimpleNamespace(get_cp_group_size=lambda: 1)
    monkeypatch.setattr(device, "set_accelerator_compatible", lambda: None)
    monkeypatch.setattr(parallel, "init_parallel_state", lambda config: None)
    monkeypatch.setattr(parallel, "get_parallel_state", lambda: state)
    monkeypatch.setattr(backend, "fsdp2_load_full_state_dict", lambda *args: None)

    class LocalTurbo(turbo.FSDPTurbo):
        def __init__(self, config, model):
            nn.Module.__init__(self)
            self.config, self.model, self.parallel_state = config, model, state
            self.router_replay_controller = self.swap_manager = None
            self.apply_router_replay_modules()

    monkeypatch.setattr(turbo, "FSDPTurbo", LocalTurbo)
    text = SimpleNamespace(
        num_experts=256, num_experts_per_tok=8, num_hidden_layers=40, hidden_size=2, norm_topk_prob=True
    )

    class Gates(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList(nn.Module() for _ in range(text.num_hidden_layers))
            for layer in self.model.language_model.layers:
                layer.mlp = nn.Module()
                layer.mlp.gate = Qwen4MoeTextTopKRouter(text)
            self.lm_head = nn.Linear(2, 4, bias=False, dtype=torch.bfloat16)

        def forward(self, input_ids, **kwargs):
            assert "routed_experts" not in kwargs
            hidden = torch.ones(input_ids.numel(), text.hidden_size)
            return [layer.mlp.gate(hidden)[2] for layer in self.model.language_model.layers]

    engine = object.__new__(backend.FSDPTurboEngineWithLMHead)
    plan = {"apply_modules": ["model.language_model.layers.{*}.mlp.gate"], "num_experts": 256}
    engine.engine_config = SimpleNamespace(
        turbo_config={"rl_accelerate": {"router_replay_plan": plan}},
        offload_policy=False,
        forward_only=False,
        router_replay={"mode": "R3"},
    )
    hf = SimpleNamespace(model_type="qwen4_moe", head_dtype="float32", text_config=text)
    engine.model_config = SimpleNamespace(hf_config=hf, use_fused_kernels=False, use_remove_padding=True)
    engine.use_ulysses_sp = False
    engine.ulysses_sequence_parallel_size = 1
    engine.pad_to_length = True
    engine.pad_to_length_bucket = 4
    engine.mode = "train"
    engine.rank = 0
    engine._init_turbo_config()
    model = Gates()
    weight = model.lm_head.weight
    engine.module = engine._build_fsdp_module(model)
    assert model.lm_head.weight is weight
    assert engine.fsdp_turbo_config.distributed.fsdp_plan.output_dtype is None
    assert engine._turbo.model is model

    def nested(rows):
        return torch.nested.as_nested_tensor(rows, layout=torch.jagged)

    ids = nested([torch.arange(2), torch.arange(1)])
    rows = torch.arange(40 * 8).reshape(40, 8).remainder(256).to(torch.uint8)
    routes = nested([torch.stack([rows, torch.zeros_like(rows)]), rows.flip(0).unsqueeze(0)])
    data = TensorDict({"input_ids": ids, "position_ids": ids, "routed_experts": routes}, batch_size=[2])
    tu.assign_non_tensor(data, use_remove_padding=True, temperature=1.0, enable_routing_replay=True)
    return engine, data


def test_qwen4_packed_turbo_replay(qwen4_engine, monkeypatch):
    from verl.utils.tensor import tensordict_utils as tu
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    engine, data = qwen4_engine
    monkeypatch.setattr(FSDPEngineWithLMHead, "prepare_model_outputs", lambda *args: None)
    control = engine._turbo.router_replay_controller
    assert control.num_moe_layers == 40
    native = torch.stack(engine.module(torch.arange(4)), dim=1)
    output = SimpleNamespace(logits=torch.ones(1))
    for grad in (False, True):
        with torch.set_grad_enabled(grad):
            inputs, args = engine.prepare_model_inputs(data)
            assert inputs["routed_experts"].shape == (1, 4, 40, 8)
            assert (inputs["routed_experts"][0, -1] == -1).all()
            chosen = torch.stack(engine.module(**inputs), dim=1)
            expected = data["routed_experts"].values().long()
            torch.testing.assert_close(chosen[[0, 2]], expected[[0, 2]])
            torch.testing.assert_close(chosen[[1, 3]], native[[1, 3]])
            engine.prepare_model_outputs(output, args, data, None)
    assert control.resolve_count == 80
    assert engine._logged_phases == {"old_log_prob", "update_actor"}
    tu.assign_non_tensor(data, enable_routing_replay=False)
    inputs, _ = engine.prepare_model_inputs(data)
    assert "routed_experts" not in inputs
    torch.testing.assert_close(torch.stack(engine.module(**inputs), dim=1), native)
    assert not control.is_active


def test_qwen4_replay_rejects_bad_input_and_missed_gates(qwen4_engine):
    engine, data = qwen4_engine
    _, args = engine.prepare_model_inputs(data)
    with pytest.raises(RuntimeError, match="replayed 0 of 40"):
        engine.prepare_model_outputs(SimpleNamespace(logits=torch.ones(1)), args, data, None)
    routes = data.pop("routed_experts")
    with pytest.raises(ValueError, match="requires routed_experts"):
        engine.prepare_model_inputs(data)
    data["routed_experts"] = routes.float()
    with pytest.raises(ValueError, match="integer"):
        engine.prepare_model_inputs(data)
    data["routed_experts"] = torch.nested.as_nested_tensor(
        [torch.zeros(n, 40, 8, dtype=torch.int32) for n in (1, 2)], layout=torch.jagged
    )
    with pytest.raises(ValueError, match="absolute input token"):
        engine.prepare_model_inputs(data)
    data["routed_experts"] = torch.nested.as_nested_tensor(
        [torch.zeros(n, 39, 8, dtype=torch.int32) for n in (2, 1)], layout=torch.jagged
    )
    with pytest.raises(ValueError, match="layer count or top-k"):
        engine.prepare_model_inputs(data)
    data["routed_experts"] = routes
    data.pop("enable_routing_replay")
    with pytest.raises(RuntimeError, match="Missing enable_routing_replay"):
        engine.prepare_model_inputs(data)


def test_qwen4_clears_turbo_routes_on_failure(qwen4_engine, monkeypatch):
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    engine, data = qwen4_engine
    control = engine._turbo.router_replay_controller

    def fail(self, data, loss_function, forward_only):
        inputs, _ = self.prepare_model_inputs(data)
        self.module(**inputs)
        assert control.is_active
        raise RuntimeError("test failure")

    monkeypatch.setattr(FSDPEngineWithLMHead, "forward_backward_batch", fail)
    with pytest.raises(RuntimeError, match="test failure"):
        engine.forward_backward_batch(data, None)
    assert not control.is_active


def test_qwen4_replay_preserves_streamed_ple_export(qwen4_engine, tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from verl.workers.engine.fsdp import transformer_impl

    engine, _ = qwen4_engine
    engine._rollout_weight_quantizer = None
    engine._uses_fsdp2_cpu_offload_policy = True
    engine._is_offload_param = False
    engine.model_config.lora = {}
    engine.model_config.local_path = str(tmp_path)
    engine.model_config.hf_config.text_config.split_ngram_parts = 3
    monkeypatch.setattr(transformer_impl, "get_device_id", lambda: "cpu")
    monkeypatch.setattr(transformer_impl, "log_gpu_memory_usage", lambda *args, **kwargs: None)
    layer = engine.module.model.language_model.layers[1]
    layer.ple = nn.Module()
    layer.ple.ple_embedding = nn.Module()
    table = layer.ple.ple_embedding.ngram_embedding = nn.Embedding(7, 2)
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    parts = {f"{prefix}.shard_{i}.weight": torch.zeros(n, 2, dtype=torch.bfloat16) for i, n in enumerate((3, 3, 1))}
    save_file(parts, tmp_path / "model.safetensors")
    for step in (0, 1):
        with torch.no_grad():
            table.weight.copy_(torch.arange(14).view(7, 2) + step)
        weights, _ = engine.get_per_tensor_param()
        received = [(name, tensor) for name, tensor in weights if name.startswith(prefix)]
        assert [name for name, _ in received] == list(parts)
        torch.testing.assert_close(torch.cat([part for _, part in received]), table.weight.bfloat16())
