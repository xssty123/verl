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
from torch.utils.checkpoint import checkpoint

from verl.workers.engine.fsdp.qwen4_routing import Qwen4Routing
from verl.workers.rollout.qwen4_r3 import supports_qwen4_r3_build, validate_qwen4_routes


def test_dev_version_is_scoped():
    hf_config = SimpleNamespace(model_type="qwen4_moe")
    assert not supports_qwen4_r3_build("0.1.dev26178+gabcdef", hf_config, object)
    hf_config.model_type = "other"
    assert not supports_qwen4_r3_build("0.1.dev26177+g65ada0c40", hf_config, object)


def test_active_routing_rows():
    config = SimpleNamespace(num_hidden_layers=40, num_experts_per_tok=8, num_experts=256)
    routes = np.tile(np.arange(248, 256, dtype=np.uint8), (5, 40, 1))
    prompt = [11, 12, 13]
    validate_qwen4_routes(routes, config, prompt, 3)
    for bad in (None, routes[1:], routes[:, :-1], routes.astype(float), routes.astype(int) + 1, np.zeros_like(routes)):
        with pytest.raises(ValueError):
            validate_qwen4_routes(bad, config, prompt, 3)


class Gate(nn.Module):
    norm_topk_prob = True

    def forward(self, logits):
        probs = logits.float().softmax(-1)
        weights, ids = probs.topk(2)
        return logits, weights.to(logits.dtype), ids


def router(gates):
    layers = [SimpleNamespace(mlp=SimpleNamespace(gate=g)) for g in gates]
    model = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)),
        config=SimpleNamespace(text_config=SimpleNamespace(num_experts_per_tok=2)),
    )
    return Qwen4Routing(model)


@pytest.mark.parametrize("normalize", [True, False])
def test_replay_and_reverse_order_recompute(normalize):
    gates = [Gate(), Gate()]
    ctl = router(gates)
    ctl.begin_replay()
    for first in (2, 1):
        ids = torch.nested.nested_tensor([torch.arange(1)], layout=torch.jagged)
        targets = torch.tensor([[[first, 3], [1, 2]]], dtype=torch.int16)
        ctl.prepare({"input_ids": ids, "routed_experts": targets}, pad_size=1)
        x = torch.tensor([[200.0, 2, 1, 0], [1.0, 2, 3, 4]], requires_grad=True)
        actual, expected = [], []
        for i, gate in enumerate(gates):
            gate.norm_topk_prob = normalize
            _, weights, chosen = checkpoint(gate, x, use_reentrant=True)
            want = torch.cat([targets[:, i].long(), torch.tensor([[3, 2]])])
            assert torch.equal(chosen, want)
            ref = x.gather(-1, want).softmax(-1) if normalize else x.softmax(-1).gather(-1, want)
            torch.testing.assert_close(weights, ref)
            actual.append(weights[:, 0].sum())
            expected.append(ref[:, 0].sum())
        assert ctl.num_fired == ctl.num_targets == len(gates)
        (want_grad,) = torch.autograd.grad(sum(expected), x)
        sum(actual).backward()
        torch.testing.assert_close(x.grad, want_grad)
    ctl.clear()


def test_reject_missing_or_wrong_routes():
    ctl = router([Gate()])
    ctl.begin_replay()
    with pytest.raises(RuntimeError, match="Missing rollout routes"):
        ctl.prepare({}, pad_size=0)
    ids = torch.nested.nested_tensor([torch.arange(1)], layout=torch.jagged)
    with pytest.raises(ValueError, match="expected"):
        ctl.prepare({"input_ids": ids, "routed_experts": torch.zeros(2, 1, 2)}, 0)
    ctl.clear()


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


def test_qwen4_dtype_guards_and_rollout_mask():
    from verl.workers.config.model import qwen4_head_dtype
    from verl.workers.rollout.vllm.patch.model_patch import monkey_patch_compute_logits

    cfg = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen4_moe", head_dtype="float32"),
        override_config={"head_dtype": "float32"},
        use_fused_kernels=True,
    )
    with pytest.raises(ValueError, match="use_fused_kernels"):
        qwen4_head_dtype(cfg)
    cfg.use_fused_kernels = False
    assert qwen4_head_dtype(cfg) is torch.float32
    model = SimpleNamespace(compute_logits=lambda x: x.clone())
    monkey_patch_compute_logits(model, 4, [1], expected_head_dtype=qwen4_head_dtype(cfg))
    with pytest.raises(RuntimeError, match="rollout logits"):
        model.compute_logits(torch.ones(2, 6, dtype=torch.bfloat16))
    out = model.compute_logits(torch.ones(2, 6))
    assert torch.isneginf(out[:, [1, 4, 5]]).all() and (out[:, [0, 2, 3]] == 1).all()
    cfg.override_config.clear()
    assert qwen4_head_dtype(cfg) is None


@pytest.mark.parametrize("mode", ["capture", "replay"])
def test_lm_head_comparison_flags(mode):
    import subprocess
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[3]
    script = root / "examples/ascend_extras/grpo_trainer/run_qwen4_r3.sh"

    def flags(*options):
        return subprocess.check_output(["bash", str(script), mode, *options, "--dry-run"], text=True).splitlines()

    default = flags()
    assert not any("head_dtype" in arg or "output_dtype" in arg or "use_fused_kernels" in arg for arg in default)
    controls = []
    for short, dtype in (("fp32", "float32"), ("bf16", "bfloat16")):
        args = flags(f"--lm-head={short}")
        assert all(arg in args for arg in default)
        assert not any("router_replay_plan" in arg for arg in args)
        controls.append([arg.replace(dtype, "DTYPE") for arg in args])
        with initialize_config_dir(config_dir=str(root / "verl/trainer/config"), version_base=None):
            cfg = compose(
                config_name="ppo_trainer",
                overrides=["actor_rollout_ref.actor.strategy=fsdp_turbo", "actor_rollout_ref.rollout.name=vllm", *args],
            ).actor_rollout_ref
        assert cfg.model.override_config.head_dtype == cfg.rollout.engine_kwargs.vllm.hf_overrides.head_dtype == dtype
        assert not cfg.model.use_fused_kernels and not cfg.actor.fsdp_config.use_torch_compile
        assert cfg.rollout.enable_rollout_routing_replay and cfg.rollout.enable_prefix_caching
        assert not cfg.actor.use_kl_loss
        assert (cfg.actor.fsdp_config.get("router_replay", {}).get("mode") == "R3") == (mode == "replay")
        text = cfg.model.override_config.text_config
        assert text.gdn_implementation == text.causal_conv1d_implementation == "ascendc"
        plan = cfg.actor.fsdp_config.turbo_config.distributed.fsdp_plan
        assert plan.output_dtype is None and plan.param_dtype == "bf16"
    assert controls[0] == controls[1]
