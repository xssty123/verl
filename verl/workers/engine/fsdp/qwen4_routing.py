# SPDX-License-Identifier: Apache-2.0
"""Replay rollout expert IDs in the Qwen4 FSDP-Turbo actor."""

import torch

from verl.workers.engine.veomni.utils.router_replay import VeOmniRouterReplay


class Qwen4Routing(VeOmniRouterReplay):
    """Keep routing weights differentiable, including during recomputation."""

    def __init__(self, model):
        super().__init__()
        layers = model.model.language_model.layers
        self.layer_count = len(layers)
        self.top_k = model.config.text_config.num_experts_per_tok
        if self.top_k < 2:
            raise ValueError("R3 requires top_k >= 2 to distinguish uncaptured padding rows")
        for layer in layers:
            layer.mlp.gate.register_forward_hook(self._select)

    def prepare(self, micro_batch, pad_size):
        routes = micro_batch.get("routed_experts")
        if routes is None:
            raise RuntimeError("Missing rollout routes. Enable rollout.enable_rollout_routing_replay.")
        indices = routes.values() if routes.is_nested else routes
        expected = (micro_batch["input_ids"].values().numel(), self.layer_count, self.top_k)
        if indices.shape != expected:
            raise ValueError(f"Qwen4 R3 expected {expected}, got {tuple(indices.shape)}")
        if pad_size:
            indices = torch.nn.functional.pad(indices, (0, 0, 0, 0, 0, pad_size))
        self.begin_microbatch(targets=list(indices.long().unbind(dim=1)))

    def _select(self, gate, inputs, output):
        logits, weights, native_ids = output
        ids = self.on_router_forward(gate, logits, native_ids)
        if gate.norm_topk_prob:
            # A replayed subset can have zero mass after full-distribution rounding.
            selected = torch.softmax(logits.gather(-1, ids), dim=-1, dtype=torch.float32)
        else:
            selected = torch.softmax(logits, dim=-1, dtype=torch.float32).gather(-1, ids)
        return logits, selected.to(weights.dtype), ids
