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
"""Checks for the pinned Qwen4 development build and single-turn MoE traces."""

import numpy as np


def supports_qwen4_r3_build(version, hf_config, engine_args_cls):
    """Allow only the pinned AuxOutput implementation below the normal version floor."""
    if (
        version not in ("0.1.dev26177+g65ada0c40", "0.1.dev1+g65ada0c40.d20261214")
        or getattr(hf_config, "model_type", None) != "qwen4_moe"
    ):
        return False
    from vllm.config.aux_output import AuxOutputConfig
    from vllm.distributed.aux_output_connector.connector import AuxOutputSchedulerConnector
    from vllm.outputs import CompletionOutput

    return (
        "enable_return_routed_experts" in engine_args_cls.__dataclass_fields__
        and AuxOutputConfig(enable_return_routed_experts=True).enabled
        and callable(AuxOutputSchedulerConnector.take_output)
        and "routed_experts" in CompletionOutput.__annotations__
    )


def validate_qwen4_routes(routes, text_config, prompt_ids, response_len):
    """Check the expanded VLM input positions before the agent loop pads the final token."""
    if prompt_ids is None or not isinstance(routes, np.ndarray) or routes.dtype.kind not in "iu":
        raise ValueError("Qwen4 R3 needs expanded prompt IDs and integer routed_experts from vLLM")
    expected = (len(prompt_ids) + response_len - 1, text_config.num_hidden_layers, text_config.num_experts_per_tok)
    if routes.shape != expected or not routes.size:
        raise ValueError(f"Qwen4 R3 expected {expected} routed_experts, received {routes.shape}")
    if routes.min() < 0 or routes.max() >= text_config.num_experts:
        raise ValueError("Qwen4 R3 expert IDs out of range")
    ordered = np.sort(routes, axis=-1)
    if np.any(ordered[..., 1:] == ordered[..., :-1]):
        raise ValueError("Qwen4 R3 received duplicate or unrecorded experts in active token rows")
