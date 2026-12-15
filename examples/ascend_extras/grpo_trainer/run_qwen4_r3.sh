#!/usr/bin/env bash
# Qwen4 Geo3K R3 | FSDPTurbo + vLLM-Ascend. The offline package installs a copy at the experiment root.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
usage() {
  echo "Usage: bash run.sh capture|replay [--lm-head=bf16|--lm-head=fp32] [--dry-run]" >&2
  exit 2
}
mode=${1:-}
args=(actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.rollout.enable_prefix_caching=True actor_rollout_ref.rollout.enable_rollout_routing_replay=True)
case "$mode" in
  capture) ;;
  replay)
    args+=(
      '+actor_rollout_ref.actor.fsdp_config.router_replay.mode=R3'
    ) ;;
  *) usage ;;
esac
shift
head_mode=
dry_run=0
for opt in "$@"; do
  case "$opt" in
    --lm-head=fp32|--lm-head=bf16)
      [[ -z "$head_mode" ]] || usage
      head_mode=${opt#*=} ;;
    --dry-run) dry_run=1 ;;
    *) usage ;;
  esac
done
if [[ -n "$head_mode" ]]; then
  dtype=bfloat16
  if [[ "$head_mode" == fp32 ]]; then dtype=float32; fi
  # Match the two controls and preserve the projection output across both FSDP wrappers.
  args+=(
    actor_rollout_ref.model.use_fused_kernels=False
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.output_dtype=null
    "+actor_rollout_ref.model.override_config.head_dtype=$dtype"
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.head_dtype=$dtype"
  )
fi
args+=(+actor_rollout_ref.model.override_config.text_config.gdn_implementation=ascendc +actor_rollout_ref.model.override_config.text_config.causal_conv1d_implementation=ascendc)
export EXPERIMENT_NAME="qwen4-fsdp-turbo-a5-hook-r3-$mode${head_mode:+-head-$head_mode}"
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-1}
if (( dry_run )); then printf '%s\n' "${args[@]}"; exit 0; fi
if [[ ! -f "$here/source-root" && "$here" == */verl/examples/ascend_extras/grpo_trainer ]]; then
  here=$(cd "$here/../../../.." && pwd -P)
fi
[[ -f "$here/source-root" && -f "$here/verl/run_qwen4.sh" ]] || {
  echo "Run this launcher from a prepared Qwen4 R3 experiment directory" >&2
  exit 1
}
src=$(cat "$here/source-root")
cd "$here/verl"
export PYTHONPATH="$here/verl:$here/FSDPTurbo:$src/vllm:$src/vllm-ascend${PYTHONPATH:+:$PYTHONPATH}"
python3 - "$here" "$src" <<'PY'
import importlib.util
import json
import os
from pathlib import Path
import sys

experiment, source = map(Path, sys.argv[1:])
for name, root in (("verl", experiment / "verl"), ("fsdp_turbo", experiment / "FSDPTurbo"),
                   ("vllm", source / "vllm"), ("vllm_ascend", source / "vllm-ascend")):
    path = Path(importlib.util.find_spec(name).origin).resolve()
    if not path.is_relative_to(root.resolve()):
        raise RuntimeError(f"{name} imported from {path}, expected {root}")
    print(name, path)
config = json.loads((Path(os.getenv("MODEL_PATH", "/mnt/weight/Qwen4-35B-A3B")) / "config.json").read_text())
text = config["text_config"]
if config["model_type"] != "qwen4_moe" or (text["num_experts"], text["num_experts_per_tok"], text["num_hidden_layers"]) != (256, 8, 40):
    raise ValueError("Unexpected Qwen4 checkpoint routing configuration")
PY
exec bash run_qwen4.sh "${args[@]}"
