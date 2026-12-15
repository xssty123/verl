#!/usr/bin/env bash
# Export committed sources into a new directory. Neither input checkout is modified.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: bash prepare.sh FSDPTurbo-checkout NEW_EXPERIMENT_DIR" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
repo=$(git -C "$here" rev-parse --show-toplevel)
turbo=$(cd -- "$1" && pwd -P)
dst=$2
base=0e680f4bda9317340e39f6966d7024a05c9096f8
git -C "$turbo" cat-file -e "$base^{commit}"
rev=$(git -C "$repo" rev-parse HEAD)
rel=examples/ascend_extras/grpo_trainer
git -C "$repo" cat-file -e "$rev:verl/workers/engine/fsdp/qwen4_routing.py"
mkdir -p "$(dirname -- "$dst")"
mkdir -- "$dst"
dst=$(cd -- "$dst" && pwd -P)
mkdir "$dst/verl" "$dst/FSDPTurbo"
git -C "$repo" archive "$rev" | tar xf - -C "$dst/verl"
git -C "$turbo" archive "$base" | tar xf - -C "$dst/FSDPTurbo"
bundle="$dst/verl/$rel/qwen4_r3"
GIT_CEILING_DIRECTORIES="$dst" git -C "$dst/FSDPTurbo" apply --check "$bundle/FSDPTurbo.patch"
GIT_CEILING_DIRECTORIES="$dst" git -C "$dst/FSDPTurbo" apply "$bundle/FSDPTurbo.patch"
model="$dst/FSDPTurbo/fsdp_turbo/models/qwen/qwen4_moe/modeling_qwen4_moe.py"
[[ $(git hash-object "$model") == b37128a9119a1c7706c9b6f2da951bff24e43c03 ]]
cp "$bundle/run_qwen4.sh" "$dst/verl/run_qwen4.sh"
cp "$dst/verl/$rel/run_qwen4_r3.sh" "$dst/run.sh"
printf '%s\n' /opt/qwen4 > "$dst/source-root"
bash "$dst/run.sh" replay --lm-head=fp32 --dry-run > "$dst/overrides"
printf 'Prepared %s (verl %s, Turbo %s + image GDN import). Training has not started.\n' "$dst" "$rev" "$base"
