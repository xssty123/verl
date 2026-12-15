# Qwen4 Geo3K Hook R3 baseline

This branch targets a single node with eight Ascend 950DT devices. It uses the
[Qwen4 hook from JeffDamon/VeOmni PR 2](https://github.com/JeffDamon/VeOmni/blob/eb7915c8d6304da8a73ebc8caf281404476bd874/experiments/qwen4_rl/verl.patch)
and the existing veRL VeOmni replay controller with a FSDP-Turbo actor.
It does not require the generic Turbo replay patches. Do not apply a second
replay controller. The model gate must return logits, weights and expert IDs.

## Prepare

Use this veRL branch (base `f0d06d2d118699c15337fbc416df33d10877fe06`)
and a FSDPTurbo checkout containing `0e680f4bda9317340e39f6966d7024a05c9096f8`.
The helper exports those revisions into a new directory, applies the one-line
GDN import there, verifies the resulting file and installs the launcher. Run
from this repository root, choosing a fresh directory on local storage.

```bash
bash examples/ascend_extras/grpo_trainer/qwen4_r3/prepare.sh /path/to/FSDPTurbo /var/tmp/qwen4-hook
```

## Run

The tested image ID was `sha256:0bd7eb81a8cdae4bf84e0093251495c2aae4b50329ec46be68cc76fe470b9087`.
It supplies the compiled vLLM and vLLM-Ascend trees in `/opt/qwen4`, plus
`q4_chunk_gdn` and `q4_gdn_amp` on the activated Python path. The Turbo
patch is specific to that environment. The development-build check is
scoped to the tested Qwen4 variants with routed expert output support.
The initialization workaround splits synchronous broadcasts into 128 MiB
chunks via a temporary PyTorch private-module override. Only use it with
the pinned stack and single-threaded model initialization in each worker.

Mount the prepared directory read-write at `/opt/qwen4/runs/hook`.
Mount the trusted checkpoint read-only at `/mnt/weight/Qwen4-35B-A3B`
and Geo3K read-only at `/inputs/geo3k` with `train.parquet` and
`test.parquet`. The launcher enables trust_remote_code. Prefer a verified
local NVMe copy for the checkpoint. Run inside the container.

```bash
source /opt/qwen4/activate.sh
cd /opt/qwen4/runs/hook
export MODEL_PATH=/mnt/weight/Qwen4-35B-A3B
export TRAIN_FILE=/inputs/geo3k/train.parquet TEST_FILE=/inputs/geo3k/test.parquet
export NDEVICES_PER_NODE=8 NNODES=1 GEN_TP=4 GEN_PP=1 FSDP_SIZE=8 EP_SIZE=8 VP_SIZE=8
export TRAIN_BATCH_SIZE=16 PPO_MINI_BATCH_SIZE=16 ROLLOUT_N=5 MAX_PROMPT_LENGTH=1024 MAX_RESPONSE_LENGTH=2048
export TOTAL_TRAINING_STEPS=10 LOG_DIR="$PWD/logs" PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
bash run.sh replay --lm-head=fp32 --dry-run
bash run.sh replay --lm-head=fp32
```

The baseline requires explicit `replay --lm-head=fp32`. Calling the inner
launcher directly omits the R3 overrides. The baseline enables prefix
caching, disables KL, uses packed inputs with CP=SP=1 and selects AscendC
GDN and causal convolution. The BF16 parameters are retained. Check
`[Q4_LM_HEAD]` for rollout FP32 logits and `[Q4_HOOK]` for 40 gates
with FP32 logits in both old_log_prob and update_actor.

Use `training/rollout_logprobs_diff_mean < 0.01` on every step and
check `actor/old_logprobs_mismatch_count` separately. For the ten-step
comparison use steps 2 through 9 for time and sum tokens divided by
summed step time and eight devices for throughput. A short smoke run
does not establish long-run stability.
