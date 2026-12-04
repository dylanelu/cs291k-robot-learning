#!/usr/bin/env bash
#SBATCH --job-name=nemo-rl-grpo
#SBATCH --nodes=24
#SBATCH --gpus-per-node=8
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

# Source gitignored private cluster config (SLURM_ACCOUNT, NEMO_RL_IMAGE, CONTAINER_MOUNTS, JUDGE_API_*)
source "${PRIVATE_ENV:-private.env}"

ROUND="${ROUND:-1}"
RL_CONFIG="${RL_CONFIG:-rl/grpo_round1_adaptive.yaml}"
export INIT_CKPT="${INIT_CKPT:-${OUTPUT_ROOT}/checkpoints/pi_$((ROUND - 1))}"
export TASK_POOL="${TASK_POOL:-${OUTPUT_ROOT}/sdg/round_${ROUND}/mu_round_${ROUND}.gym.jsonl}"
export VAL_POOL="${VAL_POOL:-${DATA_ROOT}/gdp_pdf/val.gym.jsonl}"
export OUT_DIR="${OUTPUT_ROOT}/checkpoints/pi_${ROUND}"

mkdir -p "${OUT_DIR}" logs

# Start a Ray cluster over the 24 allocated Slurm nodes (8 vLLM rollout nodes + 16 Megatron learner nodes)
NODES=($(scontrol show hostnames "${SLURM_JOB_NODELIST}"))
HEAD_NODE="${NODES[0]}"
HEAD_IP="$(srun --nodes=1 --ntasks=1 -w "${HEAD_NODE}" hostname --ip-address | awk '{print $1}')"
RAY_PORT="${RAY_PORT:-6379}"
export RAY_ADDRESS="${HEAD_IP}:${RAY_PORT}"

COMMON_SRUN_ARGS=(
  --container-image="${NEMO_RL_IMAGE}"
  --container-mounts="${CONTAINER_MOUNTS}"
  --container-env=RAY_ADDRESS,INIT_CKPT,TASK_POOL,VAL_POOL,OUT_DIR,DATA_ROOT,JUDGE_API_BASE,JUDGE_API_KEY,WANDB_PROJECT,WANDB_ENTITY
)

# Launch Ray head node
srun --nodes=1 --ntasks=1 -w "${HEAD_NODE}" "${COMMON_SRUN_ARGS[@]}" \
  ray start --head --node-ip-address="${HEAD_IP}" --port="${RAY_PORT}" --num-gpus=8 --block &
sleep 15

# Launch Ray worker nodes
for ((i = 1; i < ${#NODES[@]}; i++)); do
  srun --nodes=1 --ntasks=1 -w "${NODES[$i]}" "${COMMON_SRUN_ARGS[@]}" \
    ray start --address="${RAY_ADDRESS}" --num-gpus=8 --block &
done
sleep 20

# Launch NeMo-RL async GRPO trainer connected to the NeMo-Gym rubric server
srun --nodes=1 --ntasks=1 -w "${HEAD_NODE}" "${COMMON_SRUN_ARGS[@]}" \
  python3 -m nemo_rl.algorithms.grpo \
    --config "${RL_CONFIG}" \
    policy.model_name="${INIT_CKPT}" \
    data.train.data_path="${TASK_POOL}" \
    data.validation.data_path="${VAL_POOL}" \
    checkpointing.checkpoint_dir="${OUT_DIR}" \
    logger.log_dir="${OUT_DIR}/logs"
