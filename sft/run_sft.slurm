#!/usr/bin/env bash
#SBATCH --job-name=sft-warmstart
#SBATCH --nodes=8
#SBATCH --gpus-per-node=8
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

# Source gitignored private cluster config (SLURM_ACCOUNT, NEMO_SFT_IMAGE, CONTAINER_MOUNTS, paths)
source "${PRIVATE_ENV:-private.env}"

export SFT_DATA="${OUTPUT_ROOT}/sft/all_pass_traces.jsonl"
export OUT_CKPT="${OUTPUT_ROOT}/checkpoints/pi_0"
mkdir -p "$(dirname "${SFT_DATA}")" "${OUT_CKPT}" logs

# Step 1: Filter verified all-pass (S = 1) teacher traces
python3 sft/prepare_traces.py \
  --raw "${DATA_ROOT}/teacher_traces_raw.jsonl" \
  --out "${SFT_DATA}"

# Step 2: Launch multi-node VLM SFT with NeMo AutoModel inside the Enroot container
HEAD_NODE="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
export MASTER_ADDR="${HEAD_NODE}"
export MASTER_PORT="${MASTER_PORT:-29500}"

srun \
  --container-image="${NEMO_SFT_IMAGE}" \
  --container-mounts="${CONTAINER_MOUNTS}" \
  --container-env=BASE_MODEL_PATH,SFT_DATA,OUT_CKPT,MASTER_ADDR,MASTER_PORT,WANDB_PROJECT,WANDB_ENTITY \
  torchrun \
    --nnodes="${SLURM_NNODES}" \
    --nproc_per_node=8 \
    --rdzv_id="${SLURM_JOB_ID}" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    -m nemo_automodel.recipes.vlm.finetune \
    --config sft/sft_vlm.yaml
