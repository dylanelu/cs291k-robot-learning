#!/usr/bin/env bash
#SBATCH --job-name=sdg-curriculum
#SBATCH --nodes=4
#SBATCH --gpus-per-node=8
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

# Source gitignored private cluster config (SLURM_ACCOUNT, NEMO_RL_IMAGE, CONTAINER_MOUNTS, API keys)
source "${PRIVATE_ENV:-private.env}"

ROUND="${ROUND:-1}"
MODE="${MODE:-adaptive}"      # adaptive | simple
STUDENT_CKPT="${STUDENT_CKPT:-${OUTPUT_ROOT}/checkpoints/pi_$((ROUND - 1))}"
RUN_DIR="${OUTPUT_ROOT}/sdg/round_${ROUND}_${MODE}"
mkdir -p "${RUN_DIR}" logs

# 1. Serve pi_{k-1} via vLLM for document probing (adaptive mode) and 4-rollout profiling.
# 2. Author requests/rubrics via TEACHER_API_BASE, source-check via VERIFIER_API_BASE,
#    grade 4 rollouts via NeMo-Gym (gym/gdp_pdf.yaml), and mine observed errors (adaptive mode).
# 3. Filter 4/4 always-solved and zero-spread tasks into a NeMo-Gym training pool.
srun --nodes=1 --ntasks=1 \
  --container-image="${NEMO_RL_IMAGE}" \
  --container-mounts="${CONTAINER_MOUNTS}" \
  --container-env=DATA_ROOT,OUTPUT_ROOT,TEACHER_API_BASE,TEACHER_API_KEY,VERIFIER_API_BASE,VERIFIER_API_KEY,JUDGE_API_BASE,JUDGE_API_KEY \
  python3 sdg/run_pipeline.py \
    --config sdg/g1.yaml \
    --cluster-config private_cluster.yaml \
    --mode "${MODE}" \
    --round "${ROUND}" \
    --profiled-jsonl "${RUN_DIR}/profiled_tasks.jsonl" \
    --out-gym-jsonl "${RUN_DIR}/mu_round_${ROUND}.gym.jsonl"
