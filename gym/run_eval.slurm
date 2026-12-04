#!/usr/bin/env bash
#SBATCH --job-name=gdp-pdf-eval
#SBATCH --nodes=2
#SBATCH --gpus-per-node=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

# Source gitignored private cluster config (SLURM_ACCOUNT, NEMO_RL_IMAGE, CONTAINER_MOUNTS, JUDGE_API_*)
source "${PRIVATE_ENV:-private.env}"

CKPT_PATH="${CKPT_PATH:?Set CKPT_PATH to exported HuggingFace checkpoint directory}"
EVAL_BANK="${EVAL_BANK:-${DATA_ROOT}/gdp_pdf/eval.jsonl}"
EVAL_OUT="${EVAL_OUT:-${OUTPUT_ROOT}/eval/$(basename "${CKPT_PATH}")}"
NUM_REPEATS="${NUM_REPEATS:-6}"

mkdir -p "${EVAL_OUT}/generation" "${EVAL_OUT}/grading" logs

# Step 1: Collect K=6 rollouts per GDP.pdf request via NeMo-Gym + vLLM
srun \
  --container-image="${NEMO_RL_IMAGE}" \
  --container-mounts="${CONTAINER_MOUNTS}" \
  ng_collect_rollouts \
    +config_paths="[gym/gdp_pdf.yaml]" \
    +input_jsonl_fpath="${EVAL_BANK}" \
    +output_jsonl_fpath="${EVAL_OUT}/generation/rollouts.jsonl" \
    +agent_name="gdp_pdf_simple_agent" \
    +num_repeats="${NUM_REPEATS}" \
    +policy_model.model_name="${CKPT_PATH}" \
    +responses_create_params.temperature=0.6 \
    +responses_create_params.top_p=1.0 \
    +responses_create_params.max_output_tokens=65536 \
    +gdp_pdf_simple_agent.responses_api_agents.gdp_pdf_agent.skip_verification=true

# Step 2: Rejudge every saved rollout individually per criterion with the judge API
srun --nodes=1 --ntasks=1 \
  --container-image="${NEMO_RL_IMAGE}" \
  --container-mounts="${CONTAINER_MOUNTS}" \
  ng_rejudge \
    +config_paths="[gym/gdp_pdf.yaml]" \
    +input_jsonl_fpath="${EVAL_OUT}/generation/rollouts.jsonl" \
    +output_jsonl_fpath="${EVAL_OUT}/grading/graded.jsonl" \
    +gdp_pdf.resources_servers.gdp_pdf.rubric_grading="individual" \
    +gdp_pdf.resources_servers.gdp_pdf.judge_endpoint_max_concurrency=128
