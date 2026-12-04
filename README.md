# Adaptive Task Curricula for Rubric-Rewarded RL

Reference configs, prompts, NeMo-Gym overrides, and Slurm launch scripts for our CS 291K project: **Adaptive Task Curricula for Rubric-Rewarded Reinforcement Learning**.

We combine a behavior-cloning (SFT) warm-start with multi-round critic-free RL (**GRPO** via **NeMo-RL** and **NeMo-Gym**) on long-PDF report generation (`GDP.pdf`), regenerating the training task distribution $\mu_k = \mathcal{G}(\pi_{k-1})$ before each RL round to prevent task saturation.

## Repository Layout

```text
.
├── private.env.example          # Template for Slurm account, containers, storage, and API keys
├── private_cluster.example.yaml # Template for model endpoints and cluster node counts
├── sdg/                         # Adaptive task curriculum generator G(pi_{k-1})
│   ├── g1.yaml                  # Pipeline settings (probe, write, verify, profile, mine, select)
│   ├── prompts/                 # Probe, simple-recipe author, and rollout-mining prompts
│   ├── run_pipeline.py          # Multi-stage SDG driver
│   └── run_sdg.slurm            # Slurm launcher for one curriculum regeneration round
├── sft/                         # Stage 1: Behavior cloning (SFT) warm-start -> pi_0
│   ├── sft_vlm.yaml             # NeMo AutoModel VLM SFT recipe (LR 1e-6, frozen vision tower)
│   ├── prepare_traces.py        # Filter verified all-pass (S = 1) teacher traces
│   └── run_sft.slurm            # Multi-node Slurm launcher for SFT warm-start
├── rl/                          # Stage 2: Multi-round async GRPO via NeMo-RL + Megatron + vLLM
│   ├── grpo_nemo_rl.yaml        # Base NeMo-RL async GRPO config (B=32, G=8, 262K ctx, 32K out)
│   ├── grpo_round1_adaptive.yaml# Override config for adaptive curriculum round
│   ├── grpo_round1_static.yaml  # Override config for static simple-recipe baseline
│   └── run_grpo.slurm           # Ray-on-Slurm + Enroot container launcher (24 nodes / 192 GPUs)
└── gym/                         # NeMo-Gym GDP.pdf config & evaluation
    ├── gdp_pdf.yaml             # Override config for NeMo-Gym's built-in gdp_pdf resource server
    ├── judge_prompt.txt         # Per-criterion binary judge prompt
    └── run_eval.slurm           # Slurm launcher for NeMo-Gym K=6 evaluation
```

## Private Cluster Setup

Cluster-specific paths, Slurm accounts/partitions, container images, and model API keys are intentionally excluded via `.gitignore`. Copy the templates before submitting jobs:

```bash
cp private.env.example private.env
cp private_cluster.example.yaml private_cluster.yaml
# Edit private.env and private_cluster.yaml with your Slurm account,
# Enroot container paths, shared storage mounts, and OpenAI-compatible API keys.
```

## Running on Slurm

1. **Behavior-Cloning Warm-Start ($\pi_0$)** — filter all-pass teacher traces and fine-tune the base VLM:
   ```bash
   sbatch sft/run_sft.slurm
   ```

2. **Generate Task Pool ($\mu_k = \mathcal{G}(\pi_{k-1})$)** — probe $\pi_{k-1}$ on fresh PDFs, draft and source-verify rubrics, mine rollout errors, and filter out always-solved/zero-spread tasks:
   ```bash
   ROUND=1 MODE=adaptive sbatch sdg/run_sdg.slurm
   # Static simple-recipe baseline:
   ROUND=1 MODE=simple sbatch sdg/run_sdg.slurm
   ```

3. **Run NeMo-RL Async GRPO ($\pi_{k-1} \to \pi_k$)** — launches a Ray cluster over Slurm with disaggregated vLLM rollout nodes (64 GPUs) and Megatron-Core learner nodes (128 GPUs) connected to the NeMo-Gym rubric server:
   ```bash
   ROUND=1 RL_CONFIG=rl/grpo_round1_adaptive.yaml sbatch rl/run_grpo.slurm
   ```
   Repeat steps 2–3 across rounds ($k = 1, 2, 3$) by pointing `INIT_CKPT` to $\pi_{k-1}$.

4. **Evaluate on GDP.pdf ($K = 6$ rollouts/request)** via NeMo-Gym collection and individual criterion rejudging:
   ```bash
   CKPT_PATH=/path/to/pi_3 sbatch gym/run_eval.slurm
   ```

## Key Hyperparameters

| Component | Setting |
| --- | --- |
| Warm-start (SFT) | 3,476 all-pass teacher traces, LR $10^{-6}$, frozen vision tower |
| GRPO batch & group | $B = 32$ tasks $\times$ $G = 8$ rollouts ($256$ rollouts/update), 80 updates/round |
| Advantage & clipping | Leave-one-out without std normalization, asymmetric clip $(\epsilon_-, \epsilon_+) = (0.2, 0.28)$, no KL penalty |
| Composite reward | $r_\alpha(x, y) = 0.5\,S + 0.5\,M$ via NeMo-Gym individual binary judge |
| Context / output | 262,144 max sequence length, 32,768 max output tokens, overlong filtering |
| Parallelism (192 GPUs) | 8 rollout nodes (vLLM TP=2) + 16 learner nodes (Megatron TP=8, EP=16, CP=8) |
