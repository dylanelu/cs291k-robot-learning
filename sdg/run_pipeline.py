"""Multi-stage adaptive task curriculum generator G(pi_{k-1}) -> mu_k.

Stages:
  1. Probe   : sweep questions on each PDF answered by pi_{k-1} to locate misreads
  2. Write   : teacher drafts domain/skill-grounded requests + rubrics (10-14 criteria)
  3. Verify  : source verifier checks every criterion against its cited PDF pages
  4. Profile : pi_{k-1} generates 4 rollouts per task, scored via NeMo-Gym rubric judge
  5. Extend  : verified mistakes from the 4 rollouts become additional criteria
  6. Select  : drop 4/4 always-solved and zero-spread tasks; emit NeMo-Gym JSONL pool
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

def composite_reward(scores: list[int], alpha: float = 0.5) -> tuple[float, float]:
    """Return (r_alpha, strict) for binary criterion verdicts c_k in {0, 1}."""
    if not scores:
        return 0.0, 0.0
    strict = 1.0 if all(int(c) == 1 for c in scores) else 0.0
    mean = sum(int(c) for c in scores) / float(len(scores))
    return alpha * strict + (1.0 - alpha) * mean, strict


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing config `{path}`. Copy `private_cluster.example.yaml` to `private_cluster.yaml` first."
        )
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def select_training_pool(
    profiled_tasks: list[dict[str, Any]],
    alpha: float = 0.5,
    min_spread: float = 0.01,
    min_failing_answers: int = 1,
    max_tasks: int = 1646,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter profiled tasks to keep nonzero reward spread and discard 4/4 always-solved tasks."""
    kept: list[dict[str, Any]] = []
    counts = {"always": 0, "sometimes": 0, "never": 0, "zero_spread_dropped": 0}

    for task in profiled_tasks:
        rollouts = task.get("profile_rollouts", [])
        if not rollouts:
            continue
        rewards, stricts = [], []
        for r in rollouts:
            rew, s = composite_reward(r["criterion_scores"], alpha=alpha)
            rewards.append(rew)
            stricts.append(s)

        num_pass = sum(int(s == 1.0) for s in stricts)
        num_fail = len(stricts) - num_pass
        spread = max(rewards) - min(rewards)

        if num_pass == len(stricts):
            counts["always"] += 1
            continue
        if num_pass > 0:
            counts["sometimes"] += 1
        else:
            counts["never"] += 1

        if num_fail < min_failing_answers or spread < min_spread:
            counts["zero_spread_dropped"] += 1
            continue

        # Emit row in NeMo-Gym `NemoGymDataset` JSONL schema
        kept.append(
            {
                "task_id": task["task_id"],
                "document_id": task["document_id"],
                "responses_create_params": {
                    "input": [{"role": "user", "content": task["request"]}],
                },
                "rubric": task["criteria"],
                "metadata": {
                    "mode": task.get("mode", "adaptive"),
                    "profile_pass_count": num_pass,
                    "profile_reward_range": round(spread, 4),
                },
            }
        )
        if len(kept) >= max_tasks:
            break

    return kept, counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Run adaptive SDG curriculum pipeline.")
    parser.add_argument("--config", type=Path, default=Path("sdg/g1.yaml"))
    parser.add_argument("--cluster-config", type=Path, default=Path("private_cluster.yaml"))
    parser.add_argument("--mode", choices=["adaptive", "simple"], default="adaptive")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--profiled-jsonl", type=Path, required=True)
    parser.add_argument("--out-gym-jsonl", type=Path, required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    _ = load_yaml(args.cluster_config)

    with args.profiled_jsonl.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    kept, stats = select_training_pool(
        rows,
        alpha=float(cfg["judge"]["alpha"]),
        min_spread=float(cfg["criteria"]["reward_spread"]["minimum"]),
        min_failing_answers=int(cfg["criteria"]["student_min_failing_answers"]),
        max_tasks=int(cfg["selection"]["count"]),
    )
    args.out_gym_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_gym_jsonl.open("w", encoding="utf-8") as fout:
        for row in kept:
            fout.write(json.dumps(row) + "\n")

    print(
        f"[round {args.round} | mode={args.mode}] selected {len(kept)} tasks -> {args.out_gym_jsonl} | stats={stats}"
    )


if __name__ == "__main__":
    main()
