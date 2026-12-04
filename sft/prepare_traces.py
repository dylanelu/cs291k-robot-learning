"""Filter verified all-pass teacher traces (S = 1) into multimodal SFT JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

def _is_all_pass(scores: list[int]) -> bool:
    return bool(scores) and all(int(c) == 1 for c in scores)


def prepare_sft_traces(raw_traces_path: Path, out_path: Path) -> tuple[int, int]:
    """Keep only teacher demonstrations that pass every source-verified rubric criterion."""
    total, kept = 0, 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_traces_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            if not _is_all_pass(row["criterion_scores"]):
                continue
            record = {
                "task_id": row["task_id"],
                "page_images": row.get("page_images", []),
                "messages": [
                    {"role": "user", "content": row["prompt"]},
                    {"role": "assistant", "content": row["answer"]},
                ],
            }
            fout.write(json.dumps(record) + "\n")
            kept += 1
    return kept, total


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter all-pass teacher traces for SFT warm-start.")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    kept, total = prepare_sft_traces(args.raw, args.out)
    print(f"Kept {kept}/{total} all-pass teacher traces -> {args.out}")


if __name__ == "__main__":
    main()
