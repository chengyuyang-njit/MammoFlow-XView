#!/usr/bin/env python3
"""Evaluate CC-to-MLO retrieval among density-matched held-out candidates."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mammoflow_xview.data import load_mammogram
from mammoflow_xview.model import CrossViewScorer


class RetrievalPairs(Dataset):
    def __init__(self, tasks: list[dict], size: int) -> None:
        self.tasks, self.size = tasks, size

    def __len__(self) -> int:
        return len(self.tasks)

    def __getitem__(self, index: int) -> dict:
        task = self.tasks[index]
        return {
            "cc": load_mammogram(task["cc_path"], self.size, False),
            "mlo": load_mammogram(task["mlo_path"], self.size, False),
            "query": task["query"],
            "candidate": task["candidate"],
            "correct": task["correct"],
        }


def build_tasks(rows: list[dict], candidates: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_density: dict[str, list[dict]] = {}
    for row in rows:
        by_density.setdefault(row["density"], []).append(row)
    tasks = []
    for query in rows:
        pool = [row for row in by_density[query["density"]] if row["study_id"] != query["study_id"]]
        if len(pool) < candidates - 1:
            raise RuntimeError(f"not enough density-matched candidates for {query['pair_id']}")
        selected = rng.sample(pool, candidates - 1) + [query]
        rng.shuffle(selected)
        for candidate in selected:
            tasks.append(
                {
                    "query": query["pair_id"],
                    "candidate": candidate["pair_id"],
                    "cc_path": query["cc_path"],
                    "mlo_path": candidate["mlo_path"],
                    "correct": candidate["pair_id"] == query["pair_id"],
                }
            )
    return tasks


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--candidates", type=int, default=20)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    with args.pairs.open(newline="") as source:
        rows = [row for row in csv.DictReader(source) if row["scorer_split"] == args.split and row["label"] == "1"]
    tasks = build_tasks(rows, args.candidates, args.seed)
    loader = DataLoader(
        RetrievalPairs(tasks, args.size),
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CrossViewScorer().to(device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"] if "model" in state else state)
    model.eval()

    scores: dict[str, list[tuple[float, bool]]] = {}
    for batch in loader:
        logits = model(batch["cc"].to(device, non_blocking=True), batch["mlo"].to(device, non_blocking=True))
        for query, score, correct in zip(batch["query"], logits.cpu().tolist(), batch["correct"].tolist()):
            scores.setdefault(query, []).append((float(score), bool(correct)))

    ranks = []
    for query, candidates_for_query in scores.items():
        ordered = sorted(candidates_for_query, key=lambda item: item[0], reverse=True)
        correct_ranks = [rank for rank, (_, correct) in enumerate(ordered, 1) if correct]
        if len(correct_ranks) != 1:
            raise RuntimeError(f"query {query} has {len(correct_ranks)} correct candidates")
        ranks.append(correct_ranks[0])
    ranks_array = np.asarray(ranks)
    result = {
        "split": args.split,
        "queries": len(ranks),
        "candidates_per_query": args.candidates,
        "chance_top1": 1 / args.candidates,
        "top1": float(np.mean(ranks_array == 1)),
        "top5": float(np.mean(ranks_array <= 5)),
        "mrr": float(np.mean(1 / ranks_array)),
        "mean_rank": float(ranks_array.mean()),
        "median_rank": float(np.median(ranks_array)),
        "rank_counts": {str(rank): int(np.sum(ranks_array == rank)) for rank in range(1, args.candidates + 1)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
