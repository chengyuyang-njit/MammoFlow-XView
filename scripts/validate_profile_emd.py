#!/usr/bin/env python3
"""Validate the fast mining proxy against MammoFlow's released alignment EMD."""

from __future__ import annotations

import argparse, csv, json, random, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import pearsonr, spearmanr
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor" / "Mammoflow"))

from scripts.mine_hard_negatives import emd, profile
from models.differentiable_affine import ProjectedEMDLoss
from models.mammo_aligner import mammo_ap_alignment_compute


TRANSFORM = transforms.Compose([
    transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(), transforms.Normalize([0.5], [0.5]),
])


def official_emd(cc_path: str, mlo_path: str) -> float:
    cc = (TRANSFORM(Image.open(cc_path).convert("L")).unsqueeze(0) * 0.5 + 0.5).clamp(0, 1)
    mlo = (TRANSFORM(Image.open(mlo_path).convert("L")).unsqueeze(0) * 0.5 + 0.5).clamp(0, 1)
    criterion = ProjectedEMDLoss(axis=3, sigma=5.0)
    _, _, loss, _ = mammo_ap_alignment_compute(
        mlo, cc, background_threshold=5, criterion=criterion
    )
    return float(loss.item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--include-swaps", action="store_true")
    args = ap.parse_args()
    with args.pairs.open(newline="") as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(args.seed)
    chosen = rng.sample(rows, min(args.samples, len(rows)))
    tasks = [(row, row["mlo_path"], "real") for row in chosen]
    if args.include_swaps:
        for row in chosen:
            candidates = [r for r in rows if r["split"] == row["split"]
                          and r["density"] == row["density"] and r["birads"] == row["birads"]
                          and r["study_id"] != row["study_id"]]
            if candidates:
                tasks.append((row, rng.choice(candidates)["mlo_path"], "swap"))
    results = []
    for index, (row, mlo_path, kind) in enumerate(tasks, 1):
        fast = emd(profile(row["cc_path"]), profile(mlo_path))
        official = official_emd(row["cc_path"], mlo_path)
        results.append({"pair_id": row["pair_id"], "kind": kind,
                        "fast_emd": fast, "official_emd": official})
        print(f"{index}/{len(tasks)} {kind} fast={fast:.6f} official={official:.6f}", flush=True)
    fast = np.asarray([r["fast_emd"] for r in results])
    official = np.asarray([r["official_emd"] for r in results])
    summary = {
        "samples": len(results),
        "spearman_r": float(spearmanr(fast, official).statistic),
        "pearson_r": float(pearsonr(fast, official).statistic),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}))


if __name__ == "__main__":
    main()
