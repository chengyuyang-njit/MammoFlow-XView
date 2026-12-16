#!/usr/bin/env python3
"""Select each hard negative using the released MammoFlow alignment EMD."""

from __future__ import annotations

import argparse, csv, hashlib, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.validate_profile_emd import official_emd


def score_job(job):
    key, cc_path, mlo_path = job
    return key, official_emd(cc_path, mlo_path)


def score_key(row):
    payload = f"{row['cc_path']}\0{row['mlo_path']}".encode()
    return hashlib.sha256(payload).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    args.workers = max(1, min(args.workers, len(os.sched_getaffinity(0))))
    with args.candidates.open(newline="") as f:
        rows = list(csv.DictReader(f))
    scores = {}
    if args.cache.is_file():
        with args.cache.open(newline="") as f:
            for row in csv.DictReader(f): scores[row["key"]] = float(row["official_emd"])
    jobs = []
    for row in rows:
        key = score_key(row)
        if key not in scores: jobs.append((key, row["cc_path"], row["mlo_path"]))
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    new_cache = not args.cache.exists()
    with args.cache.open("a", newline="") as cache_file:
        writer = csv.DictWriter(cache_file, fieldnames=["key", "official_emd"])
        if new_cache: writer.writeheader()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for index, (key, value) in enumerate(pool.map(score_job, jobs), 1):
                scores[key] = value; writer.writerow({"key": key, "official_emd": value})
                if index % 10 == 0 or index == len(jobs):
                    cache_file.flush(); print(f"official EMD {len(scores)}/{len(rows)}", flush=True)
    groups = defaultdict(list)
    for row in rows: groups[row["pair_id"]].append(row)
    selected = []
    for pair_id, group in groups.items():
        positives = [r for r in group if r["label"] == "1"]
        negatives = [r for r in group if r["label"] == "0"]
        if len(positives) != 1 or not negatives: continue
        positive = positives[0]
        positive_score = scores[score_key(positive)]
        negative = min(negatives, key=lambda r: abs(scores[score_key(r)] - positive_score))
        for row in (positive, negative):
            row = dict(row)
            key = score_key(row)
            row["official_emd"] = f"{scores[key]:.8f}"
            row["official_emd_gap"] = f"{abs(float(row['official_emd']) - positive_score):.8f}"
            selected.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(selected[0])); writer.writeheader(); writer.writerows(selected)
    print(f"selected {len(selected)//2} official-EMD-matched positive/negative pairs")


if __name__ == "__main__": main()
