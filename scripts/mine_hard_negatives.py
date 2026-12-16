#!/usr/bin/env python3
"""Mine density/pathology-matched MLO swaps with positive-like profile EMD."""

from __future__ import annotations

import argparse, csv, hashlib, os
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def profile(path: str, bins: int = 128) -> np.ndarray:
    image = Image.open(path).convert("L")
    image.thumbnail((256, 256), Image.Resampling.BILINEAR)
    a = np.asarray(image, dtype=np.float32) / 255.0
    # Remove borders where burned-in view/laterality labels are commonly located.
    a[: max(1, a.shape[0] // 12)] = 0
    a[-max(1, a.shape[0] // 30) :] = 0
    a[:, -max(1, a.shape[1] // 12) :] = 0
    a[a < 0.02] = 0
    p = a.sum(axis=0)
    # Standardize chest wall to the left using edge tissue mass.
    edge = max(1, len(p) // 5)
    if p[-edge:].sum() > p[:edge].sum():
        p = p[::-1]
    x = np.linspace(0, 1, len(p))
    p = np.interp(np.linspace(0, 1, bins), x, p)
    total = p.sum()
    return p / total if total > 0 else np.full(bins, 1 / bins)


def emd(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(np.cumsum(a) - np.cumsum(b)).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="Debug on the first N pairs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--profile-cache", type=Path, default=None,
                    help="Append-only CSV cache; makes expensive image profiling resumable")
    ap.add_argument("--candidates-per-positive", type=int, default=4)
    args = ap.parse_args()
    args.workers = max(1, min(args.workers, len(os.sched_getaffinity(0))))
    print(f"using {args.workers} profile worker(s)", flush=True)
    with args.pairs.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if args.limit is not None:
        rows = rows[: args.limit]
    for r in rows:
        if r["split"] == "test":
            r["scorer_split"] = "test"
        else:
            digest = hashlib.sha256(f"{args.seed}:{r['study_id']}".encode()).digest()
            unit = int.from_bytes(digest[:8], "big") / 2**64
            r["scorer_split"] = "val" if unit < args.val_fraction else "train"
    jobs = [(r["pair_id"], view, r[f"{view}_path"]) for r in rows for view in ("cc", "mlo")]
    profiles = {}
    if args.profile_cache and args.profile_cache.is_file():
        with args.profile_cache.open(newline="") as f:
            for cached in csv.reader(f):
                if len(cached) == 130:
                    profiles[(cached[0], cached[1])] = np.asarray(cached[2:], dtype=np.float32)
        print(f"loaded {len(profiles)} cached profiles", flush=True)
    pending = [job for job in jobs if (job[0], job[1]) not in profiles]
    cache_file = None
    cache_writer = None
    if args.profile_cache:
        args.profile_cache.parent.mkdir(parents=True, exist_ok=True)
        cache_file = args.profile_cache.open("a", newline="")
        cache_writer = csv.writer(cache_file)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        values = pool.map(profile, (job[2] for job in pending), chunksize=8)
        for index, (job, value) in enumerate(zip(pending, values), 1):
            profiles[(job[0], job[1])] = value
            if cache_writer:
                cache_writer.writerow([job[0], job[1], *value.tolist()])
            if index % 100 == 0 or index == len(pending):
                if cache_file:
                    cache_file.flush()
                print(f"profiled {len(profiles)}/{len(jobs)} images", flush=True)
    if cache_file:
        cache_file.close()

    strata = defaultdict(list)
    for i, r in enumerate(rows):
        strata[(r["scorer_split"], r["density"], r["birads"])].append(i)
    rng = np.random.default_rng(args.seed)
    output = []
    for i, r in enumerate(rows):
        candidates = [j for j in strata[(r["scorer_split"], r["density"], r["birads"])]
                      if rows[j]["study_id"] != r["study_id"]]
        if not candidates:
            continue
        # Cap candidates reproducibly; enough to find close-profile negatives.
        if len(candidates) > 256:
            candidates = rng.choice(candidates, 256, replace=False).tolist()
        cc = profiles[(r["pair_id"], "cc")]
        pos_emd = emd(cc, profiles[(r["pair_id"], "mlo")])
        scored = [(abs(emd(cc, profiles[(rows[j]["pair_id"], "mlo")]) - pos_emd), j)
                  for j in candidates]
        out = dict(r)
        out.update({"label": "1", "source_pair_id": r["pair_id"],
                    "candidate_rank": "0", "profile_emd": f"{pos_emd:.8f}"})
        output.append(out)
        scored.sort()
        nearest = [j for _, j in scored[: max(1, args.candidates_per_positive // 2)]]
        remaining = [j for _, j in scored if j not in nearest]
        random_count = args.candidates_per_positive - len(nearest)
        selected = nearest + (rng.choice(remaining, min(random_count, len(remaining)), replace=False).tolist() if remaining else [])
        for rank, j in enumerate(selected, 1):
            neg = rows[j]
            neg_emd = emd(cc, profiles[(neg["pair_id"], "mlo")])
            out = dict(r)
            out.update({"mlo_image_id": neg["mlo_image_id"], "mlo_path": neg["mlo_path"],
                        "label": "0", "source_pair_id": neg["pair_id"],
                        "candidate_rank": str(rank), "profile_emd": f"{neg_emd:.8f}"})
            output.append(out)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(output[0])
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(output)
    print(f"wrote {len(output)} candidate rows for {sum(r['label']=='1' for r in output)} positives to {args.output}")


if __name__ == "__main__":
    main()
