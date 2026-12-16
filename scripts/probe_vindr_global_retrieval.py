"""Evaluate global tissue-profile baselines on the locked VinDr hard queries."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from evaluate_retrieval import CrossViewScorer, RetrievalPairs
from mine_hard_negatives import emd
from probe_vindr_hard_retrieval import make_tasks, read
from refine_official_emd import score_key


@torch.inference_mode()
def xview_scores(tasks):
    model = CrossViewScorer().cuda().eval()
    state = torch.load("runs/scorer/spatial_xview_seed42/best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    loader = DataLoader(RetrievalPairs(tasks, 384), batch_size=32, num_workers=6)
    return np.concatenate([model(batch["cc"].cuda(), batch["mlo"].cuda()).cpu().numpy()
                           for batch in loader])


def main():
    with Path("data/vindr_profiles.csv").open(newline="") as handle:
        profiles = {(pair, view): np.asarray(values, dtype=float)
                    for pair, view, *values in csv.reader(handle)}
    pairs = read("vindr_pairs")
    lookup = {view: {row[f"{view}_path"]: row["pair_id"] for row in pairs} for view in ("cc", "mlo")}
    official = {row["key"]: float(row["official_emd"]) for row in read("vindr_official_emd_cache")}

    def features(row):
        cc, mlo = [profiles[lookup[view][row[f"{view}_path"]], view] for view in ("cc", "mlo")]
        low_cc, low_mlo = [x.reshape(8, -1).sum(axis=1) for x in (cc, mlo)]
        distance = emd(cc, mlo)
        return np.r_[low_cc, low_mlo, np.abs(low_cc - low_mlo), low_cc * low_mlo,
                     distance, official[score_key(row)]]

    train = [row for row in read("vindr_candidate_pairs") if row["scorer_split"] == "train"]
    x = np.vstack([features(row) for row in train])
    y = np.array([row["label"] == "1" for row in train])
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=0.01, class_weight="balanced", max_iter=500).fit(scaler.transform(x), y)
    tasks, studies = make_tasks()
    locked = [row for row in tasks if row["query"].startswith("emd_area:")]
    test_x = np.vstack([features(row) for row in locked])
    scores = {"official_emd": -test_x[:, -1], "profile_emd": -test_x[:, -2],
              "learned_global_profile": model.decision_function(scaler.transform(test_x)),
              "xview": xview_scores(locked)}
    report = {"condition": "Identical VinDr EMD and foreground-area hard retrieval candidates",
              "queries": len(studies), "train_pairs": len(train), "top1": {}}
    groups = defaultdict(list)
    for i, study in enumerate(studies.values()):
        groups[study].append(i)
    clusters = list(groups.values())
    rng = np.random.default_rng(20261202)
    draws = [np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))])
             for _ in range(2000)]
    is_true = np.array([row["correct"] for row in locked]).reshape(-1, 3)
    if len(studies) != 778 or not np.all(is_true.sum(axis=1) == 1):
        raise ValueError("The candidate set differs from the locked hard retrieval report")
    hit_by_model = {}
    for name, score in scores.items():
        candidates = score.reshape(-1, 3)
        winners = np.isclose(candidates, candidates.max(axis=1, keepdims=True), rtol=0,
                             atol=1e-6 if name == "xview" else 0)
        hits = (winners & is_true).sum(axis=1) / winners.sum(axis=1)
        hit_by_model[name] = hits
        report["top1"][name] = {"value": float(hits.mean()),
                                "study_bootstrap_95ci": np.quantile([hits[i].mean() for i in draws],
                                                                     [0.025, 0.975]).tolist()}
    delta = hit_by_model["xview"] - hit_by_model["learned_global_profile"]
    report["xview_minus_global_profile"] = {"difference": float(delta.mean()),
                                          "paired_study_bootstrap_95ci": np.quantile(
                                              [delta[i].mean() for i in draws], [0.025, 0.975]).tolist()}
    with Path("reports/scorer_paired_global_hard_retrieval_validation.json").open("x") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
