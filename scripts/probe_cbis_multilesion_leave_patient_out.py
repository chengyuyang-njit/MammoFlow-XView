"""Evaluate weakly linked same-breast lesions with patient-disjoint held-out scores."""
import argparse
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
import pydicom
import yaml
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from probe_cbis_lesion_retrieval import ROOT, WORKSET, descriptors, read_split


def study_roots():
    raw = ROOT / "cbis_ddsm_raw"
    return [path for folder in ("data", "retry", "retry2")
            for path in sorted((raw / folder).glob("*/CBIS-DDSM"))]


def location(name, roots):
    meta_path = WORKSET / "meta" / f"{name}.yaml"
    if not meta_path.is_file():
        return None
    meta = yaml.safe_load(meta_path.read_text())
    parts = Path(meta["image_file"]).parts
    suffix = Path(*parts[parts.index("CBIS-DDSM") + 1:])
    dicom = next((root / suffix for root in roots if (root / suffix).is_file()), None)
    if dicom is None:
        return None
    info = pydicom.dcmread(dicom, stop_before_pixels=True, specific_tags=["Rows", "Columns"])
    with Image.open(WORKSET / "masks" / f"{name}.png") as image:
        mask = np.asarray(image) >= 128
    yy, xx = np.nonzero(mask)
    if not len(xx):
        return None
    with Image.open(WORKSET / "full" / f"{name}.png") as source:
        full = np.asarray(source)
    x0, y0, x1, y1 = meta["bbox"]
    x = (x0 + (xx.mean() + 0.5) * (x1 - x0) / mask.shape[1]) / int(info.Columns)
    y = (y0 + (yy.mean() + 0.5) * (y1 - y0) / mask.shape[0]) / int(info.Rows)
    edge = full.shape[1] // 5
    if np.count_nonzero(full[:, -edge:]) > np.count_nonzero(full[:, :edge]):
        x = 1 - x
    return np.array([x, y])


def paired_features(a, b):
    return np.concatenate([np.r_[x, y, np.abs(x - y), x * y] for x, y in zip(a, b)])


def collect(roots):
    audit = defaultdict(int)
    breasts = []
    for split in ("train", "test"):
        groups = defaultdict(lambda: defaultdict(dict))
        for row in read_split(split):
            key = row["patient_id"], row["left or right breast"]
            view = row["image view"]
            ab_id = row["abnormality id"]
            if ab_id in groups[key][view]:
                audit[f"{split}_duplicate_view_id"] += 1
                groups[key][view][ab_id] = None
            else:
                groups[key][view][ab_id] = row
        for (patient, side), views in groups.items():
            matching = [k for k, cc in views["CC"].items()
                        if cc is not None and (mlo := views["MLO"].get(k)) is not None
                        and cc["pathology"] == mlo["pathology"] and cc["breast_density"] == mlo["breast_density"]]
            if len(matching) < 2:
                continue
            audit[f"{split}_metadata_eligible_breasts"] += 1
            usable = []
            for idx in matching:
                features = []
                for view in ("CC", "MLO"):
                    name = f"{patient}_{side}_{view}_mass_{idx}"
                    try:
                        appearance = descriptors(name)
                        position = location(name, roots) if appearance else None
                    except FileNotFoundError:
                        position = None
                    if position is None:
                        break
                    shape, texture = appearance
                    features.append((position, shape, texture))
                if len(features) == 2:
                    usable.append(features)
                else:
                    audit[f"{split}_lesions_without_usable_geometry_or_roi"] += 1
            if len(usable) < 2:
                continue
            n = len(usable)
            x = np.vstack([paired_features(cc, mlo) for cc, _ in usable for _, mlo in usable])
            y = np.eye(n, dtype=bool)
            breasts.append({"split": split, "patient": patient, "x": x, "y": y, "n": n})
    return breasts, dict(audit)


def top1(scores, y):
    scores = scores.reshape(y.shape)
    wins = np.isclose(scores, scores.max(axis=1, keepdims=True), atol=1e-8, rtol=0)
    return float(np.mean((wins & y).sum(axis=1) / wins.sum(axis=1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-assignment", action="store_true")
    args = parser.parse_args()
    breasts, audit = collect(study_roots())
    print(f"{len(breasts)} eligible breasts; {audit}", flush=True)
    variants = {"shape": slice(8, 24), "shape_texture": slice(8, None),
                "position_shape": slice(0, 24), "position_shape_texture": slice(None)}
    out = []
    for query in breasts:
        train = [row for row in breasts if row["patient"] != query["patient"]]
        n = query["n"]
        x = np.vstack([row["x"] for row in train])
        y = np.concatenate([row["y"].ravel() for row in train])
        weights = np.concatenate([np.where(row["y"], 1 / (2 * row["n"]),
                                           1 / (2 * row["n"] * (row["n"] - 1))).ravel()
                                  for row in train])
        weights *= len(weights) / weights.sum()
        result = {"patient": query["patient"], "source_split": query["split"], "queries": n,
                  "chance": 1 / n, "ap_position": top1(-query["x"][:, 4], query["y"])}
        score_by_method = {"ap_position": -query["x"][:, 4]}
        for name, cols in variants.items():
            scaler = StandardScaler().fit(x[:, cols], sample_weight=weights)
            fit = LogisticRegression(C=0.01, max_iter=500)
            fit.fit(scaler.transform(x[:, cols]), y, sample_weight=weights)
            score = fit.decision_function(scaler.transform(query["x"][:, cols]))
            result[name] = top1(score, query["y"])
            score_by_method[name] = score
        if args.joint_assignment:
            for name, score in score_by_method.items():
                left, right = linear_sum_assignment(score.reshape(n, n), maximize=True)
                result[f"joint_{name}"] = float(query["y"][left, right].mean())
        out.append(result)
    rng = np.random.default_rng(20261202)
    methods = ("chance", "ap_position", *variants)
    if args.joint_assignment:
        methods += tuple(f"joint_{name}" for name in methods[1:])
    groups = defaultdict(list)
    for row in out:
        groups[row["patient"]].append(row)
    values = np.array([[np.mean([row[name] for row in rows]) for name in methods]
                       for rows in groups.values()])
    draws = rng.integers(len(values), size=(3000, len(values)))
    metrics = values[draws].mean(axis=1)
    contrasts = {"texture_increment_given_position_shape": ("position_shape_texture", "position_shape"),
                 "ap_position_minus_chance": ("ap_position", "chance")}
    if args.joint_assignment:
        contrasts["joint_minus_independent_ap_position"] = ("joint_ap_position", "ap_position")
    report = {"protocol": "Leave one patient out on pooled CBIS-DDSM multifocal cases with weak metadata links",
              "intervals": "Patient bootstrap of fixed out-of-fold scores; no model refits",
              "audit": audit, "breasts": len(breasts), "patients": len(groups),
              "queries": sum(row["queries"] for row in out),
              "patient_mean_top1": dict(zip(methods, values.mean(axis=0).tolist())),
              "patient_bootstrap_95ci": dict(zip(methods, np.quantile(metrics, [0.025, 0.975], axis=0).T.tolist())),
              "original_split_counts": {split: sum(row["source_split"] == split for row in out)
                                        for split in ("train", "test")}}
    for name, (new, old) in contrasts.items():
        a, b = methods.index(new), methods.index(old)
        report[name] = {"difference": float((values[:, a] - values[:, b]).mean()),
                        "patient_bootstrap_95ci": np.quantile(metrics[:, a] - metrics[:, b],
                                                             [0.025, 0.975]).tolist()}
    suffix = "_joint" if args.joint_assignment else ""
    with Path(f"reports/scorer_cbis_multilesion_leave_patient_out{suffix}.json").open("x") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
