"""Patient-disjoint CBIS-DDSM lesion retrieval using provisional metadata links."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path("../semantic-mammo/data")
WORKSET = ROOT / "cbis_ddsm_workset"
LISTS = ROOT / "cbis_ddsm_raw/lists"
OUTPUT = Path("reports/scorer_cbis_lesion_retrieval_weak_labels.json")


def read_split(split):
    with (LISTS / f"mass_case_description_{split}_set.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def descriptors(name):
    with Image.open(WORKSET / "rois" / f"{name}.png") as image:
        roi = np.asarray(image, dtype=np.float32)
    with Image.open(WORKSET / "masks" / f"{name}.png") as image:
        mask = np.asarray(image) > 0
    if roi.shape != mask.shape or mask.sum() < 16:
        return None
    component_count, components, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if component_count > 2:
        mask = components == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    yy, xx = np.nonzero(mask)
    w, h = np.ptp(xx) + 1, np.ptp(yy) + 1
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
    area = float(mask.sum())
    shape = np.array([np.log(area), np.log(w / h), area / (w * h),
                      4 * np.pi * area / max(1, perimeter ** 2)])
    ring = (cv2.dilate(mask.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0) & ~mask
    ring &= roi > 0
    if ring.sum() < 16:
        return None
    low, high = np.percentile(roi[roi > 0], [5, 95])
    image = np.clip((roi - np.float32(low)) / np.float32(max(1, high - low)), 0, 1)
    gradient = cv2.magnitude(cv2.Sobel(image, cv2.CV_32F, 1, 0),
                             cv2.Sobel(image, cv2.CV_32F, 0, 1))
    texture = np.r_[np.percentile(image[mask], [10, 25, 50, 75, 90]),
                    np.percentile(image[ring], [10, 25, 50, 75, 90]),
                    image[mask].mean() - image[ring].mean(),
                    image[mask].std(), image[ring].std(),
                    np.percentile(gradient[mask], [25, 50, 75, 90]),
                    np.percentile(gradient[ring], [25, 50, 75, 90])]
    return shape, texture


def cohort(rows, excluded):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        patient, side, view = (row[key] for key in ("patient_id", "left or right breast", "image view"))
        if patient not in excluded:
            groups[patient, side][view].append(row)
    counts = defaultdict(int)
    pairs = []
    for (patient, side), views in groups.items():
        if len(views["CC"]) != 1 or len(views["MLO"]) != 1:
            continue
        counts["singleton_in_each_view"] += 1
        cc, mlo = views["CC"][0], views["MLO"][0]
        keys = ("abnormality id", "pathology", "breast_density")
        if any(cc[key] != mlo[key] for key in keys):
            counts["excluded_metadata_disagreement"] += 1
            continue
        names = [f"{patient}_{side}_{view}_mass_{cc['abnormality id']}" for view in ("CC", "MLO")]
        try:
            features = [descriptors(name) for name in names]
        except FileNotFoundError:
            features = [None]
        if any(feature is None for feature in features):
            counts["excluded_roi_or_mask"] += 1
            continue
        pairs.append({"patient": patient, "stratum": (side, cc["breast_density"], cc["pathology"]),
                      "cc": features[0], "mlo": features[1]})
    return pairs, dict(counts)


def candidates(pairs):
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair["stratum"]].append(pair)
    for query in pairs:
        pool = [pair for pair in groups[query["stratum"]] if pair["patient"] != query["patient"]]
        if len(pool) < 2:
            continue
        closest = sorted(pool, key=lambda row: abs(row["mlo"][0][0] - query["mlo"][0][0]))[:2]
        yield query, [query, *closest]


def comparisons(query, candidate):
    features = []
    for a, b in zip(query["cc"], candidate["mlo"]):
        features.append(np.r_[a, b, np.abs(a - b), a * b])
    return features


def rank_features(pairs):
    x, y, patients, size = [], [], [], []
    for query, group in candidates(pairs):
        patients.append(query["patient"])
        for row in group:
            x.append(np.concatenate(comparisons(query, row)))
            y.append(row is query)
            size.append(-abs(query["cc"][0][0] - row["mlo"][0][0]))
    return np.asarray(x), np.asarray(y), np.asarray(patients), np.asarray(size)


def within_breast(rows, models):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = row["patient_id"], row["left or right breast"]
        groups[key][row["image view"]][row["abnormality id"]] = row
    counts = defaultdict(list)
    for (patient, side), group in groups.items():
        ids = [key for key, cc in group["CC"].items() if key in group["MLO"]
               and cc["pathology"] == group["MLO"][key]["pathology"]]
        if len(ids) < 2:
            continue
        features = {}
        for key in ids:
            try:
                views = [descriptors(f"{patient}_{side}_{view}_mass_{key}") for view in ("CC", "MLO")]
            except FileNotFoundError:
                continue
            if all(view is not None for view in views):
                features[key] = {"cc": views[0], "mlo": views[1]}
        if len(features) < 2:
            continue
        for key, query in features.items():
            choices = list(features)
            x = np.vstack([np.concatenate(comparisons(query, features[choice])) for choice in choices])
            hits = {"chance": 1 / len(choices)}
            for name, (cols, scaler, fit) in models.items():
                scores = fit.decision_function(scaler.transform(x[:, cols]))
                winners = np.isclose(scores, scores.max(), rtol=0, atol=1e-8)
                hits[name] = float(winners[choices.index(key)] / winners.sum())
            counts[patient, side].append(hits)
    return {"breasts": len(counts), "patients": len({key[0] for key in counts}),
            "queries": sum(map(len, counts.values())),
            "breast_mean_top1": {name: float(np.mean([np.mean([r[name] for r in rows])
                                                     for rows in counts.values()]))
                                 for name in ("chance", *models)} if counts else {}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region-controls", action="store_true")
    parser.add_argument("--within-breast", action="store_true")
    parser.add_argument("--pooled-within-breast", action="store_true")
    args = parser.parse_args()
    train_rows, test_rows = (read_split(name) for name in ("train", "test"))
    test_patients = {row["patient_id"] for row in test_rows}
    overlap = test_patients & {row["patient_id"] for row in train_rows}
    if args.pooled_within_breast:
        views = defaultdict(lambda: defaultdict(set))
        pooled = train_rows + test_rows
        for row in pooled:
            key = row["patient_id"], row["left or right breast"]
            views[key][row["image view"]].add(row["abnormality id"])
        multi = {key[0] for key, group in views.items() if len(group["CC"] & group["MLO"]) >= 2}
        train, audit = cohort(pooled, multi)
        x, y, patients, _ = rank_features(train)
        models = {}
        for name, cols in (("shape", slice(0, 16)), ("shape_texture", slice(None))):
            scaler = StandardScaler().fit(x[:, cols])
            fit = LogisticRegression(C=0.01, class_weight="balanced", max_iter=500)
            fit.fit(scaler.transform(x[:, cols]), y)
            models[name] = (cols, scaler, fit)
        held = [row for row in pooled if row["patient_id"] in multi]
        if set(patients) & {row["patient_id"] for row in held}:
            raise ValueError("Patient overlap between singleton fit and multi-lesion evaluation")
        report = {"protocol": "Fit cross-patient singleton retrieval and transfer to within-breast matching",
                  "training_patients": len(set(patients)), "training_queries": len(patients),
                  "eligible_multilesion_patients_held_out": len(multi), "training_audit": audit,
                  "within_breast_exploratory": within_breast(held, models)}
        with OUTPUT.with_stem(f"{OUTPUT.stem}_pooled_transfer").open("x") as handle:
            json.dump(report, handle, indent=2)
        print(json.dumps(report, indent=2))
        return
    train, train_audit = cohort(train_rows, overlap)
    test, test_audit = cohort(test_rows, set())
    x_train, y_train, train_ids, _ = rank_features(train)
    x_test, y_test, test_ids, size = rank_features(test)
    if set(train_ids) & set(test_ids):
        raise ValueError("Patient overlap")
    report = {"labels": "Provisional same lesion: one mass per projection and matching abnormality ID, pathology and density",
              "candidates": "Three-way, across patients, same side/density/pathology; two nearest donors by MLO mask area",
              "train": {"audit": train_audit, "available_pairs": len(train), "queries": len(train_ids),
                        "overlapping_patients_removed": len(overlap)},
              "test": {"audit": test_audit, "available_pairs": len(test), "queries": len(test_ids),
                       "patients": len(set(test_ids))}, "chance": 1 / 3, "top1": {}}
    names = {"size": size}
    variants = [("shape", slice(0, 16)), ("shape_texture", slice(None))]
    if args.region_controls:
        for name, index in (("shape_lesion", [0, 1, 2, 3, 4, 11, 13, 14, 15, 16]),
                            ("shape_ring", [5, 6, 7, 8, 9, 12, 17, 18, 19, 20])):
            descriptor_size = 21
            shape_width = 16
            cols = [*range(shape_width),
                    *(shape_width + block * descriptor_size + i for block in range(4) for i in index)]
            variants.append((name, cols))
    models = {}
    for name, cols in variants:
        scaler = StandardScaler().fit(x_train[:, cols])
        fit = LogisticRegression(C=0.01, class_weight="balanced", max_iter=500)
        fit.fit(scaler.transform(x_train[:, cols]), y_train)
        names[name] = fit.decision_function(scaler.transform(x_test[:, cols]))
        models[name] = (cols, scaler, fit)
    clusters = [np.flatnonzero(test_ids == patient) for patient in np.unique(test_ids)]
    rng = np.random.default_rng(20261202)
    draws = [np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))])
             for _ in range(2000)]
    hits = {}
    for name, score in names.items():
        score = score.reshape(-1, 3)
        winners = np.isclose(score, score.max(axis=1, keepdims=True), rtol=0, atol=1e-8)
        hits[name] = (winners & y_test.reshape(-1, 3)).sum(axis=1) / winners.sum(axis=1)
        report["top1"][name] = {"value": float(hits[name].mean()),
                                "patient_bootstrap_95ci": np.quantile([hits[name][i].mean() for i in draws],
                                                                     [0.025, 0.975]).tolist()}
    contrasts = [("texture_minus_shape", "shape_texture", "shape")]
    if args.region_controls:
        contrasts.extend((("lesion_minus_ring", "shape_lesion", "shape_ring"),
                          ("lesion_minus_shape", "shape_lesion", "shape"),
                          ("ring_minus_shape", "shape_ring", "shape")))
    for name, new, old in contrasts:
        delta = hits[new] - hits[old]
        report[name] = {"difference": float(delta.mean()),
                        "patient_bootstrap_95ci": np.quantile([delta[i].mean() for i in draws],
                                                             [0.025, 0.975]).tolist()}
    suffix = "_regions" if args.region_controls else ""
    if args.within_breast:
        suffix += "_within_breast"
        report["within_breast_exploratory"] = within_breast(test_rows, models)
    output = OUTPUT.with_stem(f"{OUTPUT.stem}{suffix}")
    with output.open("x") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
