"""Compare three-way same-side retrieval with density and harder matching."""
import argparse
import csv
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from evaluate_retrieval import CrossViewScorer, RetrievalPairs
from mammoflow_xview.data import preprocess_mammogram
from refine_official_emd import score_key
from train_scorer import select_views


@lru_cache(maxsize=None)
def foreground(path):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L").resize((192, 192), Image.Resampling.BOX))
    return float((pixels[16:-6, :-16] > 5).mean())


def read(name):
    with Path(f"data/{name}.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def make_tasks():
    rows = [row for row in read("vindr_candidate_pairs") if row["scorer_split"] == "val"]
    positives = {row["pair_id"]: row for row in rows if row["label"] == "1"}
    scores = {row["key"]: float(row["official_emd"]) for row in read("vindr_official_emd_cache")}
    negatives = defaultdict(list)
    for row in rows:
        query = positives[row["pair_id"]]
        donor = positives[row["source_pair_id"]]
        if (row["label"] == "0" and query["study_id"] != donor["study_id"]
                and query["laterality"] == donor["laterality"] and query["density"] == donor["density"]):
            negatives[row["pair_id"]].append(row)
    rng = np.random.default_rng(20261202)
    tasks = []
    query_studies = {}
    for pair_id, query in positives.items():
        group = negatives[pair_id]
        pool = [row for row in positives.values() if row["study_id"] != query["study_id"]
                and row["density"] == query["density"] and row["laterality"] == query["laterality"]]
        if len(group) < 2 or len(pool) < 2:
            continue
        area = foreground(query["mlo_path"])
        emd = scores[score_key(query)]
        emd_gaps = [abs(scores[score_key(row)] - emd) for row in group]
        area_gaps = [abs(foreground(row["mlo_path"]) - area) for row in group]
        rank_sum = np.argsort(np.argsort(emd_gaps, kind="stable"), kind="stable")
        rank_sum += np.argsort(np.argsort(area_gaps, kind="stable"), kind="stable")
        hard = [group[i] for i in np.argsort(rank_sum, kind="stable")[:2]]
        easy = [pool[i] for i in rng.choice(len(pool), 2, replace=False)]
        query_studies[pair_id] = query["study_id"]
        for name, candidates in (("density_side", easy), ("emd_area", hard)):
            for row in [query, *candidates]:
                tasks.append({"query": f"{name}:{pair_id}", "candidate": row["mlo_path"],
                              "correct": row is query, "cc_path": query["cc_path"],
                              "mlo_path": row["mlo_path"]})
    return tasks, query_studies


def make_external_tasks(manifest, image_root, match_area, area_function=foreground):
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    breasts = defaultdict(lambda: defaultdict(list))
    for row in rows:
        path = image_root / f"{row['name']}.png"
        if path.is_file() and row["view"] in ("cc", "mlo"):
            breasts[row["patient_id"], row["side"]][row["view"]].append((row["breast density"], str(path)))
    paired = {}
    for key, views in breasts.items():
        if not views["cc"] or not views["mlo"]:
            continue
        density, cc = min(views["cc"])
        mlo_density, mlo = min(views["mlo"])
        if density == mlo_density and density in {"1", "2", "3", "4"}:
            paired[key] = (density, cc, mlo)
    rng = np.random.default_rng(20261202)
    tasks, studies = [], {}
    for (patient, side), (density, cc, mlo) in paired.items():
        pool = [other_mlo for (donor, donor_side), (other_density, _, other_mlo) in paired.items()
                if donor != patient and donor_side == side and other_density == density]
        if len(pool) < 2:
            continue
        key = f"{patient}_{side}"
        studies[key] = patient
        if match_area:
            area = area_function(mlo)
            candidates = sorted(pool, key=lambda path: (abs(area_function(path) - area), path))[:2]
            condition = "density_side_area"
        else:
            candidates = rng.choice(pool, 2, replace=False)
            condition = "density_side"
        for candidate in [mlo, *candidates]:
            tasks.append({"query": f"{condition}:{key}", "candidate": str(candidate),
                          "correct": candidate == mlo, "cc_path": cc, "mlo_path": str(candidate)})
    return tasks, studies


@lru_cache(maxsize=64)
def native_grayscale(path):
    with Image.open(path) as source:
        pixels = np.asarray(source).astype(np.float32)
    positive = pixels[pixels > 0]
    scale = max(1, float(np.percentile(positive, 99.5))) if positive.size else 1
    return Image.fromarray(np.rint(np.clip(pixels / scale, 0, 1) * 255).astype(np.uint8))


@lru_cache(maxsize=None)
def native_foreground(path):
    pixels = np.asarray(native_grayscale(path).resize((192, 192), Image.Resampling.BOX))
    return float((pixels[16:-6, :-16] > 5).mean())


class NativeDepthRetrievalPairs(RetrievalPairs):
    """Apply the frozen scorer to CBIS images without clipping 16-bit pixels."""

    @staticmethod
    @lru_cache(maxsize=64)
    def load(path, size):
        return preprocess_mammogram(native_grayscale(path), size)

    def __getitem__(self, index):
        task = self.tasks[index]
        return {"cc": self.load(task["cc_path"], self.size),
                "mlo": self.load(task["mlo_path"], self.size),
                "query": task["query"], "candidate": task["candidate"], "correct": task["correct"]}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-manifest", type=Path)
    parser.add_argument("--external-images", type=Path)
    parser.add_argument("--external-match-area", action="store_true")
    parser.add_argument("--external-native-depth", action="store_true")
    parser.add_argument("--external-native-area", action="store_true")
    args = parser.parse_args()
    if bool(args.external_manifest) != bool(args.external_images):
        parser.error("The external manifest and image directory must be supplied together")
    if (args.external_match_area or args.external_native_depth) and not args.external_manifest:
        parser.error("External controls require an external manifest")
    if args.external_native_area and not (args.external_match_area and args.external_native_depth):
        parser.error("Native-depth area matching requires both external area and native-depth options")
    if args.external_manifest:
        area_function = native_foreground if args.external_native_area else foreground
        tasks, studies = make_external_tasks(args.external_manifest, args.external_images,
                                            args.external_match_area, area_function)
        conditions = ("density_side_area",) if args.external_match_area else ("density_side",)
        output = "scorer_cbis_ddsm_external_retrieval" + ("_area" if args.external_match_area else "")
        if args.external_native_depth:
            output += "_native_depth"
        if args.external_native_area:
            output += "_rematched"
        cohort = "CBIS-DDSM mass workset test split"
    else:
        tasks, studies = make_tasks()
        conditions = ("density_side", "emd_area")
        output = "scorer_hard_retrieval_validation"
        cohort = "VinDr scorer validation"
    print(f"{len(studies)} eligible queries, {len(tasks)} comparisons", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = NativeDepthRetrievalPairs if args.external_native_depth else RetrievalPairs
    loader = DataLoader(dataset(tasks, 384), batch_size=32, num_workers=6)
    checkpoints = {"pair": "spatial_xview_seed42", "cc_only": "cc_only_seed42",
                   "mlo_only": "mlo_only_seed42"}
    models = {}
    for name, checkpoint in checkpoints.items():
        model = CrossViewScorer().to(device)
        state = torch.load(f"runs/scorer/{checkpoint}/best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        models[name] = model.eval()
    scored = {name: defaultdict(list) for name in models}
    for batch in loader:
        for name, model in models.items():
            logits = model(*select_views(batch, device, name)).cpu().tolist()
            for query, correct, logit in zip(batch["query"], batch["correct"].tolist(), logits):
                scored[name][query].append((correct, logit))
    groups = defaultdict(list)
    for i, study in enumerate(studies.values()):
        groups[study].append(i)
    cluster = [np.array(indices) for indices in groups.values()]
    rng = np.random.default_rng(20261202)
    draws = [np.concatenate([cluster[i] for i in rng.integers(len(cluster), size=len(cluster))])
             for _ in range(2000)]
    report = {"cohort": cohort, "queries": len(studies), "studies": len(cluster),
              "native_depth_percentile_scaling": args.external_native_depth,
              "native_depth_area_matching": args.external_native_area,
              "chance": 1 / 3, "conditions": {}}
    for condition in conditions:
        hits = {}
        for name in models:
            values = []
            for key in studies:
                rows = scored[name][f"{condition}:{key}"]
                best = max(logit for _, logit in rows)
                ties = [correct for correct, logit in rows if abs(logit - best) <= 1e-6]
                values.append(sum(ties) / len(ties))
            hits[name] = np.asarray(values)
        report["conditions"][condition] = {"top1": {name: float(values.mean()) for name, values in hits.items()}}
        for name in ("mlo_only", "cc_only"):
            delta = hits["pair"] - hits[name]
            report["conditions"][condition][f"pair_minus_{name}"] = {
                "difference": float(delta.mean()),
                "paired_study_bootstrap_95ci": np.quantile([delta[i].mean() for i in draws], [0.025, 0.975]).tolist(),
            }
    with Path(f"reports/{output}.json").open("x") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
