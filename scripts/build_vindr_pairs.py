#!/usr/bin/env python3
"""Build one CC/MLO row per VinDr breast without crossing official splits."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strict", action="store_true", help="Fail on missing/duplicate views")
    return parser.parse_args()


def resolve_image(root: Path, study_id: str, image_id: str) -> Path | None:
    for suffix in (".png", ".jpg", ".jpeg", ".dicom", ".dcm"):
        path = root / study_id / f"{image_id}{suffix}"
        if path.is_file():
            return path.resolve()
    return None


def main() -> None:
    args = parse_args()
    breasts: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    with args.annotations.open(newline="") as source:
        for row in csv.DictReader(source):
            view = row["view_position"].upper()
            if view in {"CC", "MLO"}:
                breasts[(row["study_id"], row["laterality"].upper())].append(row)

    output_rows = []
    rejected = []
    for (study_id, laterality), rows in sorted(breasts.items()):
        by_view = defaultdict(list)
        for row in rows:
            by_view[row["view_position"].upper()].append(row)
        if len(by_view["CC"]) != 1 or len(by_view["MLO"]) != 1:
            rejected.append((study_id, laterality, "non_unique_view"))
            continue
        cc, mlo = by_view["CC"][0], by_view["MLO"][0]
        if cc["split"] != mlo["split"]:
            rejected.append((study_id, laterality, "split_mismatch"))
            continue
        cc_path = resolve_image(args.image_root, study_id, cc["image_id"])
        mlo_path = resolve_image(args.image_root, study_id, mlo["image_id"])
        if cc_path is None or mlo_path is None:
            rejected.append((study_id, laterality, "missing_image"))
            continue
        output_rows.append(
            {
                "pair_id": f"{study_id}_{laterality}",
                "study_id": study_id,
                "laterality": laterality,
                "split": cc["split"],
                "density": cc["breast_density"],
                "birads": cc["breast_birads"],
                "cc_image_id": cc["image_id"],
                "mlo_image_id": mlo["image_id"],
                "cc_path": str(cc_path),
                "mlo_path": str(mlo_path),
            }
        )

    if args.strict and rejected:
        raise RuntimeError(f"Rejected {len(rejected)} breasts; examples: {rejected[:5]}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(output_rows[0]) if output_rows else []
    with args.output.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"wrote {len(output_rows)} pairs to {args.output}; rejected {len(rejected)}")


if __name__ == "__main__":
    main()

