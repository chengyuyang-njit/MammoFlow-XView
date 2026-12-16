from __future__ import annotations

import csv, random
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset


def load_mammogram(path: str, size: int, train: bool) -> torch.Tensor:
    with Image.open(path) as image:
        return preprocess_mammogram(image, size, train)


def canonicalize_mammogram(image: Image.Image) -> tuple[torch.Tensor, tuple[int, int], bool]:
    image = image.convert("L")
    x = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    x = x.reshape(image.height, image.width).float().div_(255)
    # Remove burned-in labels/borders before any resizing.
    x[: max(1, x.shape[0] // 12)] = 0
    x[-max(1, x.shape[0] // 30) :] = 0
    x[:, -max(1, x.shape[1] // 12) :] = 0
    mask = x > 0.02
    cols = mask.sum(0)
    edge = max(1, len(cols) // 5)
    flipped = bool(cols[-edge:].sum() > cols[:edge].sum())
    if flipped:
        x = x.flip(1)
    ys, xs = torch.where(x > 0.02)
    x0, y0 = 0, 0
    if len(xs):
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        x = x[y0:y1, x0:x1]
    return x, (x0, y0), flipped


def preprocess_mammogram(image: Image.Image, size: int, train: bool = False) -> torch.Tensor:
    x, _, _ = canonicalize_mammogram(image)
    return normalize_mammogram(x, size, train)


def normalize_mammogram(x: torch.Tensor, size: int, train: bool = False) -> torch.Tensor:
    x = F.interpolate(x[None, None], (size, size), mode="bilinear", align_corners=False)[0]
    if train:
        # Intensity perturbations are independent across views and reduce scanner shortcuts.
        x = (x * random.uniform(0.9, 1.1) + random.uniform(-0.03, 0.03)).clamp(0, 1)
    nonzero = x[x > 0.02]
    if len(nonzero):
        mean = nonzero.mean()
        std = nonzero.std(unbiased=nonzero.numel() > 1).clamp_min(1e-4)
        x = ((x - mean) / std).clamp(-5, 5) / 5
    return x


class ScorerPairDataset(Dataset):
    def __init__(
        self, csv_path: str | Path, split: str, size: int = 384,
        max_samples: int | None = None, border_width: int = 0,
    ) -> None:
        with Path(csv_path).open(newline="") as f:
            self.rows = [r for r in csv.DictReader(f) if r["scorer_split"] == split]
        if max_samples is not None:
            self.rows = self.rows[:max_samples]
        self.size, self.train = size, split == "train"
        self.border_width = border_width
        if not 0 <= 2 * border_width < size:
            raise ValueError("Border width must leave a nonempty center")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        r = self.rows[index]
        cc = load_mammogram(r["cc_path"], self.size, self.train)
        mlo = load_mammogram(r["mlo_path"], self.size, self.train)
        width = self.border_width
        if width:
            for image in (cc, mlo):
                image[..., :width, :] = 0
                image[..., -width:, :] = 0
                image[..., :, :width] = 0
                image[..., :, -width:] = 0
        return {
            "cc": cc,
            "mlo": mlo,
            "label": torch.tensor(float(r["label"])),
            "pair_id": r["pair_id"],
            "study_id": r["study_id"],
            "density": r["density"],
            "birads": r["birads"],
        }
