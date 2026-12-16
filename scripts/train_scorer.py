#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, sys, random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from mammoflow_xview.data import ScorerPairDataset
from mammoflow_xview.model import CrossViewScorer


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


@torch.no_grad()
def select_views(batch, device, ablation):
    cc, mlo = batch["cc"].to(device), batch["mlo"].to(device)
    if ablation == "cc_only":
        mlo = torch.zeros_like(mlo)
    elif ablation == "mlo_only":
        cc = torch.zeros_like(cc)
    return cc, mlo


def evaluate(model, loader, device, ablation):
    model.eval(); labels, scores, losses = [], [], []
    criterion = nn.BCEWithLogitsLoss()
    for batch in loader:
        y = batch["label"].to(device); cc, mlo = select_views(batch, device, ablation); z = model(cc, mlo)
        losses.append(criterion(z, y).item()); labels.extend(y.cpu().tolist()); scores.extend(z.cpu().tolist())
    y, z = np.asarray(labels), np.asarray(scores); p = 1 / (1 + np.exp(-z))
    return {"loss": float(np.mean(losses)), "auc": float(roc_auc_score(y, p)),
            "ap": float(average_precision_score(y, p)), "accuracy_0.5": float(accuracy_score(y, p >= .5))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pairs", required=True)
    ap.add_argument("--output", type=Path, required=True); ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8); ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-samples", type=int, default=None, help="Debug cap per split")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--border-width", type=int, default=0)
    ap.add_argument("--ablation", choices=["pair", "cc_only", "mlo_only"], default="pair")
    args = ap.parse_args(); torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = ScorerPairDataset(args.pairs, "train", args.size, args.max_samples, args.border_width)
    val = ScorerPairDataset(args.pairs, "val", args.size, args.max_samples, args.border_width)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=device.type=="cuda", generator=generator, worker_init_fn=seed_worker)
    val_loader = DataLoader(val, args.batch_size, num_workers=args.workers, pin_memory=device.type=="cuda")
    model = CrossViewScorer().to(device); optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(); args.output.mkdir(parents=True, exist_ok=True); best = -1.0
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    with (args.output / "metrics.jsonl").open("w") as log:
        for epoch in range(1, args.epochs + 1):
            model.train(); total = 0.0
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True); y = batch["label"].to(device)
                cc, mlo = select_views(batch, device, args.ablation)
                loss = criterion(model(cc, mlo), y)
                loss.backward(); optimizer.step(); total += loss.item()
            metrics = evaluate(model, val_loader, device, args.ablation); metrics.update(epoch=epoch, train_loss=total/len(train_loader))
            print(json.dumps(metrics), flush=True); log.write(json.dumps(metrics)+"\n"); log.flush()
            if metrics["auc"] > best:
                best = metrics["auc"]; torch.save({"model": model.state_dict(), "metrics": metrics}, args.output/"best.pt")


if __name__ == "__main__": main()
