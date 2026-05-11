"""
Training script for Signature Verification (Siamese + Contrastive Loss)
=======================================================================

Usage
-----
    python train.py --data-root path/to/dataset
    python train.py --data-root path/to/dataset --epochs 30 --batch-size 32
    python train.py --data-root path/to/dataset --dry-run   # just count data

The trained checkpoint is saved as ``best_model.pth`` and includes:
    - model_state_dict
    - threshold  (calibrated on validation set)
    - epoch
    - best_val_loss
"""

import argparse
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import SignatureEmbeddingNet
from dataset import (
    SignaturePairDataset,
    writer_split,
    train_transform,
    val_transform,
)


# ---------------------------------------------------------------------------
# Contrastive loss
# ---------------------------------------------------------------------------
class ContrastiveLoss(nn.Module):
    """
    label = 1  → same signer   (pull together)
    label = 0  → different      (push apart beyond margin)
    """

    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, emb1, emb2, label):
        dist = F.pairwise_distance(emb1, emb2)                 # euclidean
        pos_loss = label * dist.pow(2)                          # same: minimise
        neg_loss = (1 - label) * F.relu(self.margin - dist).pow(2)  # diff: push
        return (pos_loss + neg_loss).mean()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def calibrate_threshold(model, val_loader, device):
    """Pick threshold that minimises |FAR - FRR| on the validation set."""
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim
    import numpy as np

    scores, labels = [], []
    model.eval()
    with torch.no_grad():
        for img_a, img_b, lbl in val_loader:
            img_a, img_b = img_a.to(device), img_b.to(device)
            e1 = model(img_a).cpu().numpy()
            e2 = model(img_b).cpu().numpy()
            for i in range(len(lbl)):
                s = cos_sim(e1[i:i+1], e2[i:i+1])[0][0]
                scores.append(s)
                labels.append(lbl[i].item())

    scores = np.array(scores)
    labels = np.array(labels)

    best_t, best_err = 0.5, 1.0
    for t in np.arange(0.0, 1.01, 0.01):
        preds = (scores >= t).astype(float)
        far = ((preds == 1) & (labels == 0)).sum() / max((labels == 0).sum(), 1)
        frr = ((preds == 0) & (labels == 1)).sum() / max((labels == 1).sum(), 1)
        err = abs(far - frr)
        if err < best_err:
            best_err = err
            best_t = t
    return round(float(best_t), 2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train signature verification model")
    parser.add_argument("--data-root", default="data/signatures", help="Root folder with writer sub-folders (default: data/signatures/)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--margin", type=float, default=1.0, help="Contrastive loss margin")
    parser.add_argument("--pairs-per-writer", type=int, default=20)
    parser.add_argument("--output", default="best_model.pth", help="Checkpoint path")
    parser.add_argument("--dry-run", action="store_true", help="Only print dataset stats, no training")
    args = parser.parse_args()

    # Device -----------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    # Data -------------------------------------------------------------
    train_w, val_w, test_w = writer_split(args.data_root)
    print(f"[split]  writers — train: {len(train_w)}, val: {len(val_w)}, test: {len(test_w)}")

    train_ds = SignaturePairDataset(train_w, pairs_per_writer=args.pairs_per_writer, transform=train_transform)
    val_ds   = SignaturePairDataset(val_w,   pairs_per_writer=args.pairs_per_writer, transform=val_transform)
    test_ds  = SignaturePairDataset(test_w,  pairs_per_writer=args.pairs_per_writer, transform=val_transform)

    print(f"[pairs]  train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")

    if args.dry_run:
        print("[dry-run] done — no training performed.")
        return

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # Model / optim ----------------------------------------------------
    model = SignatureEmbeddingNet().to(device)
    criterion = ContrastiveLoss(margin=args.margin)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)

    best_val_loss = float("inf")

    # Train loop -------------------------------------------------------
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        t0 = time.time()

        for img_a, img_b, label in train_loader:
            img_a, img_b, label = img_a.to(device), img_b.to(device), label.to(device)

            emb1 = model(img_a)
            emb2 = model(img_b)
            loss = criterion(emb1, emb2, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * img_a.size(0)

        scheduler.step()
        train_loss = running_loss / len(train_ds)

        # Validation ---------------------------------------------------
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for img_a, img_b, label in val_loader:
                img_a, img_b, label = img_a.to(device), img_b.to(device), label.to(device)
                emb1 = model(img_a)
                emb2 = model(img_b)
                loss = criterion(emb1, emb2, label)
                val_loss += loss.item() * img_a.size(0)
        val_loss /= max(len(val_ds), 1)

        elapsed = time.time() - t0
        tag = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Calibrate threshold on val set
            threshold = calibrate_threshold(model, val_loader, device)
            torch.save({
                "model_state_dict": model.state_dict(),
                "threshold": threshold,
                "epoch": epoch,
                "best_val_loss": best_val_loss,
            }, args.output)
            tag = f"  ** saved (threshold={threshold})"

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"train_loss: {train_loss:.4f} | "
            f"val_loss: {val_loss:.4f} | "
            f"{elapsed:.1f}s{tag}"
        )

    print(f"\n[done] Best val loss: {best_val_loss:.4f}")
    print(f"[done] Checkpoint: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
