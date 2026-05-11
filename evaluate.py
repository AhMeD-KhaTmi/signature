"""
Evaluate a trained signature verification checkpoint
=====================================================

Usage
-----
    python evaluate.py --data-root path/to/dataset --checkpoint best_model.pth

Prints:
    - Cosine-similarity distributions for genuine vs forged pairs
    - FAR / FRR / Accuracy at the checkpoint's stored threshold
    - Suggested alternative threshold (EER-like)
"""

import argparse
import os

import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity as cos_sim
from torch.utils.data import DataLoader

from model import SignatureEmbeddingNet
from dataset import SignaturePairDataset, writer_split, val_transform


def evaluate(model, loader, device, threshold):
    """Return per-pair scores, labels, and aggregate metrics."""
    scores, labels = [], []
    model.eval()
    with torch.no_grad():
        for img_a, img_b, lbl in loader:
            img_a, img_b = img_a.to(device), img_b.to(device)
            e1 = model(img_a).cpu().numpy()
            e2 = model(img_b).cpu().numpy()
            for i in range(len(lbl)):
                s = cos_sim(e1[i:i + 1], e2[i:i + 1])[0][0]
                scores.append(s)
                labels.append(lbl[i].item())

    scores = np.array(scores)
    labels = np.array(labels)

    preds = (scores >= threshold).astype(float)

    tp = ((preds == 1) & (labels == 1)).sum()
    tn = ((preds == 0) & (labels == 0)).sum()
    fp = ((preds == 1) & (labels == 0)).sum()
    fn = ((preds == 0) & (labels == 1)).sum()

    n_pos = max((labels == 1).sum(), 1)
    n_neg = max((labels == 0).sum(), 1)

    accuracy = (tp + tn) / len(labels) if len(labels) else 0
    far = fp / n_neg          # False Accept Rate
    frr = fn / n_pos          # False Reject Rate

    return {
        "scores": scores,
        "labels": labels,
        "threshold": threshold,
        "accuracy": accuracy,
        "far": far,
        "frr": frr,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "n_genuine_pairs": int(n_pos),
        "n_forged_pairs": int(n_neg),
    }


def find_eer_threshold(scores, labels):
    best_t, best_diff = 0.5, 1.0
    for t in np.arange(0.0, 1.01, 0.01):
        preds = (scores >= t).astype(float)
        far = ((preds == 1) & (labels == 0)).sum() / max((labels == 0).sum(), 1)
        frr = ((preds == 0) & (labels == 1)).sum() / max((labels == 1).sum(), 1)
        if abs(far - frr) < best_diff:
            best_diff = abs(far - frr)
            best_t = t
    return round(float(best_t), 2)


def main():
    parser = argparse.ArgumentParser(description="Evaluate signature checkpoint")
    parser.add_argument("--data-root", default="data/signatures")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pairs-per-writer", type=int, default=20)
    parser.add_argument("--split", choices=["val", "test"], default="test",
                        help="Which split to evaluate on (default: test)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    threshold = ckpt.get("threshold", 0.80)
    print(f"[checkpoint] epoch={ckpt.get('epoch','?')}, "
          f"val_loss={ckpt.get('best_val_loss','?')}, threshold={threshold}")

    model = SignatureEmbeddingNet().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Build dataset for chosen split
    train_w, val_w, test_w = writer_split(args.data_root)
    writers = val_w if args.split == "val" else test_w
    ds = SignaturePairDataset(writers, pairs_per_writer=args.pairs_per_writer, transform=val_transform)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"[data]  {args.split} writers: {len(writers)}, pairs: {len(ds)}")

    if len(ds) == 0:
        print("No pairs to evaluate. Check --data-root and split sizes.")
        return

    # Evaluate
    res = evaluate(model, loader, device, threshold)

    # Score distributions
    gen_scores = res["scores"][res["labels"] == 1]
    forg_scores = res["scores"][res["labels"] == 0]
    print(f"\n--- Score distributions ---")
    if len(gen_scores):
        print(f"Genuine  pairs ({len(gen_scores):4d}): "
              f"mean={gen_scores.mean():.4f}  std={gen_scores.std():.4f}  "
              f"min={gen_scores.min():.4f}  max={gen_scores.max():.4f}")
    if len(forg_scores):
        print(f"Forged   pairs ({len(forg_scores):4d}): "
              f"mean={forg_scores.mean():.4f}  std={forg_scores.std():.4f}  "
              f"min={forg_scores.min():.4f}  max={forg_scores.max():.4f}")

    print(f"\n--- Metrics @ threshold={threshold} ---")
    print(f"Accuracy : {res['accuracy']:.4f}")
    print(f"FAR      : {res['far']:.4f}")
    print(f"FRR      : {res['frr']:.4f}")
    print(f"TP={res['tp']}  TN={res['tn']}  FP={res['fp']}  FN={res['fn']}")

    # Suggest EER threshold
    eer_t = find_eer_threshold(res["scores"], res["labels"])
    print(f"\n[suggestion] EER-like threshold on {args.split} set: {eer_t}")


if __name__ == "__main__":
    main()
