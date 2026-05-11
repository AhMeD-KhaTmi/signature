"""
Signature Pair Dataset
======================
Builds balanced genuine/forged pairs from a folder-per-writer dataset.

Expected layout:
    data_root/
        001/            # writer folder (any name)
            original_1_1.png
            original_1_2.png
            ...
            forgeries_1_1.png
            forgeries_1_2.png
            ...
        002/
            ...

Pair types
----------
- Positive (label=1): two *original* images from the same writer.
- Negative (label=0): one *original* + one *forgeries* from the same writer.
"""

import os
import random
import itertools

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2
import torch
from torch.utils.data import Dataset
from torchvision import transforms

if hasattr(cv2, "setLogLevel"):
    try:
        cv2.setLogLevel(getattr(cv2, "LOG_LEVEL_ERROR", 2))
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------
train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    # Geometric augmentations
    transforms.RandomRotation(7),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    transforms.RandomPerspective(distortion_scale=0.05, p=0.3),
    transforms.RandomResizedCrop(224, scale=(0.88, 1.0), ratio=(0.95, 1.05)),
    # Photometric augmentations
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
    transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    # Random erasing simulates ink gaps / occlusion
    transforms.RandomErasing(p=0.15, scale=(0.02, 0.08)),
])

val_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _list_images(folder):
    return sorted(
        f for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTS
    )


def _split_originals_forgeries(folder):
    """Return (list[original_paths], list[forgery_paths]) inside *folder*."""
    originals, forgeries = [], []
    for fname in _list_images(folder):
        full = os.path.join(folder, fname)
        lower = fname.lower()
        if lower.startswith("original"):
            originals.append(full)
        elif lower.startswith("forgeries") or lower.startswith("forgery"):
            forgeries.append(full)
        # silently skip unrecognised filenames
    return originals, forgeries


def discover_writers(data_root):
    """Return sorted list of writer-folder absolute paths."""
    writers = []
    for name in sorted(os.listdir(data_root)):
        p = os.path.join(data_root, name)
        if os.path.isdir(p):
            writers.append(p)
    return writers


def writer_split(data_root, train_ratio=0.7, val_ratio=0.15, seed=42):
    """Split writer folders into train / val / test (by writer, no leakage)."""
    writers = discover_writers(data_root)
    rng = random.Random(seed)
    rng.shuffle(writers)
    n = len(writers)
    n_train = max(1, int(n * train_ratio))
    n_val = max(1, int(n * val_ratio))
    return writers[:n_train], writers[n_train:n_train + n_val], writers[n_train + n_val:]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class SignaturePairDataset(Dataset):
    """
    Generates balanced positive/negative pairs on-the-fly.

    Parameters
    ----------
    writer_folders : list[str]
        Absolute paths to writer directories.
    pairs_per_writer : int
        Number of positive + negative pairs to sample per writer per epoch.
    transform : torchvision transform
    """

    def __init__(self, writer_folders, pairs_per_writer=20, transform=None):
        super().__init__()
        self.transform = transform or val_transform
        self.pairs = []
        self._build_pairs(writer_folders, pairs_per_writer)

    # ---- pair construction ------------------------------------------------
    def _build_pairs(self, writer_folders, pairs_per_writer):
        for folder in writer_folders:
            originals, forgeries = _split_originals_forgeries(folder)
            n_pos = pairs_per_writer // 2
            n_neg = pairs_per_writer - n_pos

            # Positive pairs: original vs original
            if len(originals) >= 2:
                all_pos = list(itertools.combinations(originals, 2))
                random.shuffle(all_pos)
                for a, b in all_pos[:n_pos]:
                    self.pairs.append((a, b, 1))

            # Negative pairs: original vs forgery
            if originals and forgeries:
                all_neg = [(o, f) for o in originals for f in forgeries]
                random.shuffle(all_neg)
                for a, b in all_neg[:n_neg]:
                    self.pairs.append((a, b, 0))

        random.shuffle(self.pairs)

    # ---- Dataset interface ------------------------------------------------
    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        path_a, path_b, label = self.pairs[idx]
        img_a = self._load(path_a)
        img_b = self._load(path_b)
        return img_a, img_b, torch.tensor(label, dtype=torch.float32)

    def _load(self, path):
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        return self.transform(rgb)


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    root = sys.argv[1] if len(sys.argv) > 1 else "data"
    train_w, val_w, test_w = writer_split(root)
    print(f"Writers  — train: {len(train_w)}, val: {len(val_w)}, test: {len(test_w)}")

    ds = SignaturePairDataset(train_w, pairs_per_writer=20, transform=train_transform)
    print(f"Train pairs: {len(ds)}")
    pos = sum(1 for _, _, l in ds.pairs if l == 1)
    neg = len(ds) - pos
    print(f"  positive: {pos}  negative: {neg}")

    if len(ds) > 0:
        a, b, lbl = ds[0]
        print(f"  sample shapes: {a.shape}, {b.shape}, label={lbl.item()}")
