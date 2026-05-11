# Signature Verification Test Project

A standalone, CPU-friendly project that validates signature verification using a Siamese-style neural network with cosine similarity.

## Features

- **Siamese Embedding Network** — ResNet18 backbone producing 128-dimensional signature embeddings
- **Cosine Similarity** — Compares signature embeddings to determine match/no-match
- **GUI Interface** — Browse your own signature images, compare pairs, or batch-test entire folders
- **CLI Test Script** — Quick automated test across 3 scenarios (same, rotated, different)
- **CPU-only** — No GPU required (GPU supported for training)
- **Training pipeline** — Fine-tune on your own genuine/forged dataset with contrastive loss
- **Evaluation** — FAR, FRR, accuracy, and threshold calibration
- **Portable checkpoint** — Train once, deploy anywhere

## Project Structure

```
signature_test/
├── model.py                  # Siamese embedding network (ResNet18 backbone)
├── utils.py                  # Image preprocessing + similarity computation
├── dataset.py                # Pair dataset loader (genuine/forged per writer)
├── train.py                  # Training script (contrastive loss, CUDA/CPU)
├── evaluate.py               # Evaluation script (FAR/FRR/accuracy)
├── test_signature.py         # CLI test script (3 automated test cases)
├── interface.py              # GUI test interface (tkinter)
├── generate_test_images.py   # Generates synthetic test signature images
├── requirements.txt          # Python dependencies
└── README.md
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 1.1 Recommended: use a project-local virtual environment (Windows)

```powershell
cd "C:\Users\user\test signature\signature_test"
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

This keeps dependencies isolated to this project.

### 2. Generate test images (optional)

If you don't have your own signature dataset:

```bash
python generate_test_images.py
```

This creates three synthetic images:
- `signature1.png` — Cursive-style signature
- `signature1_rotated.png` — Same signature rotated ~5°
- `signature2.png` — Completely different signature

## Usage

### Run the app (GUI)

```powershell
cd "C:\Users\user\test signature\signature_test"
.\.venv\Scripts\python.exe interface.py
```

If you are not using `.venv`, run:

```bash
python interface.py
```

### CLI Test (automated)

```bash
python test_signature.py
```

Using project-local `.venv` (recommended):

```powershell
cd "C:\Users\user\test signature\signature_test"
.\.venv\Scripts\python.exe test_signature.py
```

Runs 3 test cases and prints results:

| Case | Comparison | Expected |
|------|-----------|----------|
| 1 | Same image vs itself | Similarity ≈ 1.0 |
| 2 | Original vs rotated | High similarity (> 0.8) |
| 3 | Different signature | Lower similarity (< 0.8) |

### GUI Interface (interactive)

```bash
python interface.py
```

**Single Compare:**
1. Click **Browse Image** on each side to load two signatures from your dataset
2. Adjust the **Threshold** slider (default: 0.80)
3. Click **Compare Signatures** → see similarity score and MATCH / NO MATCH result

**Batch Test:**
1. Click **Batch Test Folder**
2. Select a folder containing signature images
3. All image pairs are compared automatically
4. Results appear in a scrollable table with scores and verdicts

## How It Works

1. **Preprocessing** — Images are converted to grayscale, resized to 224×224, and normalized
2. **Embedding** — A pretrained ResNet18 extracts features, followed by a fully connected layer producing a 128-dimensional vector
3. **Comparison** — Cosine similarity is computed between the two embedding vectors
4. **Decision** — If similarity ≥ threshold → MATCH, otherwise → NO MATCH

## Training on Your Own Dataset

### Dataset format

Organise your signatures into **one folder per writer/person**:

Place your writer folders inside the project's `data/signatures/` directory:

```
signature_test/
└── data/
    └── signatures/
        ├── signatures_1/
        │   ├── original_1_1.png
        │   ├── original_1_2.png
        │   ├── forgeries_1_1.png
        │   └── forgeries_1_2.png
        ├── signatures_2/
        │   ├── original_2_1.png
        │   └── forgeries_2_1.png
        ...
        └── signatures_55/
```

- Files starting with `original` → genuine signatures
- Files starting with `forgeries` → forged signatures
- Supported formats: PNG, JPG, JPEG, BMP, TIF, TIFF

### 1. Dry run (verify data)

```powershell
..\.venv\Scripts\python.exe train.py --dry-run
```

Prints writer split counts and pair totals — no training happens.  
(Uses `data/` by default. Override with `--data-root "C:\other\path"`.)

### 2. Train

```powershell
..\.venv\Scripts\python.exe train.py --epochs 20 --batch-size 16 --lr 0.0001
```

- Uses GPU (CUDA) automatically if available, otherwise CPU.
- Best checkpoint saved as `best_model.pth` with calibrated threshold.
- Contrastive loss with margin=1.0 (adjustable via `--margin`).

Full options: `python train.py --help`

### 3. Evaluate

```powershell
..\.venv\Scripts\python.exe evaluate.py --checkpoint best_model.pth
```

Prints FAR, FRR, accuracy, score distributions, and suggests an EER-like threshold.

### 4. Run with trained model

CLI test:
```powershell
..\.venv\Scripts\python.exe test_signature.py --checkpoint best_model.pth
```

GUI:
```powershell
..\.venv\Scripts\python.exe interface.py --checkpoint best_model.pth
```

The app will use trained weights and the learned threshold.

### 5. Deploy to another PC / project

Copy these files:
- `best_model.pth` (weights + threshold)
- `model.py` (model class)
- `utils.py` (preprocessing)
- `requirements.txt` (dependencies)

On the target machine:
```python
from model import load_trained_model
model, threshold = load_trained_model("best_model.pth")
```

## Important Notes

- The model uses **pretrained ImageNet weights** — it is **not** trained specifically on signatures
- This project validates the **pipeline structure**, **similarity logic**, and **CPU performance**
- For production accuracy, the network should be fine-tuned on a real signature dataset using contrastive or triplet loss
- Supported image formats: PNG, JPG, JPEG, BMP, TIF, TIFF

## Requirements

- Python 3.10+
- torch
- torchvision
- opencv-python
- numpy
- Pillow
- scikit-learn
