import argparse
import os
import torch
from model import SignatureEmbeddingNet, load_trained_model
from utils import load_image, compute_similarity

parser = argparse.ArgumentParser(description="Signature verification test")
parser.add_argument("--checkpoint", default=None,
                    help="Path to trained checkpoint (best_model.pth). "
                         "If omitted, uses default pretrained backbone.")
_args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if _args.checkpoint and os.path.isfile(_args.checkpoint):
    model, threshold = load_trained_model(_args.checkpoint, device)
    print(f"[info] Loaded trained checkpoint: {_args.checkpoint}  (threshold={threshold})")
else:
    model = SignatureEmbeddingNet().to(device)
    model.eval()
    threshold = 0.8

print("=" * 50)
print("SIGNATURE VERIFICATION TEST")
print("=" * 50)

# --- Case 1: Same image ---
print("\n[Case 1] Same image vs itself")
img1 = load_image("signature1.png")
img2 = load_image("signature1.png")

with torch.no_grad():
    emb1 = model(img1.to(device))
    emb2 = model(img2.to(device))

similarity = compute_similarity(emb1, emb2)
print(f"  Similarity score: {similarity:.4f}")
print(f"  Result: {'Likely same signature' if similarity > threshold else 'Likely different signature'}")

# --- Case 2: Slightly modified (rotated) ---
print("\n[Case 2] Original vs slightly rotated")
img1 = load_image("signature1.png")
img2 = load_image("signature1_rotated.png")

with torch.no_grad():
    emb1 = model(img1.to(device))
    emb2 = model(img2.to(device))

similarity = compute_similarity(emb1, emb2)
print(f"  Similarity score: {similarity:.4f}")
print(f"  Result: {'Likely same signature' if similarity > threshold else 'Likely different signature'}")

# --- Case 3: Completely different signature ---
print("\n[Case 3] Signature 1 vs completely different signature")
img1 = load_image("signature1.png")
img2 = load_image("signature2.png")

with torch.no_grad():
    emb1 = model(img1.to(device))
    emb2 = model(img2.to(device))

similarity = compute_similarity(emb1, emb2)
print(f"  Similarity score: {similarity:.4f}")
print(f"  Result: {'Likely same signature' if similarity > threshold else 'Likely different signature'}")

print("\n" + "=" * 50)
print("TEST COMPLETE")
print("=" * 50)
