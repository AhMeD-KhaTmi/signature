"""
Signature Verification Test Interface
=====================================
A GUI tool to load your own signature images and test verification.

Usage:
    python interface.py

Features:
    - Browse and load any two signature images from your dataset
    - Side-by-side image preview
    - Compute similarity score with one click
    - Batch test: select a folder of signatures and compare all pairs
    - Adjustable similarity threshold
"""

import os
import sys
import argparse
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import torch
import itertools

from model import SignatureEmbeddingNet, load_trained_model
from utils import load_image, compute_similarity


class SignatureVerificationApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Signature Verification Tester")
        self.root.geometry("960x720")
        self.root.configure(bg="#f0f0f0")
        self.root.resizable(True, True)

        # State
        self.img1_path = None
        self.img2_path = None
        self.threshold = 0.8

        # Load model once
        self.status_text = tk.StringVar(value="Loading model...")
        self._build_ui()
        self.root.after(100, self._load_model)

    def _load_model(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # If a trained checkpoint was provided via --checkpoint, use it
        if hasattr(self, '_checkpoint') and self._checkpoint and os.path.isfile(self._checkpoint):
            self.model, learned_thresh = load_trained_model(self._checkpoint, self.device)
            self.thresh_var.set(learned_thresh)
            self.status_text.set(f"Trained model loaded ({os.path.basename(self._checkpoint)}). Ready.")
        else:
            self.model = SignatureEmbeddingNet().to(self.device)
            self.model.eval()
            self.status_text.set("Model loaded (pretrained backbone). Ready.")

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        # Title
        title = tk.Label(self.root, text="Signature Verification Tester",
                         font=("Segoe UI", 18, "bold"), bg="#f0f0f0")
        title.pack(pady=(12, 4))

        # Status bar
        status = tk.Label(self.root, textvariable=self.status_text,
                          font=("Segoe UI", 9), fg="#555", bg="#f0f0f0")
        status.pack()

        # --- Threshold slider ---
        thresh_frame = tk.Frame(self.root, bg="#f0f0f0")
        thresh_frame.pack(pady=(6, 2))
        tk.Label(thresh_frame, text="Threshold:", font=("Segoe UI", 10),
                 bg="#f0f0f0").pack(side=tk.LEFT, padx=(0, 6))
        self.thresh_var = tk.DoubleVar(value=0.8)
        self.thresh_slider = tk.Scale(thresh_frame, from_=0.0, to=1.0,
                                       resolution=0.01, orient=tk.HORIZONTAL,
                                       variable=self.thresh_var, length=200,
                                       bg="#f0f0f0", highlightthickness=0)
        self.thresh_slider.pack(side=tk.LEFT)

        # --- Image panels ---
        panels = tk.Frame(self.root, bg="#f0f0f0")
        panels.pack(fill=tk.BOTH, expand=True, padx=20, pady=8)
        panels.columnconfigure(0, weight=1)
        panels.columnconfigure(1, weight=1)

        # Left panel
        left = tk.LabelFrame(panels, text="Signature 1", font=("Segoe UI", 11),
                              bg="#fff", padx=8, pady=8)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        self.img1_label = tk.Label(left, text="No image loaded",
                                    bg="#e8e8e8", width=44, height=12)
        self.img1_label.pack(fill=tk.BOTH, expand=True)

        self.path1_var = tk.StringVar(value="")
        tk.Label(left, textvariable=self.path1_var, font=("Segoe UI", 8),
                 fg="#666", bg="#fff", wraplength=380).pack(pady=(4, 0))

        btn1 = tk.Button(left, text="Browse Image...", command=self._browse_img1,
                          font=("Segoe UI", 10), cursor="hand2")
        btn1.pack(pady=6)

        # Right panel
        right = tk.LabelFrame(panels, text="Signature 2", font=("Segoe UI", 11),
                               bg="#fff", padx=8, pady=8)
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        self.img2_label = tk.Label(right, text="No image loaded",
                                    bg="#e8e8e8", width=44, height=12)
        self.img2_label.pack(fill=tk.BOTH, expand=True)

        self.path2_var = tk.StringVar(value="")
        tk.Label(right, textvariable=self.path2_var, font=("Segoe UI", 8),
                 fg="#666", bg="#fff", wraplength=380).pack(pady=(4, 0))

        btn2 = tk.Button(right, text="Browse Image...", command=self._browse_img2,
                          font=("Segoe UI", 10), cursor="hand2")
        btn2.pack(pady=6)

        # --- Action buttons ---
        actions = tk.Frame(self.root, bg="#f0f0f0")
        actions.pack(pady=6)

        self.compare_btn = tk.Button(actions, text="  Compare Signatures  ",
                                      command=self._compare, font=("Segoe UI", 12, "bold"),
                                      bg="#2196F3", fg="white", cursor="hand2",
                                      activebackground="#1976D2", activeforeground="white")
        self.compare_btn.pack(side=tk.LEFT, padx=8)

        self.batch_btn = tk.Button(actions, text="  Batch Test Folder  ",
                                    command=self._batch_test, font=("Segoe UI", 11),
                                    cursor="hand2")
        self.batch_btn.pack(side=tk.LEFT, padx=8)

        # --- Result area ---
        self.result_var = tk.StringVar(value="")
        self.result_label = tk.Label(self.root, textvariable=self.result_var,
                                      font=("Segoe UI", 14, "bold"), bg="#f0f0f0")
        self.result_label.pack(pady=(4, 0))

        self.detail_var = tk.StringVar(value="Load two signature images and click Compare.")
        tk.Label(self.root, textvariable=self.detail_var,
                 font=("Segoe UI", 10), fg="#555", bg="#f0f0f0").pack(pady=(0, 4))

        # --- Batch results (scrollable) ---
        self.batch_frame = tk.LabelFrame(self.root, text="Batch Results",
                                          font=("Segoe UI", 10), bg="#fff")
        # Hidden until batch test is run

        self.batch_tree = ttk.Treeview(self.batch_frame,
                                        columns=("img1", "img2", "score", "verdict"),
                                        show="headings", height=8)
        self.batch_tree.heading("img1", text="Image 1")
        self.batch_tree.heading("img2", text="Image 2")
        self.batch_tree.heading("score", text="Similarity")
        self.batch_tree.heading("verdict", text="Verdict")
        self.batch_tree.column("img1", width=220)
        self.batch_tree.column("img2", width=220)
        self.batch_tree.column("score", width=100, anchor="center")
        self.batch_tree.column("verdict", width=160, anchor="center")

        scrollbar = ttk.Scrollbar(self.batch_frame, orient="vertical",
                                   command=self.batch_tree.yview)
        self.batch_tree.configure(yscrollcommand=scrollbar.set)
        self.batch_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    # ------------------------------------------------------------------ Actions
    def _browse_img1(self):
        path = filedialog.askopenfilename(
            title="Select Signature Image 1",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
        if path:
            self.img1_path = path
            self.path1_var.set(os.path.basename(path))
            self._show_preview(path, self.img1_label)

    def _browse_img2(self):
        path = filedialog.askopenfilename(
            title="Select Signature Image 2",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
        if path:
            self.img2_path = path
            self.path2_var.set(os.path.basename(path))
            self._show_preview(path, self.img2_label)

    def _show_preview(self, path, label_widget):
        try:
            img = Image.open(path)
            img.thumbnail((360, 200))
            photo = ImageTk.PhotoImage(img)
            label_widget.configure(image=photo, text="")
            label_widget.image = photo  # keep reference
        except Exception as e:
            label_widget.configure(text=f"Preview error:\n{e}", image="")

    def _compare(self):
        if not self.img1_path or not self.img2_path:
            messagebox.showwarning("Missing Images",
                                   "Please load both signature images first.")
            return

        self.status_text.set("Computing embeddings...")
        self.root.update_idletasks()

        try:
            img1 = load_image(self.img1_path).to(self.device)
            img2 = load_image(self.img2_path).to(self.device)

            with torch.no_grad():
                emb1 = self.model(img1)
                emb2 = self.model(img2)

            score = float(compute_similarity(emb1, emb2))
            threshold = self.thresh_var.get()

            if score >= threshold:
                self.result_var.set(f"MATCH — Similarity: {score:.4f}")
                self.result_label.configure(fg="#2e7d32")
            else:
                self.result_var.set(f"NO MATCH — Similarity: {score:.4f}")
                self.result_label.configure(fg="#c62828")

            self.detail_var.set(
                f"Threshold: {threshold:.2f}  |  "
                f"{os.path.basename(self.img1_path)} vs "
                f"{os.path.basename(self.img2_path)}")
            self.status_text.set("Done.")

        except Exception as e:
            messagebox.showerror("Error", str(e))
            self.status_text.set("Error during comparison.")

    def _batch_test(self):
        folder = filedialog.askdirectory(title="Select folder with signature images")
        if not folder:
            return

        extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        files = sorted([
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if os.path.splitext(f)[1].lower() in extensions
        ])

        if len(files) < 2:
            messagebox.showwarning("Not enough images",
                                   "Folder must contain at least 2 images.")
            return

        self.status_text.set(f"Batch testing {len(files)} images...")
        self.root.update_idletasks()

        # Show batch results frame
        self.batch_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 12))
        self.batch_tree.delete(*self.batch_tree.get_children())

        threshold = self.thresh_var.get()

        # Pre-compute all embeddings
        embeddings = {}
        for f in files:
            try:
                img = load_image(f).to(self.device)
                with torch.no_grad():
                    emb = self.model(img)
                embeddings[f] = emb
            except Exception as e:
                print(f"Skipping {f}: {e}")

        # Compare all pairs
        match_count = 0
        total_pairs = 0
        for f1, f2 in itertools.combinations(embeddings.keys(), 2):
            score = float(compute_similarity(embeddings[f1], embeddings[f2]))
            verdict = "MATCH" if score >= threshold else "NO MATCH"
            if score >= threshold:
                match_count += 1
            total_pairs += 1

            self.batch_tree.insert("", "end", values=(
                os.path.basename(f1),
                os.path.basename(f2),
                f"{score:.4f}",
                verdict
            ))

        self.status_text.set(
            f"Batch done: {total_pairs} pairs — "
            f"{match_count} matches, {total_pairs - match_count} non-matches")


def main():
    parser = argparse.ArgumentParser(description="Signature Verification GUI")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to trained checkpoint (best_model.pth)")
    args = parser.parse_args()

    root = tk.Tk()
    app = SignatureVerificationApp(root)
    app._checkpoint = args.checkpoint  # pass to _load_model
    root.mainloop()


if __name__ == "__main__":
    main()
