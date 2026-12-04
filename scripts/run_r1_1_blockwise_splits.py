"""
R1 Revision — R1.1: Block-Wise & Stimulus-Disjoint Split Evaluation
====================================================================
Directly addresses Reviewer #1 Comment 1:
"The random trial-level splitting in the multi-subject and single-subject protocols
may allow strong temporal and block-specific dependencies to leak across training,
validation, and test sets, so the authors should provide block-wise or session-wise
evaluations to demonstrate that the reported gains are not inflated."

Evaluates Baseline Transformer (exact paper architecture & hyperparameters, 200 epochs,
55-95 Hz) under 3 splitting regimes for BOTH Single-Subject (Subjects 1-6) and Multi-Subject:
  1. Random Trial-Level Split (Original Paper Protocol)
  2. Contiguous-Index Block Split (Chronological / contiguous blocks per subject, no shuffling)
  3. Strict Image-Block Disjoint Split (Within each of the 40 classes, 50 ImageNet images
     are sorted by image ID and split into contiguous blocks: 34 Train / 8 Val / 8 Test.
     In Multi-Subject, NO test image is ever seen in train for ANY subject!)

Outputs saved to `00-CodigoBeca/r1_revision_results/r1_1_blockwise_splits.csv`.
"""

import os
import sys
import time
import random
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from models.transformer2 import Model as TransformerModel, MultiHeadAttention

MultiHeadAttention.scaled_dot_product_attention = (
    lambda self, Q, K, V, mask=None: F.scaled_dot_product_attention(Q, K, V)
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_PATH = os.path.join(SCRIPT_DIR, "data", "eeg_55_95_std.pth")
OUT_DIR = os.path.join(SCRIPT_DIR, "r1_revision_results")
os.makedirs(OUT_DIR, exist_ok=True)


def train_eval_transformer(X_tr, y_tr, X_va, y_va, X_te, y_te, epochs=200, batch_size=128, lr=0.001, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = TransformerModel(
        input_dim=128, d_model=128, num_heads=4, d_ff=512, num_layers=1,
        num_classes=40, dropout=0.4
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.95)

    N_tr = X_tr.size(0)
    best_va, best_te, best_ep = 0.0, 0.0, 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N_tr, device=device)
        for i in range(0, N_tr, batch_size):
            idx = perm[i:i + batch_size]
            if idx.size(0) < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(X_tr[idx])
                loss = F.cross_entropy(out, y_tr[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

        if ep >= 20 or ep == epochs:
            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                va_out = torch.cat([model(X_va[i:i + 256]) for i in range(0, X_va.size(0), 256)], dim=0)
                va_acc = (va_out.argmax(1) == y_va).float().mean().item() * 100.0
                if va_acc > best_va:
                    best_va = va_acc
                    best_ep = ep
                    te_out = torch.cat([model(X_te[i:i + 256]) for i in range(0, X_te.size(0), 256)], dim=0)
                    best_te = (te_out.argmax(1) == y_te).float().mean().item() * 100.0

    return best_va, best_te, best_ep


def build_image_block_sets(valid_items):
    """
    Groups unique image IDs per class, sorts them, and splits each class's 50 images
    into contiguous blocks: first 34 -> train, next 8 -> val, last 8 -> test.
    Guarantees 0 image overlap and contiguous block separation across ALL subjects.
    """
    class_to_imgs = defaultdict(set)
    for it in valid_items:
        class_to_imgs[it["label"]].add(it["image"])

    tr_imgs, va_imgs, te_imgs = set(), set(), set()
    for c, img_set in class_to_imgs.items():
        imgs = sorted(img_set)
        n = len(imgs)
        n_tr = int(round(n * 0.68))   # 34 of 50
        n_va = int(round(n * 0.16))   # 8 of 50
        tr_imgs.update(imgs[:n_tr])
        va_imgs.update(imgs[n_tr:n_tr + n_va])
        te_imgs.update(imgs[n_tr + n_va:])

    assert len(tr_imgs & va_imgs) == 0 and len(tr_imgs & te_imgs) == 0 and len(va_imgs & te_imgs) == 0
    return tr_imgs, va_imgs, te_imgs


def main():
    t0 = time.time()
    print("Loading eeg_55_95_std.pth...", flush=True)
    loaded = torch.load(DATA_PATH, weights_only=False)
    items = loaded["dataset"]

    # Pre-extract valid items and tensors on CPU
    valid_indices = [i for i, it in enumerate(items) if 450 <= it["eeg"].size(1) <= 600]
    valid_items = [items[i] for i in valid_indices]
    X_all = torch.stack([it["eeg"].float().t()[20:460, :].contiguous() for it in valid_items], dim=0)
    y_all = torch.tensor([it["label"] for it in valid_items], dtype=torch.long)
    s_all = torch.tensor([it["subject"] for it in valid_items], dtype=torch.long)
    img_all = np.array([it["image"] for it in valid_items])

    tr_imgs, va_imgs, te_imgs = build_image_block_sets(valid_items)
    print(f"Image-block partition: {len(tr_imgs)} train imgs, {len(va_imgs)} val imgs, {len(te_imgs)} test imgs", flush=True)

    rows = []

    def eval_indices(protocol, split_type, subject_lbl, idx_tr, idx_va, idx_te):
        ts = time.time()
        X_tr, y_tr = X_all[idx_tr].to(device), y_all[idx_tr].to(device)
        X_va, y_va = X_all[idx_va].to(device), y_all[idx_va].to(device)
        X_te, y_te = X_all[idx_te].to(device), y_all[idx_te].to(device)

        va_acc, te_acc, best_ep = train_eval_transformer(X_tr, y_tr, X_va, y_va, X_te, y_te, epochs=200, seed=42)
        el = time.time() - ts
        print(f"[{protocol:14s} | {split_type:22s} | {subject_lbl:6s}] "
              f"N=({len(idx_tr)}/{len(idx_va)}/{len(idx_te)}) | "
              f"VA={va_acc:5.2f}% | TeA={te_acc:5.2f}% (ep {best_ep}) [{el:.1f}s]", flush=True)
        rows.append({
            "Protocol": protocol,
            "Split_Type": split_type,
            "Subject": subject_lbl,
            "N_Train": len(idx_tr),
            "N_Val": len(idx_va),
            "N_Test": len(idx_te),
            "Val_Acc_%": round(va_acc, 2),
            "Test_Acc_%": round(te_acc, 2),
            "Best_Epoch": best_ep,
        })

    # =========================================================================
    # A. SINGLE-SUBJECT (Subjects 1-6)
    # =========================================================================
    print("\n--- A. SINGLE-SUBJECT: Random vs Contiguous-Block vs Image-Block ---", flush=True)
    for s in range(1, 7):
        s_mask = np.where(s_all.numpy() == s)[0]
        n_s = len(s_mask)

        # 1. Random Trial-Level Split (68 / 16 / 16 matching paper)
        rng = np.random.default_rng(42 + s)
        perm = rng.permutation(s_mask)
        n_tr = int(round(n_s * 0.68))
        n_va = int(round(n_s * 0.16))
        eval_indices("Single-Subject", "Random_Trial", f"Subj_{s}", perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:])

        # 2. Contiguous-Index Block Split (chronological contiguous slices, no shuffling)
        eval_indices("Single-Subject", "Contiguous_Block", f"Subj_{s}", s_mask[:n_tr], s_mask[n_tr:n_tr + n_va], s_mask[n_tr + n_va:])

        # 3. Strict Image-Block Disjoint Split (contiguous image IDs per class)
        ib_tr = [i for i in s_mask if img_all[i] in tr_imgs]
        ib_va = [i for i in s_mask if img_all[i] in va_imgs]
        ib_te = [i for i in s_mask if img_all[i] in te_imgs]
        eval_indices("Single-Subject", "Image_Block_Disjoint", f"Subj_{s}", ib_tr, ib_va, ib_te)

    # =========================================================================
    # B. MULTI-SUBJECT (All 6 subjects pooled)
    # =========================================================================
    print("\n--- B. MULTI-SUBJECT: Random vs Contiguous-Block vs Strict Image-Disjoint ---", flush=True)
    all_idx = np.arange(len(valid_items))

    # 1. Random Trial-Level Split (68 / 16 / 16)
    rng = np.random.default_rng(42)
    perm_all = rng.permutation(all_idx)
    n_tr_m = int(round(len(all_idx) * 0.68))
    n_va_m = int(round(len(all_idx) * 0.16))
    eval_indices("Multi-Subject", "Random_Trial", "All_6", perm_all[:n_tr_m], perm_all[n_tr_m:n_tr_m + n_va_m], perm_all[n_tr_m + n_va_m:])

    # 2. Contiguous-Block Split (each subject split contiguously 68/16/16, then pooled)
    cb_tr, cb_va, cb_te = [], [], []
    for s in range(1, 7):
        s_mask = np.where(s_all.numpy() == s)[0]
        n_s = len(s_mask)
        nt, nv = int(round(n_s * 0.68)), int(round(n_s * 0.16))
        cb_tr.extend(s_mask[:nt])
        cb_va.extend(s_mask[nt:nt + nv])
        cb_te.extend(s_mask[nt + nv:])
    eval_indices("Multi-Subject", "Contiguous_Block", "All_6", cb_tr, cb_va, cb_te)

    # 3. Strict Image-Block Disjoint Split (ZERO image overlap across ALL 6 subjects!)
    ib_tr_m = [i for i in all_idx if img_all[i] in tr_imgs]
    ib_va_m = [i for i in all_idx if img_all[i] in va_imgs]
    ib_te_m = [i for i in all_idx if img_all[i] in te_imgs]
    eval_indices("Multi-Subject", "Image_Block_Disjoint", "All_6", ib_tr_m, ib_va_m, ib_te_m)

    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "r1_1_blockwise_splits.csv")
    df.to_csv(out_csv, index=False)

    print("\n================ R1.1 SUMMARY TABLE ================", flush=True)
    summary = df.groupby(["Protocol", "Split_Type"])[["Val_Acc_%", "Test_Acc_%"]].agg(["mean", "std"])
    print(summary.to_string(), flush=True)
    print(f"\nSaved: {out_csv} (Total elapsed: {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
