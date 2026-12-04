"""
R1 Revision — R1.6: Contrastive Learning Hyperparameter Sensitivity & Ablation Study
=====================================================================================
Directly addresses Reviewer #1 Comment 6:
"The hyperparameter choices for the contrastive methods, including the loss weights,
temperatures, margins, augmentation probabilities, and protocol-specific changes, are
insufficiently justified and appear to have been selected without a systematic validation
or ablation study."

Runs a clean 1D sensitivity / ablation grid on Multi-Subject (150 epochs, seed=42):
  - SupCon:  lambda in {0.01, 0.05*, 0.10, 0.25}  (at tau=0.07)
             tau    in {0.05, 0.07*, 0.20}        (at lambda=0.05)
  - Siamese: lambda in {0.05, 0.10, 0.30*, 0.50}  (at margin=0.6)
             margin in {0.3, 0.6*, 1.0}           (at lambda=0.30)
  - SimCLR:  lambda in {0.01, 0.05*, 0.10, 0.20}  (at p_aug=0.5, tau=0.4)
             p_aug  in {0.2, 0.5*, 0.8}           (at lambda=0.05, tau=0.4)
(* = paper default)

Outputs saved to `00-CodigoBeca/r1_revision_results/r1_6_contrastive_ablation.csv`.
"""

import os
import sys
import time
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")
for p in (SCRIPT_DIR, MODELS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from models.transformer2 import Model as TransformerModel, MultiHeadAttention
from models.supcon_loss import SupConLoss
from models.simclr__eeg_augmentations import EEGAugmentation
from models.simclr_loss import NTXentLoss
from models.siamese_loss import TripletLoss

MultiHeadAttention.scaled_dot_product_attention = (
    lambda self, Q, K, V, mask=None: F.scaled_dot_product_attention(Q, K, V)
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_PATH = os.path.join(SCRIPT_DIR, "data", "eeg_55_95_std.pth")
SPLIT_PATH = os.path.join(SCRIPT_DIR, "Splits-MultiSubject", "splits_multi_subject_table2.pth")
OUT_DIR = os.path.join(SCRIPT_DIR, "r1_revision_results")
os.makedirs(OUT_DIR, exist_ok=True)


def custom_augment(augmenter, x, p_aug=0.5):
    if torch.rand(1).item() < p_aug:
        x = augmenter.gaussian_noise(x)
    if torch.rand(1).item() < p_aug:
        x = augmenter.channel_mask(x)
    if torch.rand(1).item() < p_aug:
        x = augmenter.amplitude_scale(x)
    return x


def run_ablation_cfg(strategy, hp, X_tr, y_tr, X_va, y_va, X_te, y_te, epochs=150, batch_size=128, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    proj_dim = 128 if strategy in ("supcon", "simclr") else None
    model = TransformerModel(
        input_dim=128, d_model=128, num_heads=4, d_ff=512, num_layers=1,
        num_classes=40, dropout=0.4, proj_dim=proj_dim
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.95)

    lam = hp["lambda"]
    if strategy == "supcon":
        loss_fn = SupConLoss(temperature=hp["tau"])
    elif strategy == "simclr":
        augmenter = EEGAugmentation()
        loss_fn = NTXentLoss(temperature=hp["tau"], device=device).to(device)
        p_aug = hp["p_aug"]
    elif strategy == "siamese":
        loss_fn = TripletLoss(margin=hp["margin"]).to(device)

    N_tr = X_tr.size(0)
    best_va, best_te, best_ep = 0.0, 0.0, 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N_tr, device=device)
        for i in range(0, N_tr, batch_size):
            idx = perm[i:i + batch_size]
            if idx.size(0) < 2:
                continue
            inp, tgt = X_tr[idx], y_tr[idx]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if strategy == "supcon":
                    out, proj = model(inp, return_proj=True)
                    loss = F.cross_entropy(out, tgt) + lam * loss_fn(proj.float(), tgt)
                elif strategy == "simclr":
                    out = model(inp)
                    v1 = custom_augment(augmenter, inp, p_aug=p_aug)
                    v2 = custom_augment(augmenter, inp, p_aug=p_aug)
                    _, z1 = model(v1, return_proj=True)
                    _, z2 = model(v2, return_proj=True)
                    loss = F.cross_entropy(out, tgt) + lam * loss_fn(z1.float(), z2.float())
                elif strategy == "siamese":
                    emb = model.get_embedding(inp)
                    out = model.classifier(emb)
                    loss = F.cross_entropy(out, tgt) + lam * loss_fn(emb.float(), tgt)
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


def main():
    t0 = time.time()
    loaded = torch.load(DATA_PATH, weights_only=False)
    items = loaded["dataset"]
    sp = torch.load(SPLIT_PATH, weights_only=False)["splits"][0]

    def get_split(name):
        idx = [i for i in sp[name] if 450 <= items[i]["eeg"].size(1) <= 600]
        X = torch.stack([items[i]["eeg"].float().t()[20:460, :].contiguous() for i in idx], dim=0).to(device)
        y = torch.tensor([items[i]["label"] for i in idx], dtype=torch.long, device=device)
        return X, y

    X_tr, y_tr = get_split("train")
    X_va, y_va = get_split("val")
    X_te, y_te = get_split("test")

    configs = [
        # SupCon sweeps
        ("SupCon", "lambda_sweep", {"lambda": 0.01, "tau": 0.07}, False),
        ("SupCon", "default*",     {"lambda": 0.05, "tau": 0.07}, True),
        ("SupCon", "lambda_sweep", {"lambda": 0.10, "tau": 0.07}, False),
        ("SupCon", "lambda_sweep", {"lambda": 0.25, "tau": 0.07}, False),
        ("SupCon", "tau_sweep",    {"lambda": 0.05, "tau": 0.05}, False),
        ("SupCon", "tau_sweep",    {"lambda": 0.05, "tau": 0.20}, False),
        # Siamese Triplet sweeps
        ("Siamese", "lambda_sweep", {"lambda": 0.05, "margin": 0.6}, False),
        ("Siamese", "lambda_sweep", {"lambda": 0.10, "margin": 0.6}, False),
        ("Siamese", "default*",     {"lambda": 0.30, "margin": 0.6}, True),
        ("Siamese", "lambda_sweep", {"lambda": 0.50, "margin": 0.6}, False),
        ("Siamese", "margin_sweep", {"lambda": 0.30, "margin": 0.3}, False),
        ("Siamese", "margin_sweep", {"lambda": 0.30, "margin": 1.0}, False),
        # SimCLR sweeps
        ("SimCLR", "lambda_sweep", {"lambda": 0.01, "tau": 0.4, "p_aug": 0.5}, False),
        ("SimCLR", "default*",     {"lambda": 0.05, "tau": 0.4, "p_aug": 0.5}, True),
        ("SimCLR", "lambda_sweep", {"lambda": 0.10, "tau": 0.4, "p_aug": 0.5}, False),
        ("SimCLR", "lambda_sweep", {"lambda": 0.20, "tau": 0.4, "p_aug": 0.5}, False),
        ("SimCLR", "p_aug_sweep",  {"lambda": 0.05, "tau": 0.4, "p_aug": 0.2}, False),
        ("SimCLR", "p_aug_sweep",  {"lambda": 0.05, "tau": 0.4, "p_aug": 0.8}, False),
    ]

    rows = []
    out_csv = os.path.join(OUT_DIR, "r1_6_contrastive_ablation.csv")
    for strat_lbl, sweep, hp, is_def in configs:
        ts = time.time()
        va, te, ep = run_ablation_cfg(strat_lbl.lower(), hp, X_tr, y_tr, X_va, y_va, X_te, y_te, epochs=120)
        el = time.time() - ts
        hp_str = ", ".join(f"{k}={v}" for k, v in hp.items())
        print(f"[{strat_lbl:7s} | {sweep:12s} | {hp_str:30s}] VA={va:5.2f}% | TeA={te:5.2f}% (ep {ep:3d}) [{el:.1f}s]", flush=True)
        rows.append({
            "Strategy": strat_lbl,
            "Sweep": sweep,
            "Hyperparameters": hp_str,
            "Is_Paper_Default": is_def,
            "Val_Acc_%": round(va, 2),
            "Test_Acc_%": round(te, 2),
            "Best_Epoch": ep,
        })
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    print(f"\nSaved: {out_csv} (Total elapsed: {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
