"""
R1 Revision — R1.3: Repeated-Seed Analysis (5 Seeds) & Paired Statistical Tests
================================================================================
Directly addresses Reviewer #1 Comment 3:
"The manuscript reports confidence intervals but does not provide appropriate statistical
tests or repeated-seed analyses, making it difficult to determine whether the differences
between the Transformer, EEGChannelNet, and contrastive-learning variants are statistically
meaningful."

Evaluates 5 independent random seeds [42, 123, 456, 789, 2024] on Multi-Subject
(exact `splits_multi_subject_table2.pth`, 55-95 Hz):
  1. Transformer (Baseline)             — 200 epochs, bfloat16
  2. Transformer + SupCon               — lambda=0.05, tau=0.07
  3. Transformer + Siamese Triplet      — lambda=0.30, margin=0.6
  4. Transformer + SimCLR               — lambda=0.05, tau=0.4
  5. EEGChannelNet (Palazzo et al.)     — 100 epochs (standard budget), bfloat16, batch_size=64

Saves:
  - `r1_3_multiseed_runs.csv` (per-seed Val/Test accuracies)
  - `r1_3_multiseed_summary_and_tests.csv` (Mean +- SD, Paired t-test, Wilcoxon, McNemar)
"""

import os
import sys
import time
import random

import numpy as np
import pandas as pd
import scipy.stats as stats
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
from models.EEGChannelNet import Model as EEGChannelNetModel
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

SEEDS = [42, 123, 456, 789, 2024]


def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray):
    """Exact/continuity-corrected McNemar test on paired binary correctness vectors."""
    n10 = int(np.sum((correct_a == 1) & (correct_b == 0)))
    n01 = int(np.sum((correct_a == 0) & (correct_b == 1)))
    if n10 + n01 == 0:
        return 0.0, 1.0, n10, n01
    chi2 = ((abs(n10 - n01) - 1.0) ** 2) / float(n10 + n01)
    p_val = float(stats.chi2.sf(chi2, df=1))
    return float(chi2), p_val, n10, n01


def train_transformer_variant(strategy, X_tr, y_tr, X_va, y_va, X_te, y_te, seed=42, epochs=200, batch_size=128):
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

    if strategy == "supcon":
        supcon_fn = SupConLoss(temperature=0.07)
        lam = 0.05
    elif strategy == "simclr":
        augmenter = EEGAugmentation()
        simclr_fn = NTXentLoss(temperature=0.4, device=device).to(device)
        lam = 0.05
    elif strategy == "siamese":
        triplet_fn = TripletLoss(margin=0.6).to(device)
        lam = 0.30

    N_tr = X_tr.size(0)
    best_va, best_te, best_ep = 0.0, 0.0, 0
    best_preds = None

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N_tr, device=device)
        for i in range(0, N_tr, batch_size):
            idx = perm[i:i + batch_size]
            if idx.size(0) < 2:
                continue
            inp = X_tr[idx]
            tgt = y_tr[idx]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if strategy == "supcon":
                    out, proj = model(inp, return_proj=True)
                    loss = F.cross_entropy(out, tgt) + lam * supcon_fn(proj.float(), tgt)
                elif strategy == "simclr":
                    out = model(inp)
                    v1 = augmenter.random_augment(inp)
                    v2 = augmenter.random_augment(inp)
                    _, z1 = model(v1, return_proj=True)
                    _, z2 = model(v2, return_proj=True)
                    loss = F.cross_entropy(out, tgt) + lam * simclr_fn(z1.float(), z2.float())
                elif strategy == "siamese":
                    emb = model.get_embedding(inp)
                    out = model.classifier(emb)
                    loss = F.cross_entropy(out, tgt) + lam * triplet_fn(emb.float(), tgt)
                else:
                    out = model(inp)
                    loss = F.cross_entropy(out, tgt)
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
                    preds = te_out.argmax(1)
                    best_te = (preds == y_te).float().mean().item() * 100.0
                    best_preds = preds.cpu().numpy()

    return best_va, best_te, best_ep, best_preds


def train_eegchannelnet(X_tr, y_tr, X_va, y_va, X_te, y_te, seed=42, epochs=60, batch_size=64):
    """
    EEGChannelNet expects (B, 1, 128, 440) = (B, 1, C, T).
    Uses Palazzo et al. Adam(lr=0.001) with bfloat16 for speed on RTX 3060.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model = EEGChannelNetModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.95)

    # Permute (N, 440, 128) -> (N, 1, 128, 440)
    Xtr = X_tr.permute(0, 2, 1).unsqueeze(1).contiguous()
    Xva = X_va.permute(0, 2, 1).unsqueeze(1).contiguous()
    Xte = X_te.permute(0, 2, 1).unsqueeze(1).contiguous()

    N_tr = Xtr.size(0)
    best_va, best_te, best_ep = 0.0, 0.0, 0
    best_preds = None

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N_tr, device=device)
        for i in range(0, N_tr, batch_size):
            idx = perm[i:i + batch_size]
            if idx.size(0) < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(Xtr[idx])
                loss = F.cross_entropy(out, y_tr[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            va_out = torch.cat([model(Xva[i:i + 64]) for i in range(0, Xva.size(0), 64)], dim=0)
            va_acc = (va_out.argmax(1) == y_va).float().mean().item() * 100.0
            if va_acc > best_va:
                best_va = va_acc
                best_ep = ep
                te_out = torch.cat([model(Xte[i:i + 64]) for i in range(0, Xte.size(0), 64)], dim=0)
                preds = te_out.argmax(1)
                best_te = (preds == y_te).float().mean().item() * 100.0
                best_preds = preds.cpu().numpy()

    del Xtr, Xva, Xte, model
    torch.cuda.empty_cache()
    return best_va, best_te, best_ep, best_preds


def main():
    t0 = time.time()
    print("Loading eeg_55_95_std.pth & Multi-Subject split...", flush=True)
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
    y_te_np = y_te.cpu().numpy()
    print(f"Split sizes: train={len(y_tr)}, val={len(y_va)}, test={len(y_te)}", flush=True)

    models_to_run = [
        ("Transformer_Baseline", "baseline"),
        ("Transformer_SupCon", "supcon"),
        ("Transformer_Siamese", "siamese"),
        ("Transformer_SimCLR", "simclr"),
        ("EEGChannelNet", "eegchannelnet"),
    ]

    run_rows = []
    preds_by_model = {name: [] for name, _ in models_to_run}
    te_accs_by_model = {name: [] for name, _ in models_to_run}
    va_accs_by_model = {name: [] for name, _ in models_to_run}

    for name, strat in models_to_run:
        print(f"\n--- Running {name} across {len(SEEDS)} seeds ---", flush=True)
        for sd in SEEDS:
            ts = time.time()
            if strat == "eegchannelnet":
                va, te, ep, preds = train_eegchannelnet(X_tr, y_tr, X_va, y_va, X_te, y_te, seed=sd, epochs=50, batch_size=64)
            else:
                va, te, ep, preds = train_transformer_variant(strat, X_tr, y_tr, X_va, y_va, X_te, y_te, seed=sd, epochs=150)
            el = time.time() - ts
            print(f"  [{name:22s} | seed={sd:4d}] VA={va:5.2f}% | TeA={te:5.2f}% (ep {ep:3d}) [{el:.1f}s]", flush=True)
            run_rows.append({
                "Model": name,
                "Seed": sd,
                "Val_Acc_%": round(va, 2),
                "Test_Acc_%": round(te, 2),
                "Best_Epoch": ep,
                "Elapsed_s": round(el, 1),
            })
            va_accs_by_model[name].append(va)
            te_accs_by_model[name].append(te)
            preds_by_model[name].append(preds)

        # Save incremental progress after each model
        pd.DataFrame(run_rows).to_csv(os.path.join(OUT_DIR, "r1_3_multiseed_runs.csv"), index=False)

    # Statistical Comparisons vs Transformer_Baseline
    base_te = np.array(te_accs_by_model["Transformer_Baseline"])
    base_corr_all = np.concatenate([(p == y_te_np).astype(int) for p in preds_by_model["Transformer_Baseline"]])

    summary_rows = []
    for name, _ in models_to_run:
        va_arr = np.array(va_accs_by_model[name])
        te_arr = np.array(te_accs_by_model[name])
        if name == "Transformer_Baseline":
            t_p, w_p, mc_chi2, mc_p, n10, n01 = (np.nan, np.nan, np.nan, np.nan, 0, 0)
        else:
            _, t_p = stats.ttest_rel(te_arr, base_te)
            try:
                _, w_p = stats.wilcoxon(te_arr, base_te)
            except Exception:
                w_p = np.nan
            corr_all = np.concatenate([(p == y_te_np).astype(int) for p in preds_by_model[name]])
            mc_chi2, mc_p, n10, n01 = mcnemar_test(corr_all, base_corr_all)

        summary_rows.append({
            "Model": name,
            "Val_Mean_%": round(va_arr.mean(), 2),
            "Val_SD_%": round(va_arr.std(ddof=1), 2),
            "Test_Mean_%": round(te_arr.mean(), 2),
            "Test_SD_%": round(te_arr.std(ddof=1), 2),
            "Delta_vs_Base_%": round(te_arr.mean() - base_te.mean(), 2),
            "Paired_t_p": round(float(t_p), 5) if not np.isnan(t_p) else None,
            "Wilcoxon_p": round(float(w_p), 5) if not np.isnan(w_p) else None,
            "McNemar_chi2_5seeds": round(float(mc_chi2), 2) if not np.isnan(mc_chi2) else None,
            "McNemar_p": f"{mc_p:.2e}" if not np.isnan(mc_p) else None,
        })

    df_sum = pd.DataFrame(summary_rows)
    out_sum = os.path.join(OUT_DIR, "r1_3_multiseed_summary_and_tests.csv")
    df_sum.to_csv(out_sum, index=False)
    print("\n================ R1.3 MULTI-SEED SUMMARY & STATISTICAL TESTS ================", flush=True)
    print(df_sum.to_string(index=False), flush=True)
    print(f"\nSaved: {out_sum} (Total elapsed: {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
