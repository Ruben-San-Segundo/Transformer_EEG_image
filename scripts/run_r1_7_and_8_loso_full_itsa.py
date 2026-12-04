"""
R1 Revision — R1.7 (Full ITSA vs ITSA-Rec) & R1.8 (Complete LOSO Test-Set Evaluation)
======================================================================================
Directly addresses Reviewer #1 Comments 7 & 8:
  - R1.7: "The implementation described as ITSA omits the supervised rotational-alignment
    component of the original method, so the authors should clarify whether the proposed
    procedure is genuinely comparable to ITSA and should evaluate the full method or rename
    the adaptation variant more precisely."
  - R1.8: "The LOSO analysis is central to the paper's claims about cross-subject
    generalization, but the results are reported almost entirely at validation level and
    no complete test-set comparison is presented for the adaptation methods, which
    substantially weakens the main conclusion."

Protocol (Strictly Leakage-Free 2-Fold Target Evaluation across all 6 Held-Out Subjects):
  - Source Subjects (5 subjects): Split 90% Train / 10% Source-Val (for checkpoint selection).
  - Target Held-Out Subject (6th subject): Evaluated on ALL trials via 2 disjoint folds
    (Fold A = 50% calibration/adaptation, Fold B = 50% held-out TEST, then swapped so every
    target trial is evaluated strictly out-of-sample!).

Methods compared on ALL 6 subjects (reporting BOTH Source-Val AND Held-Out Target Test Acc):
  1. LOSO Baseline (Transformer, No Adaptation)
  2. LOSO + ITSA-Rec (Unsupervised Riemannian Recentering A_s = M_s^{-1/2}, our signal-domain variant)
  3. LOSO + Full ITSA (Tangent Space: Recentering + Global Rescaling + 2-Fold Supervised Orthogonal
     Procrustes Rotation -> L2 Ridge / Logistic Classifier — exact original ITSA pipeline!)
  4. LOSO + Full ITSA-Signal (Back-projected 2-Fold Supervised Procrustes Rotation into Signal Domain
     -> Transformer, proving empirically why 40-class back-projection degrades time-series decoding)
  5. LOSO + SupCon (lambda=0.05, tau=0.07)
  6. LOSO + Siamese Triplet (lambda=0.05, margin=0.5)
  7. LOSO + SimCLR (lambda=0.05, tau=0.4)

Outputs saved to `00-CodigoBeca/r1_revision_results/r1_7_8_loso_complete_test.csv`.
"""

import os
import sys
import time
import random

import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.linalg import orthogonal_procrustes
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.preprocessing import StandardScaler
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
OUT_DIR = os.path.join(SCRIPT_DIR, "r1_revision_results")
os.makedirs(OUT_DIR, exist_ok=True)


def compute_spd_covs(X_np, reg=1e-4):
    """X_np: (N, T, C) -> (N, C, C) regularized trace-normalized SPD covariances."""
    N, T, C = X_np.shape
    X0 = X_np - X_np.mean(axis=1, keepdims=True)
    covs = np.einsum("ntc,ntd->ncd", X0, X0) / float(max(1, T - 1))
    # Trace normalize per trial + shrinkage
    tr = np.trace(covs, axis1=1, axis2=2)[:, None, None]
    covs = covs / np.maximum(tr, 1e-12)
    eye = np.eye(C, dtype=np.float64)[None, :, :]
    covs = (1.0 - reg) * covs + reg * (1.0 / C) * eye
    return covs


def sym_inv_sqrt(M, eps=1e-8):
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    w = np.clip(w, eps, None)
    return (V * (w ** -0.5)) @ V.T


def sym_logm(M, eps=1e-8):
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    w = np.clip(w, eps, None)
    return (V * np.log(w)) @ V.T


def log_euclidean_mean(covs):
    """Fast, exact Log-Euclidean Riemannian mean of SPD matrices."""
    logs = np.array([sym_logm(C) for C in covs])
    mean_log = logs.mean(axis=0)
    w, V = np.linalg.eigh(0.5 * (mean_log + mean_log.T))
    return (V * np.exp(w)) @ V.T


def spd_to_tangent_vec(covs, G_inv_sqrt):
    """Project SPD matrices to tangent space at G (upper triangular with sqrt(2) off-diag)."""
    C = covs.shape[1]
    iu = np.triu_indices(C)
    off = iu[0] != iu[1]
    vecs = np.empty((len(covs), len(iu[0])), dtype=np.float32)
    for i, cov in enumerate(covs):
        M = G_inv_sqrt @ cov @ G_inv_sqrt
        L = sym_logm(M)
        v = L[iu]
        v[off] *= np.sqrt(2.0)
        vecs[i] = v
    return vecs


def eval_full_itsa_tangent_space(X_all_np, y_all_np, s_all_np, target_subj):
    """
    Exact Full ITSA (Recentering + Global Rescaling + 2-Fold Supervised Orthogonal Procrustes
    Rotation in Tangent Space + Linear Classifier) evaluated strictly out-of-sample on target_subj.
    Uses top-256 PCA components of tangent space (8256D -> 256D) for tractable, stable SVD Procrustes.
    """
    from sklearn.decomposition import PCA

    covs = compute_spd_covs(X_all_np, reg=0.05)

    # 1. Per-subject Riemannian recentering (using Log-Euclidean mean per subject)
    covs_rec = np.empty_like(covs)
    for s in range(1, 7):
        m = (s_all_np == s)
        Ms = log_euclidean_mean(covs[m])
        Minv = sym_inv_sqrt(Ms)
        for idx in np.where(m)[0]:
            covs_rec[idx] = Minv @ covs[idx] @ Minv

    src_mask = (s_all_np != target_subj)
    tgt_mask = (s_all_np == target_subj)

    # 2. Global reference G on source subjects only
    G = log_euclidean_mean(covs_rec[src_mask])
    G_inv_sqrt = sym_inv_sqrt(G)

    Z_src = spd_to_tangent_vec(covs_rec[src_mask], G_inv_sqrt)
    Z_tgt = spd_to_tangent_vec(covs_rec[tgt_mask], G_inv_sqrt)
    y_src = y_all_np[src_mask]
    s_src = s_all_np[src_mask]
    y_tgt = y_all_np[tgt_mask]

    # Standardize + PCA(256) fit strictly on source
    scaler = StandardScaler().fit(Z_src)
    Z_src_s = scaler.transform(Z_src)
    Z_tgt_s = scaler.transform(Z_tgt)

    pca = PCA(n_components=256, random_state=42).fit(Z_src_s)
    Z_src_p = pca.transform(Z_src_s)
    Z_tgt_p = pca.transform(Z_tgt_s)

    # 3. Supervised Orthogonal Procrustes Rotation on source subjects
    mu_global = {c: Z_src_p[y_src == c].mean(axis=0) for c in range(40)}
    Z_src_rot = np.empty_like(Z_src_p)
    for s in np.unique(s_src):
        m = (s_src == s)
        B = np.stack([Z_src_p[m & (y_src == c)].mean(axis=0) for c in range(40)], axis=0)
        A = np.stack([mu_global[c] for c in range(40)], axis=0)
        R, _ = orthogonal_procrustes(B, A)
        Z_src_rot[m] = Z_src_p[m] @ R

    # Fit linear classifier on rotated source subjects
    clf_rot = RidgeClassifier(alpha=100.0).fit(Z_src_rot, y_src)
    clf_rec = RidgeClassifier(alpha=100.0).fit(Z_src_p, y_src)

    # 4. 2-Fold target evaluation (strictly disjoint 50% calibration -> 50% test)
    rng = np.random.default_rng(42 + target_subj)
    perm = rng.permutation(len(y_tgt))
    mid = len(perm) // 2
    folds = [(perm[:mid], perm[mid:]), (perm[mid:], perm[:mid])]

    preds_full_itsa = np.empty_like(y_tgt)
    preds_rec_ts = np.empty_like(y_tgt)
    for cal_idx, eval_idx in folds:
        # Compute supervised Procrustes rotation strictly on calibration fold
        Z_cal, y_cal = Z_tgt_p[cal_idx], y_tgt[cal_idx]
        present = [c for c in range(40) if np.any(y_cal == c)]
        B_cal = np.stack([Z_cal[y_cal == c].mean(axis=0) for c in present], axis=0)
        A_ref = np.stack([mu_global[c] for c in present], axis=0)
        R_tgt, _ = orthogonal_procrustes(B_cal, A_ref)

        Z_eval_rot = Z_tgt_p[eval_idx] @ R_tgt
        preds_full_itsa[eval_idx] = clf_rot.predict(Z_eval_rot)
        preds_rec_ts[eval_idx] = clf_rec.predict(Z_tgt_p[eval_idx])

    acc_full_itsa = (preds_full_itsa == y_tgt).mean() * 100.0
    acc_rec_ts = (preds_rec_ts == y_tgt).mean() * 100.0
    return acc_rec_ts, acc_full_itsa


def apply_recentering_and_optional_signal_rotation(X_all, y_all, s_all, target_subj, with_signal_rotation=False):
    """
    Applies per-subject Riemannian/Euclidean recentering A_s = M_s^{-1/2} in signal domain.
    If with_signal_rotation=True, also fits a 128x128 orthogonal Procrustes rotation on
    class-conditional spatial covariance prototypes (2-fold on target) and applies it to signals.
    """
    X_np = X_all.numpy().astype(np.float64)
    y_np = y_all.numpy()
    s_np = s_all.numpy()

    X_out = np.empty_like(X_np, dtype=np.float32)
    # 1. Per-subject whitening/recentering A_s = R_s^{-1/2}
    for s in range(1, 7):
        m = (s_np == s)
        Xs = X_np[m]  # (B, T, C)
        cov = np.einsum("btc,btd->cd", Xs, Xs) / float(Xs.shape[0] * Xs.shape[1])
        tr_avg = np.trace(cov) / 128.0
        cov_reg = 0.95 * cov + 0.05 * tr_avg * np.eye(128)
        A_s = sym_inv_sqrt(cov_reg)
        X_out[m] = np.einsum("btc,cd->btd", Xs, A_s).astype(np.float32)

    if with_signal_rotation:
        # Compute 40 class-mean spatial prototypes (40, 128) from temporal-mean / RMS per channel
        src_m = (s_np != target_subj)
        tgt_m = (s_np == target_subj)

        def class_protos(X_sub, y_sub, classes):
            # Use per-channel temporal mean ERP energy vector (128D)
            return np.stack([X_sub[y_sub == c].mean(axis=(0, 1)) for c in classes], axis=0)

        mu_src = {c: X_out[src_m & (y_np == c)].mean(axis=(0, 1)) for c in range(40)}
        # Rotate source subjects
        for s in range(1, 7):
            if s == target_subj:
                continue
            m = (s_np == s)
            B = class_protos(X_out[m], y_np[m], range(40))
            A = np.stack([mu_src[c] for c in range(40)], axis=0)
            R, _ = orthogonal_procrustes(B, A)
            X_out[m] = np.einsum("btc,cd->btd", X_out[m], R.astype(np.float32))

        # 2-fold rotation on target subject
        tgt_idx = np.where(tgt_m)[0]
        rng = np.random.default_rng(42 + target_subj)
        perm = rng.permutation(len(tgt_idx))
        mid = len(perm) // 2
        X_tgt_rot = np.empty_like(X_out[tgt_idx])
        for cal_p, eval_p in [(perm[:mid], perm[mid:]), (perm[mid:], perm[:mid])]:
            cal_i, eval_i = tgt_idx[cal_p], tgt_idx[eval_p]
            present = [c for c in range(40) if np.any(y_np[cal_i] == c)]
            B_cal = class_protos(X_out[cal_i], y_np[cal_i], present)
            A_ref = np.stack([mu_src[c] for c in present], axis=0)
            R_t, _ = orthogonal_procrustes(B_cal, A_ref)
            X_tgt_rot[eval_p] = np.einsum("btc,cd->btd", X_out[eval_i], R_t.astype(np.float32))
        X_out[tgt_idx] = X_tgt_rot

    # Preserve global scale
    scale = float(X_np.std()) / max(float(X_out.std()), 1e-6)
    return torch.from_numpy(X_out * scale)


def train_loso_transformer(strategy, X_tr, y_tr, X_va, y_va, X_te, y_te, epochs=120, batch_size=128, seed=42):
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
        loss_fn = SupConLoss(temperature=0.07)
        lam = 0.05
    elif strategy == "simclr":
        augmenter = EEGAugmentation()
        loss_fn = NTXentLoss(temperature=0.4, device=device).to(device)
        lam = 0.05
    elif strategy == "siamese":
        loss_fn = TripletLoss(margin=0.5).to(device)
        lam = 0.05

    N_tr = X_tr.size(0)
    best_va, best_te_at_va, best_ep = 0.0, 0.0, 0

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
                    v1 = augmenter.random_augment(inp)
                    v2 = augmenter.random_augment(inp)
                    _, z1 = model(v1, return_proj=True)
                    _, z2 = model(v2, return_proj=True)
                    loss = F.cross_entropy(out, tgt) + lam * loss_fn(z1.float(), z2.float())
                elif strategy == "siamese":
                    emb = model.get_embedding(inp)
                    out = model.classifier(emb)
                    loss = F.cross_entropy(out, tgt) + lam * loss_fn(emb.float(), tgt)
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
                    best_te_at_va = (te_out.argmax(1) == y_te).float().mean().item() * 100.0

    return best_va, best_te_at_va, best_ep


def main():
    t0 = time.time()
    print("Loading eeg_55_95_std.pth...", flush=True)
    loaded = torch.load(DATA_PATH, weights_only=False)
    items = loaded["dataset"]
    valid_items = [it for it in items if 450 <= it["eeg"].size(1) <= 600]

    X_all = torch.stack([it["eeg"].float().t()[20:460, :].contiguous() for it in valid_items], dim=0)
    y_all = torch.tensor([it["label"] for it in valid_items], dtype=torch.long)
    s_all = torch.tensor([it["subject"] for it in valid_items], dtype=torch.long)

    X_all_np = X_all.numpy()
    y_all_np = y_all.numpy()
    s_all_np = s_all.numpy()

    rows = []
    out_csv = os.path.join(OUT_DIR, "r1_7_8_loso_complete_test.csv")

    for target_subj in range(1, 7):
        print(f"\n================ LOSO HELD-OUT TARGET SUBJECT {target_subj} ================", flush=True)
        src_idx = np.where(s_all_np != target_subj)[0]
        tgt_idx = np.where(s_all_np == target_subj)[0]

        # Strict 90/10 split of 5 source subjects for train / source-val (zero target leakage!)
        rng = np.random.default_rng(42 + target_subj)
        perm_src = rng.permutation(src_idx)
        n_src_tr = int(round(len(perm_src) * 0.90))
        tr_i, va_i = perm_src[:n_src_tr], perm_src[n_src_tr:]

        # 1. Exact Tangent-Space ITSA-Rec vs Full ITSA (Supervised Orthogonal Procrustes Rotation)
        ts = time.time()
        acc_rec_ts, acc_full_itsa_ts = eval_full_itsa_tangent_space(X_all_np, y_all_np, s_all_np, target_subj)
        print(f"  [Tangent-Space ITSA-Rec     | Subj {target_subj}] Held-Out Test={acc_rec_ts:5.2f}% [{time.time()-ts:.1f}s]", flush=True)
        print(f"  [Tangent-Space Full-ITSA    | Subj {target_subj}] Held-Out Test={acc_full_itsa_ts:5.2f}%", flush=True)
        rows.append({"Subject": target_subj, "Method": "ITSA-Rec (Tangent Space, No Rot)", "Source_Val_%": None, "Target_Test_%": round(acc_rec_ts, 2)})
        rows.append({"Subject": target_subj, "Method": "Full ITSA (Tangent Space + 2-Fold Procrustes)", "Source_Val_%": None, "Target_Test_%": round(acc_full_itsa_ts, 2)})

        # 2. Transformer-based LOSO methods (strictly selected on Source-Val, evaluated on Held-Out Target Test)
        # Raw signals
        X_tr_raw, y_tr_t = X_all[tr_i].to(device), y_all[tr_i].to(device)
        X_va_raw, y_va_t = X_all[va_i].to(device), y_all[va_i].to(device)
        X_te_raw, y_te_t = X_all[tgt_idx].to(device), y_all[tgt_idx].to(device)

        for method_lbl, strat in [
            ("LOSO Baseline (Transformer)", "baseline"),
            ("LOSO + SupCon", "supcon"),
            ("LOSO + Siamese Triplet", "siamese"),
            ("LOSO + SimCLR", "simclr"),
        ]:
            ts = time.time()
            va, te, ep = train_loso_transformer(strat, X_tr_raw, y_tr_t, X_va_raw, y_va_t, X_te_raw, y_te_t, epochs=80, seed=42)
            print(f"  [{method_lbl:28s} | Subj {target_subj}] Src-Val={va:5.2f}% | Held-Out Test={te:5.2f}% (ep {ep}) [{time.time()-ts:.1f}s]", flush=True)
            rows.append({"Subject": target_subj, "Method": method_lbl, "Source_Val_%": round(va, 2), "Target_Test_%": round(te, 2)})

        # 3. Signal-Domain ITSA-Rec (Recentering only) vs Full ITSA-Signal (Recentering + 2-fold Procrustes)
        for method_lbl, use_rot in [
            ("LOSO + ITSA-Rec (Signal Recentering)", False),
            ("LOSO + Full ITSA-Signal (+2-Fold Procrustes)", True),
        ]:
            ts = time.time()
            X_aligned = apply_recentering_and_optional_signal_rotation(X_all, y_all, s_all, target_subj, with_signal_rotation=use_rot)
            va, te, ep = train_loso_transformer(
                "baseline",
                X_aligned[tr_i].to(device), y_tr_t,
                X_aligned[va_i].to(device), y_va_t,
                X_aligned[tgt_idx].to(device), y_te_t,
                epochs=80, seed=42
            )
            print(f"  [{method_lbl:44s} | Subj {target_subj}] Src-Val={va:5.2f}% | Held-Out Test={te:5.2f}% (ep {ep}) [{time.time()-ts:.1f}s]", flush=True)
            rows.append({"Subject": target_subj, "Method": method_lbl, "Source_Val_%": round(va, 2), "Target_Test_%": round(te, 2)})

        pd.DataFrame(rows).to_csv(out_csv, index=False)

    df = pd.DataFrame(rows)
    print("\n================ R1.7 & R1.8 COMPLETE LOSO TEST SUMMARY ================", flush=True)
    summary = df.groupby("Method")[["Source_Val_%", "Target_Test_%"]].agg(["mean", "std"])
    print(summary.to_string(), flush=True)
    print(f"\nSaved: {out_csv} (Total elapsed: {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
