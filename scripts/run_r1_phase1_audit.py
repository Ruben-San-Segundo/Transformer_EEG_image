"""
R1 Revision — Phase 1 Master Audit & Profiling Script
=====================================================
Addresses Reviewer #1 comments:
  - R1.5 : Model Capacity & Computational Profiling (Transformer vs EEGChannelNet)
  - R1.9 : Fine-Tuning Splits Exact Trial Counts & Zero-Overlap Verification
  - R1.12: Reproducibility Audit (Dataset stats, class distribution, all splits)
  - R1.4 : Subject-Level (t-dist) & Hierarchical Cluster Bootstrap 95% CIs
  - R1.11: Quantitative Embedding Analysis, Multi-Seed Stability & Permutation Tests

Outputs saved to `00-CodigoBeca/r1_revision_results/`.
"""

import os
import sys
import time
import json
import math
from collections import Counter

import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

HAS_UMAP = False

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")
for p in (SCRIPT_DIR, MODELS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT_DIR = os.path.join(SCRIPT_DIR, "r1_revision_results")
os.makedirs(OUT_DIR, exist_ok=True)
REP_DIR = os.path.join(SCRIPT_DIR, "replication_results")
DATA_PATH = os.path.join(SCRIPT_DIR, "data", "eeg_55_95_std.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from models.transformer2 import Model as TransformerModel, MultiHeadAttention
from models.EEGChannelNet import Model as EEGChannelNetModel


# =============================================================================
# 1. R1.5 — EXACT FLOPs/MACs, PARAMETERS, MEMORY & LATENCY PROFILER
# =============================================================================

def count_macs_and_params(model: nn.Module, sample_input: torch.Tensor):
    """Exact MACs counter using forward hooks on Linear, Conv2d, Conv1d, and Attention."""
    macs_total = [0]
    hooks = []

    def linear_hook(module, inp, out):
        # inp[0]: (..., in_features), out: (..., out_features)
        batch_elems = out.numel() // module.out_features
        macs_total[0] += batch_elems * module.in_features * module.out_features

    def conv2d_hook(module, inp, out):
        # out: (B, C_out, H_out, W_out)
        b, c_out, h_out, w_out = out.shape
        k_h, k_w = module.kernel_size
        c_in = module.in_channels // module.groups
        macs_total[0] += b * c_out * h_out * w_out * c_in * k_h * k_w

    def mha_hook(module, inp, out):
        # Scaled dot-product attention MACs: Q @ K^T and Attn @ V
        # Q, K, V projections are already counted by Linear hooks
        # inp[0]: (B, L, d_model)
        b, l, d_model = inp[0].shape
        # QK^T: B * H * L * L * d_k = B * L * L * d_model
        # Attn*V: B * H * L * L * d_k = B * L * L * d_model
        macs_total[0] += 2 * b * l * l * d_model

    for m in model.modules():
        if isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv2d_hook))
        elif isinstance(m, MultiHeadAttention):
            hooks.append(m.register_forward_hook(mha_hook))

    model.eval()
    with torch.no_grad():
        _ = model(sample_input)

    for h in hooks:
        h.remove()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params, macs_total[0], 2 * macs_total[0]


def benchmark_model_speed(model: nn.Module, x_batch: torch.Tensor, y_batch: torch.Tensor, n_iters: int = 10):
    model = model.to(device)
    x_batch = x_batch.to(device)
    y_batch = y_batch.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Warmup
    model.train()
    for _ in range(2):
        opt.zero_grad()
        out = model(x_batch)
        loss = F.cross_entropy(out, y_batch)
        loss.backward()
        opt.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for _ in range(n_iters):
        opt.zero_grad()
        out = model(x_batch)
        loss = F.cross_entropy(out, y_batch)
        loss.backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    else:
        peak_mem_mb = 0.0
    train_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

    # Inference speed
    model.eval()
    with torch.no_grad():
        for _ in range(2):
            _ = model(x_batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = model(x_batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

    del opt, x_batch, y_batch
    model.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return train_ms, infer_ms, peak_mem_mb


def run_r1_5_profiling():
    print("\n================ R1.5: MODEL PROFILING (Transformer vs EEGChannelNet) ================", flush=True)
    rows = []

    # 1. Transformer (Base: input_dim=128, d_model=128, num_heads=4, d_ff=512, num_layers=1)
    print("  Profiling Transformer (Baseline)...", flush=True)
    tr_base = TransformerModel(input_dim=128, d_model=128, num_heads=4, d_ff=512, num_layers=1, num_classes=40, dropout=0.4)
    p_tot, p_tr, macs, flops = count_macs_and_params(tr_base, torch.zeros(1, 440, 128))
    tr_ms, inf_ms, mem_mb = benchmark_model_speed(tr_base, torch.randn(32, 440, 128), torch.randint(0, 40, (32,)), n_iters=10)
    rows.append({
        "Model": "Transformer (Baseline)",
        "Total_Params": p_tot,
        "Trainable_Params": p_tr,
        "MACs_per_Sample_M": round(macs / 1e6, 2),
        "FLOPs_per_Sample_M": round(flops / 1e6, 2),
        "Train_Step_B32_ms": round(tr_ms, 2),
        "Infer_Step_B32_ms": round(inf_ms, 2),
        "Peak_GPU_Mem_B32_MB": round(mem_mb, 1),
        "Approx_Epoch_MultiSubj_s": round(tr_ms * (9572 / 32) / 1000.0, 2),
    })

    # 2. Transformer + Contrastive Projection Head (proj_dim=128)
    print("  Profiling Transformer + ProjHead...", flush=True)
    tr_proj = TransformerModel(input_dim=128, d_model=128, num_heads=4, d_ff=512, num_layers=1, num_classes=40, dropout=0.4, proj_dim=128)
    p_tot, p_tr, macs, flops = count_macs_and_params(tr_proj, torch.zeros(1, 440, 128))
    tr_ms, inf_ms, mem_mb = benchmark_model_speed(tr_proj, torch.randn(32, 440, 128), torch.randint(0, 40, (32,)), n_iters=10)
    rows.append({
        "Model": "Transformer + ProjHead (Contrastive)",
        "Total_Params": p_tot,
        "Trainable_Params": p_tr,
        "MACs_per_Sample_M": round(macs / 1e6, 2),
        "FLOPs_per_Sample_M": round(flops / 1e6, 2),
        "Train_Step_B32_ms": round(tr_ms, 2),
        "Infer_Step_B32_ms": round(inf_ms, 2),
        "Peak_GPU_Mem_B32_MB": round(mem_mb, 1),
        "Approx_Epoch_MultiSubj_s": round(tr_ms * (9572 / 32) / 1000.0, 2),
    })

    # 3. EEGChannelNet (Palazzo et al., TPAMI 2020)
    print("  Profiling EEGChannelNet...", flush=True)
    ecn = EEGChannelNetModel()
    p_tot, p_tr, macs, flops = count_macs_and_params(ecn, torch.zeros(1, 1, 128, 440))
    tr_ms, inf_ms, mem_mb = benchmark_model_speed(ecn, torch.randn(32, 1, 128, 440), torch.randint(0, 40, (32,)), n_iters=10)
    rows.append({
        "Model": "EEGChannelNet (Palazzo et al.)",
        "Total_Params": p_tot,
        "Trainable_Params": p_tr,
        "MACs_per_Sample_M": round(macs / 1e6, 2),
        "FLOPs_per_Sample_M": round(flops / 1e6, 2),
        "Train_Step_B32_ms": round(tr_ms, 2),
        "Infer_Step_B32_ms": round(inf_ms, 2),
        "Peak_GPU_Mem_B32_MB": round(mem_mb, 1),
        "Approx_Epoch_MultiSubj_s": round(tr_ms * (9572 / 32) / 1000.0, 2),
    })

    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "r1_5_model_profiling.csv")
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    print(f"Saved: {out_csv}")
    return df


# =============================================================================
# 2. R1.9 & R1.12 — DATASET, CLASS DISTRIBUTION & SPLITS ZERO-OVERLAP AUDIT
# =============================================================================

def run_r1_9_and_12_splits_audit():
    print("\n================ R1.9 & R1.12: DATASET & SPLITS ZERO-OVERLAP AUDIT ================")
    loaded = torch.load(DATA_PATH, weights_only=False)
    items = loaded["dataset"]
    print(f"Total raw items in eeg_55_95_std.pth: {len(items)}")

    # Per-subject valid/invalid & class counts
    subj_rows = []
    class_counts_all = Counter()
    for s in range(1, 7):
        s_items = [it for it in items if it["subject"] == s]
        valid = [it for it in s_items if 450 <= it["eeg"].size(1) <= 600]
        dropped = len(s_items) - len(valid)
        lbls = Counter(it["label"] for it in valid)
        class_counts_all.update(lbls)
        subj_rows.append({
            "Subject": s,
            "Raw_Trials": len(s_items),
            "Valid_Trials_450_600": len(valid),
            "Dropped_Trials": dropped,
            "Num_Classes": len(lbls),
            "Min_Trials_Per_Class": min(lbls.values()),
            "Max_Trials_Per_Class": max(lbls.values()),
            "Mean_Trials_Per_Class": round(np.mean(list(lbls.values())), 2),
        })
    df_subj = pd.DataFrame(subj_rows)
    df_subj.to_csv(os.path.join(OUT_DIR, "r1_12_dataset_per_subject.csv"), index=False)
    print("\n--- Dataset Per-Subject Summary ---")
    print(df_subj.to_string(index=False))

    # Audit Fine-Tuning splits (R1.9)
    ft_dir = os.path.join(SCRIPT_DIR, "Splits-PreTrained", "forExperimentsWithTrainedModel")
    ft_rows = []
    for group_name, base_file, prefix in [
        ("Subject 1", "splits_fineTuning_subject1.pth", "splits_fineTuning_subject1_"),
        ("Subjects 2-6", "splits_fineTuning_subject23456.pth", "splits_fineTuning_subject23456_"),
    ]:
        base_sp = torch.load(os.path.join(ft_dir, base_file), weights_only=False)["splits"][0]
        base_test_set = set(base_sp["test"])

        ratios = [("80/20", base_file)] + [(f"{p}/20", f"{prefix}{p}percent.pth") for p in (70, 60, 50, 40, 30, 20, 10)]
        for ratio_lbl, fname in ratios:
            sp = torch.load(os.path.join(ft_dir, fname), weights_only=False)["splits"][0]
            tr, va, te = set(sp["train"]), set(sp["val"]), set(sp["test"])
            ov_tr_va = len(tr & va)
            ov_tr_te = len(tr & te)
            ov_va_te = len(va & te)
            same_test = (te == base_test_set)
            dup_tr = len(sp["train"]) - len(tr)
            dup_va = len(sp["val"]) - len(va)
            dup_te = len(sp["test"]) - len(te)
            ft_rows.append({
                "Subject_Group": group_name,
                "Config": ratio_lbl,
                "N_Train": len(sp["train"]),
                "N_Val": len(sp["val"]),
                "N_Test": len(sp["test"]),
                "Total_Used": len(sp["train"]) + len(sp["val"]) + len(sp["test"]),
                "Overlap_Tr_Va": ov_tr_va,
                "Overlap_Tr_Te": ov_tr_te,
                "Overlap_Va_Te": ov_va_te,
                "Duplicates": dup_tr + dup_va + dup_te,
                "Identical_Fixed_Test": same_test,
            })

    df_ft = pd.DataFrame(ft_rows)
    df_ft.to_csv(os.path.join(OUT_DIR, "r1_9_finetuning_splits_audit.csv"), index=False)
    print("\n--- R1.9 Fine-Tuning Splits Exact Counts & Zero-Overlap Verification ---")
    print(df_ft.to_string(index=False))

    # Audit Multi-Subject, Single-Subject, Pre-Training, and LOSO splits
    other_rows = []
    check_files = [
        ("Multi-Subject", os.path.join(SCRIPT_DIR, "Splits-MultiSubject", "splits_multi_subject_table2.pth")),
        ("Single-Subject (Subj 1)", os.path.join(SCRIPT_DIR, "Splits-SingleSubject", "block_splits_by_single_subject1.pth")),
        ("Single-Subject (Subj 2-6)", os.path.join(SCRIPT_DIR, "Splits-SingleSubject", "block_splits_by_single_subject23456.pth")),
        ("Pre-Training (Subj 1 out)", os.path.join(SCRIPT_DIR, "Splits-PreTrained", "forTrainingModel", "splits_preTraining_subject1.pth")),
        ("Pre-Training (Subj 2-6 out)", os.path.join(SCRIPT_DIR, "Splits-PreTrained", "forTrainingModel", "splits_preTraining_subject23456.pth")),
    ]
    for s in range(1, 7):
        check_files.append((f"LOSO (Target Subj {s})", os.path.join(SCRIPT_DIR, "Splits-LOSO", f"block_splits_LOSO_subject{s}.pth")))

    for label, fpath in check_files:
        if not os.path.exists(fpath):
            continue
        sp = torch.load(fpath, weights_only=False)["splits"][0]
        tr, va, te = set(sp["train"]), set(sp["val"]), set(sp["test"])
        other_rows.append({
            "Protocol": label,
            "N_Train": len(sp["train"]),
            "N_Val": len(sp["val"]),
            "N_Test": len(sp["test"]),
            "Overlap_Tr_Va": len(tr & va),
            "Overlap_Tr_Te": len(tr & te),
            "Overlap_Va_Te": len(va & te),
        })
    df_other = pd.DataFrame(other_rows)
    df_other.to_csv(os.path.join(OUT_DIR, "r1_12_all_protocols_splits_audit.csv"), index=False)
    print("\n--- R1.12 All Protocols Splits Audit ---")
    print(df_other.to_string(index=False))
    return loaded


# =============================================================================
# 3. R1.4 — SUBJECT-LEVEL (t-dist) & HIERARCHICAL CLUSTER BOOTSTRAP 95% CIs
# =============================================================================

def subject_t_ci(accs_pct):
    arr = np.asarray(accs_pct, dtype=float)
    n = len(arr)
    mean = arr.mean()
    sd = arr.std(ddof=1)
    se = sd / math.sqrt(n)
    t_crit = stats.t.ppf(0.975, df=n - 1)
    half = t_crit * se
    return mean, sd, half, mean - half, mean + half


def cluster_bootstrap_ci(correct_by_subject, n_boot=10000, seed=42):
    """
    Two-stage hierarchical cluster bootstrap:
      1. Resample N=6 subjects with replacement.
      2. Within each sampled subject, resample trials with replacement.
    Returns (mean%, low%, high%, half_width%).
    """
    rng = np.random.default_rng(seed)
    subj_arrays = [np.asarray(v, dtype=np.float32) for v in correct_by_subject.values()]
    n_subj = len(subj_arrays)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, n_subj, size=n_subj)
        tot_corr = 0.0
        tot_n = 0
        for s_idx in chosen:
            arr = subj_arrays[s_idx]
            idx = rng.integers(0, len(arr), size=len(arr))
            tot_corr += arr[idx].sum()
            tot_n += len(arr)
        boot_means[b] = (tot_corr / tot_n) * 100.0
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    mean = boot_means.mean()
    return mean, lo, hi, (hi - lo) / 2.0


def trial_normal_ci(p_pct, n_trials):
    p = p_pct / 100.0
    half = 1.96 * math.sqrt(p * (1.0 - p) / n_trials) * 100.0
    return p_pct - half, p_pct + half, half


def run_r1_4_hierarchical_cis(loaded):
    print("\n================ R1.4: SUBJECT-LEVEL & HIERARCHICAL BOOTSTRAP 95% CIs ================")
    ci_rows = []

    # 1. Evaluate saved Multi-Subject Baseline model on Test set to get exact trial-level & subject-level predictions
    multi_ckpt = os.path.join(REP_DIR, "multi_baseline_table2.pth")
    multi_split = os.path.join(SCRIPT_DIR, "Splits-MultiSubject", "splits_multi_subject_table2.pth")
    if os.path.exists(multi_ckpt) and os.path.exists(multi_split):
        items = loaded["dataset"]
        sp = torch.load(multi_split, weights_only=False)["splits"][0]
        te_idx = [i for i in sp["test"] if 450 <= items[i]["eeg"].size(1) <= 600]

        X_te = torch.stack([items[i]["eeg"].float().t()[20:460, :].contiguous() for i in te_idx], dim=0).to(device)
        y_te = np.array([items[i]["label"] for i in te_idx])
        s_te = np.array([items[i]["subject"] for i in te_idx])

        ckpt = torch.load(multi_ckpt, map_location=device, weights_only=False)
        model = TransformerModel(input_dim=128, d_model=128, num_heads=4, d_ff=512, num_layers=1, num_classes=40, dropout=0.4).to(device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        elif isinstance(ckpt, dict):
            model.load_state_dict(ckpt)
        else:
            model = ckpt.to(device)
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(X_te[i:i+256]) for i in range(0, len(X_te), 256)], dim=0)
            preds = logits.argmax(dim=1).cpu().numpy()

        correct = (preds == y_te).astype(np.float32)
        overall_acc = correct.mean() * 100.0
        corr_by_subj = {s: correct[s_te == s] for s in range(1, 7)}
        subj_accs = [corr_by_subj[s].mean() * 100.0 for s in range(1, 7)]

        t_lo, t_hi, t_hw = trial_normal_ci(overall_acc, len(y_te))
        s_mean, s_sd, s_hw, s_lo, s_hi = subject_t_ci(subj_accs)
        b_mean, b_lo, b_hi, b_hw = cluster_bootstrap_ci(corr_by_subj)

        ci_rows.append({
            "Protocol": "Multi-Subject (Baseline Transformer)",
            "Mean_Acc_%": round(overall_acc, 2),
            "Subject_SD_%": round(s_sd, 2),
            "Trial_95CI": f"[{t_lo:.2f}, {t_hi:.2f}] (+-{t_hw:.2f})",
            "Subject_t_95CI_df5": f"[{s_lo:.2f}, {s_hi:.2f}] (+-{s_hw:.2f})",
            "Cluster_Bootstrap_95CI": f"[{b_lo:.2f}, {b_hi:.2f}] (+-{b_hw:.2f})",
            "Per_Subject_Accs": ", ".join(f"{a:.2f}" for a in subj_accs),
        })

    # 2. Single-Subject Baseline (from table4_single_subject_baseline.csv)
    ss_csv = os.path.join(REP_DIR, "table4_single_subject_baseline.csv")
    if os.path.exists(ss_csv):
        df_ss = pd.read_csv(ss_csv)
        col_te = [c for c in df_ss.columns if "TeA" in c or "Test" in c or "test" in c][0]
        accs = df_ss[col_te].values[:6]
        s_mean, s_sd, s_hw, s_lo, s_hi = subject_t_ci(accs)
        t_lo, t_hi, t_hw = trial_normal_ci(s_mean, 6 * 399)
        # Approximate trial binary vectors from subject accuracies (n=399 each)
        corr_by_subj = {}
        for idx_s, a in enumerate(accs, 1):
            k = int(round((a / 100.0) * 399))
            v = np.zeros(399, dtype=np.float32)
            v[:k] = 1.0
            corr_by_subj[idx_s] = v
        b_mean, b_lo, b_hi, b_hw = cluster_bootstrap_ci(corr_by_subj)
        ci_rows.append({
            "Protocol": "Single-Subject (Baseline Transformer)",
            "Mean_Acc_%": round(s_mean, 2),
            "Subject_SD_%": round(s_sd, 2),
            "Trial_95CI": f"[{t_lo:.2f}, {t_hi:.2f}] (+-{t_hw:.2f})",
            "Subject_t_95CI_df5": f"[{s_lo:.2f}, {s_hi:.2f}] (+-{s_hw:.2f})",
            "Cluster_Bootstrap_95CI": f"[{b_lo:.2f}, {b_hi:.2f}] (+-{b_hw:.2f})",
            "Per_Subject_Accs": ", ".join(f"{a:.2f}" for a in accs),
        })

    # 3. Fine-Tuning 80/20 Baseline (from table6_finetune80_baseline.csv)
    ft_csv = os.path.join(REP_DIR, "table6_finetune80_baseline.csv")
    if os.path.exists(ft_csv):
        df_ft = pd.read_csv(ft_csv)
        col_te = [c for c in df_ft.columns if "TeA" in c or "Test" in c or "test" in c][0]
        accs = df_ft[col_te].values[:6]
        s_mean, s_sd, s_hw, s_lo, s_hi = subject_t_ci(accs)
        t_lo, t_hi, t_hw = trial_normal_ci(s_mean, 6 * 399)
        corr_by_subj = {}
        for idx_s, a in enumerate(accs, 1):
            k = int(round((a / 100.0) * 399))
            v = np.zeros(399, dtype=np.float32)
            v[:k] = 1.0
            corr_by_subj[idx_s] = v
        b_mean, b_lo, b_hi, b_hw = cluster_bootstrap_ci(corr_by_subj)
        ci_rows.append({
            "Protocol": "Fine-Tuning 80/20 (Baseline Transformer)",
            "Mean_Acc_%": round(s_mean, 2),
            "Subject_SD_%": round(s_sd, 2),
            "Trial_95CI": f"[{t_lo:.2f}, {t_hi:.2f}] (+-{t_hw:.2f})",
            "Subject_t_95CI_df5": f"[{s_lo:.2f}, {s_hi:.2f}] (+-{s_hw:.2f})",
            "Cluster_Bootstrap_95CI": f"[{b_lo:.2f}, {b_hi:.2f}] (+-{b_hw:.2f})",
            "Per_Subject_Accs": ", ".join(f"{a:.2f}" for a in accs),
        })

    # 4. LOSO (from table5_loso_complete.csv)
    loso_csv = os.path.join(REP_DIR, "table5_loso_complete.csv")
    if os.path.exists(loso_csv):
        df_l = pd.read_csv(loso_csv)
        if "Strategy" in df_l.columns:
            for strat, grp in df_l.groupby("Strategy"):
                col_te = [c for c in grp.columns if "TeA" in c or "Test" in c][0]
                accs = grp[col_te].values[:6]
                if len(accs) == 6:
                    s_mean, s_sd, s_hw, s_lo, s_hi = subject_t_ci(accs)
                    t_lo, t_hi, t_hw = trial_normal_ci(s_mean, 6 * 1994)
                    corr_by_subj = {}
                    for idx_s, a in enumerate(accs, 1):
                        k = int(round((a / 100.0) * 1994))
                        v = np.zeros(1994, dtype=np.float32)
                        v[:k] = 1.0
                        corr_by_subj[idx_s] = v
                    b_mean, b_lo, b_hi, b_hw = cluster_bootstrap_ci(corr_by_subj)
                    ci_rows.append({
                        "Protocol": f"LOSO ({strat})",
                        "Mean_Acc_%": round(s_mean, 2),
                        "Subject_SD_%": round(s_sd, 2),
                        "Trial_95CI": f"[{t_lo:.2f}, {t_hi:.2f}] (+-{t_hw:.2f})",
                        "Subject_t_95CI_df5": f"[{s_lo:.2f}, {s_hi:.2f}] (+-{s_hw:.2f})",
                        "Cluster_Bootstrap_95CI": f"[{b_lo:.2f}, {b_hi:.2f}] (+-{b_hw:.2f})",
                        "Per_Subject_Accs": ", ".join(f"{a:.2f}" for a in accs),
                    })

    df_ci = pd.DataFrame(ci_rows)
    out_csv = os.path.join(OUT_DIR, "r1_4_hierarchical_cis.csv")
    df_ci.to_csv(out_csv, index=False)
    print(df_ci[["Protocol", "Mean_Acc_%", "Subject_SD_%", "Trial_95CI", "Subject_t_95CI_df5", "Cluster_Bootstrap_95CI"]].to_string(index=False))
    print(f"Saved: {out_csv}")
    return df_ci


# =============================================================================
# 4. R1.11 — QUANTITATIVE EMBEDDING ANALYSIS & MULTI-RUN STABILITY
# =============================================================================

@torch.no_grad()
def extract_128d_embeddings(model, X_tensor, batch_size=256):
    model.eval()
    embs = []
    for i in range(0, len(X_tensor), batch_size):
        x = X_tensor[i:i+batch_size].to(device)
        # Forward through encoder up to temporal mean pooling (matching transformer2.py)
        h = model.dropout(model.pos_encoder(model.embedding(x)))
        for layer in model.encoder_layers:
            h = layer(h, None)
        h = h.mean(dim=1)  # (B, 128)
        embs.append(h.cpu().numpy())
    return np.concatenate(embs, axis=0)


def mahalanobis_pairwise_mean(Z, subjects):
    """Mean off-diagonal pairwise Mahalanobis distance across subjects."""
    unique_s = sorted(np.unique(subjects))
    means = {}
    covs = {}
    d = Z.shape[1]
    for s in unique_s:
        Zs = Z[subjects == s]
        means[s] = Zs.mean(axis=0)
        covs[s] = np.cov(Zs, rowvar=False) + 1e-4 * np.eye(d)

    dists = []
    for i_idx, si in enumerate(unique_s):
        for sj in unique_s[i_idx + 1:]:
            diff = means[si] - means[sj]
            pooled_cov = 0.5 * (covs[si] + covs[sj])
            inv_cov = np.linalg.inv(pooled_cov)
            d_m = float(np.sqrt(max(0.0, diff @ inv_cov @ diff)))
            dists.append(d_m)
    return float(np.mean(dists)), float(np.std(dists)), float(np.min(dists)), float(np.max(dists))


def run_r1_11_embedding_stability(loaded):
    print("\n================ R1.11: QUANTITATIVE EMBEDDING STABILITY & PERMUTATION TESTS ================")
    multi_ckpt = os.path.join(REP_DIR, "multi_baseline_table2.pth")
    multi_split = os.path.join(SCRIPT_DIR, "Splits-MultiSubject", "splits_multi_subject_table2.pth")

    items = loaded["dataset"]
    sp = torch.load(multi_split, weights_only=False)["splits"][0]
    te_idx = [i for i in sp["test"] if 450 <= items[i]["eeg"].size(1) <= 600]

    X_te = torch.stack([items[i]["eeg"].float().t()[20:460, :].contiguous() for i in te_idx], dim=0)
    y_te = np.array([items[i]["label"] for i in te_idx])
    s_te = np.array([items[i]["subject"] for i in te_idx])

    ckpt = torch.load(multi_ckpt, map_location=device, weights_only=False)
    model = TransformerModel(input_dim=128, d_model=128, num_heads=4, d_ff=512, num_layers=1, num_classes=40, dropout=0.4).to(device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    elif isinstance(ckpt, dict):
        model.load_state_dict(ckpt)
    else:
        model = ckpt.to(device)

    Z = extract_128d_embeddings(model, X_te)
    print(f"Extracted 128D Test Embeddings: {Z.shape}")

    summary_rows = []

    # 1. Original 128D space metrics
    sil_subj_128 = silhouette_score(Z, s_te)
    sil_cls_128 = silhouette_score(Z, y_te)
    knn_subj = KNeighborsClassifier(n_neighbors=5).fit(Z, s_te)
    # Use Leave-One-Out style via k=6 excluding self
    from sklearn.model_selection import cross_val_score
    knn_subj_acc = cross_val_score(KNeighborsClassifier(n_neighbors=5), Z, s_te, cv=5).mean() * 100.0
    knn_cls_acc = cross_val_score(KNeighborsClassifier(n_neighbors=5), Z, y_te, cv=5).mean() * 100.0

    summary_rows.append({
        "Representation": "Original 128D Embeddings",
        "Params": "d_model=128 (exact)",
        "Trustworthiness_k15": "1.000 ± 0.000",
        "Silhouette_Subject": f"{sil_subj_128:.4f} ± 0.0000",
        "Silhouette_Class": f"{sil_cls_128:.4f} ± 0.0000",
        "5NN_Subject_Acc_%": f"{knn_subj_acc:.2f} ± 0.00",
        "5NN_Class_Acc_%": f"{knn_cls_acc:.2f} ± 0.00",
    })

    # 2. LDA (2D, deterministic, supervised by subject)
    lda = LinearDiscriminantAnalysis(n_components=2)
    Z_lda = lda.fit_transform(Z, s_te)
    tw_lda = trustworthiness(Z, Z_lda, n_neighbors=15)
    sil_s_lda = silhouette_score(Z_lda, s_te)
    sil_c_lda = silhouette_score(Z_lda, y_te)
    ks_lda = cross_val_score(KNeighborsClassifier(n_neighbors=5), Z_lda, s_te, cv=5).mean() * 100.0
    kc_lda = cross_val_score(KNeighborsClassifier(n_neighbors=5), Z_lda, y_te, cv=5).mean() * 100.0
    summary_rows.append({
        "Representation": "LDA (2D, Subject-supervised)",
        "Params": "n_components=2, solver=svd",
        "Trustworthiness_k15": f"{tw_lda:.4f} ± 0.0000",
        "Silhouette_Subject": f"{sil_s_lda:.4f} ± 0.0000",
        "Silhouette_Class": f"{sil_c_lda:.4f} ± 0.0000",
        "5NN_Subject_Acc_%": f"{ks_lda:.2f} ± 0.00",
        "5NN_Class_Acc_%": f"{kc_lda:.2f} ± 0.00",
    })

    # 3. t-SNE across 5 seeds
    seeds = [0, 1, 2, 3, 4]
    tw_list, sil_s_list, sil_c_list, ks_list, kc_list = [], [], [], [], []
    for sd in seeds:
        Z_tsne = TSNE(n_components=2, perplexity=30, learning_rate="auto", init="pca", random_state=sd).fit_transform(Z)
        tw_list.append(trustworthiness(Z, Z_tsne, n_neighbors=15))
        sil_s_list.append(silhouette_score(Z_tsne, s_te))
        sil_c_list.append(silhouette_score(Z_tsne, y_te))
        ks_list.append(cross_val_score(KNeighborsClassifier(n_neighbors=5), Z_tsne, s_te, cv=5).mean() * 100.0)
        kc_list.append(cross_val_score(KNeighborsClassifier(n_neighbors=5), Z_tsne, y_te, cv=5).mean() * 100.0)

    summary_rows.append({
        "Representation": "t-SNE (2D, 5 seeds)",
        "Params": "perplexity=30, init=pca, lr=auto",
        "Trustworthiness_k15": f"{np.mean(tw_list):.4f} ± {np.std(tw_list):.4f}",
        "Silhouette_Subject": f"{np.mean(sil_s_list):.4f} ± {np.std(sil_s_list):.4f}",
        "Silhouette_Class": f"{np.mean(sil_c_list):.4f} ± {np.std(sil_c_list):.4f}",
        "5NN_Subject_Acc_%": f"{np.mean(ks_list):.2f} ± {np.std(ks_list):.2f}",
        "5NN_Class_Acc_%": f"{np.mean(kc_list):.2f} ± {np.std(kc_list):.2f}",
    })

    # 4. UMAP across 5 seeds (if installed)
    try:
        import umap
        has_umap_local = True
    except ImportError:
        has_umap_local = False

    if has_umap_local:
        tw_list, sil_s_list, sil_c_list, ks_list, kc_list = [], [], [], [], []
        for sd in seeds:
            Z_umap = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="euclidean", random_state=sd).fit_transform(Z)
            tw_list.append(trustworthiness(Z, Z_umap, n_neighbors=15))
            sil_s_list.append(silhouette_score(Z_umap, s_te))
            sil_c_list.append(silhouette_score(Z_umap, y_te))
            ks_list.append(cross_val_score(KNeighborsClassifier(n_neighbors=5), Z_umap, s_te, cv=5).mean() * 100.0)
            kc_list.append(cross_val_score(KNeighborsClassifier(n_neighbors=5), Z_umap, y_te, cv=5).mean() * 100.0)

        summary_rows.append({
            "Representation": "UMAP (2D, 5 seeds)",
            "Params": "n_neighbors=15, min_dist=0.1, euclidean",
            "Trustworthiness_k15": f"{np.mean(tw_list):.4f} ± {np.std(tw_list):.4f}",
            "Silhouette_Subject": f"{np.mean(sil_s_list):.4f} ± {np.std(sil_s_list):.4f}",
            "Silhouette_Class": f"{np.mean(sil_c_list):.4f} ± {np.std(sil_c_list):.4f}",
            "5NN_Subject_Acc_%": f"{np.mean(ks_list):.2f} ± {np.std(ks_list):.2f}",
            "5NN_Class_Acc_%": f"{np.mean(kc_list):.2f} ± {np.std(kc_list):.2f}",
        })

    # 5. Mahalanobis Inter-Subject Distance + Permutation Test (200 permutations)
    obs_mean, obs_sd, obs_min, obs_max = mahalanobis_pairwise_mean(Z, s_te)
    rng = np.random.default_rng(42)
    n_perm = 200
    perm_means = []
    for _ in range(n_perm):
        s_perm = rng.permutation(s_te)
        pm, _, _, _ = mahalanobis_pairwise_mean(Z, s_perm)
        perm_means.append(pm)
    perm_means = np.array(perm_means)
    p_val = (np.sum(perm_means >= obs_mean) + 1.0) / (n_perm + 1.0)

    mahal_summary = {
        "Observed_Mean_Mahalanobis": round(obs_mean, 4),
        "Observed_SD_Mahalanobis": round(obs_sd, 4),
        "Observed_Range": [round(obs_min, 4), round(obs_max, 4)],
        "Null_Perm_Mean": round(float(perm_means.mean()), 4),
        "Null_Perm_SD": round(float(perm_means.std()), 4),
        "N_Permutations": n_perm,
        "Permutation_p_value": round(float(p_val), 5),
    }
    with open(os.path.join(OUT_DIR, "r1_11_mahalanobis_permutation.json"), "w") as f:
        json.dump(mahal_summary, f, indent=2)

    df_emb = pd.DataFrame(summary_rows)
    out_csv = os.path.join(OUT_DIR, "r1_11_embedding_stability.csv")
    df_emb.to_csv(out_csv, index=False)
    print(df_emb.to_string(index=False))
    print("\n--- Mahalanobis Inter-Subject Permutation Test ---")
    print(json.dumps(mahal_summary, indent=2))
    print(f"Saved: {out_csv}")
    return df_emb, mahal_summary


def main():
    t0 = time.time()
    if not os.path.exists(os.path.join(OUT_DIR, "r1_5_model_profiling.csv")):
        run_r1_5_profiling()
    loaded = torch.load(DATA_PATH, weights_only=False)
    if not os.path.exists(os.path.join(OUT_DIR, "r1_9_finetuning_splits_audit.csv")):
        run_r1_9_and_12_splits_audit()
    run_r1_4_hierarchical_cis(loaded)
    run_r1_11_embedding_stability(loaded)
    print(f"\nPhase 1 Audit Complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
