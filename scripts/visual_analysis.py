"""
Visual Classification Analysis & Representation Geometry (Sections 3.6 & 4.6 of Paper)
======================================================================================
Computes and plots:
1. Pairwise Mahalanobis Distance Matrix across subjects (Eq. 3.20-3.23, Fig. 2)
2. Global Inter-Subject 2D Projections: t-SNE, UMAP, and LDA (Fig. 3)
3. Single-Class Inter-Subject Projections with Subject Centroids (Fig. 4)
4. Per-Subject 40-Class UMAP Grids (Fig. 5)
5. Consensus Class-Proximity Graph in 128D space across the 6 subjects (Fig. 6)
6. Row-Normalized 40-Class Confusion Matrix & Top Confused Class Pairs (Fig. 7 & Table 9)
"""

import argparse
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

# Ensure models package is importable when loading pickled checkpoints
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

# WordNet synset ID -> Human-readable name (40 ImageNet classes in Palazzo et al.)
SYNSET_TO_NAME = {
    "n02106662": "German shepherd",
    "n02124075": "Egyptian cat",
    "n02281787": "Lycaenid butterfly",
    "n02389026": "Sorrel horse",
    "n02492035": "Capuchin monkey",
    "n02504458": "African elephant",
    "n02510455": "Giant panda",
    "n02607072": "Anemone fish",
    "n02690373": "Airliner",
    "n02906734": "Broom",
    "n02951358": "Canoe",
    "n02992529": "Cellular telephone",
    "n03063599": "Coffee mug",
    "n03100240": "Convertible",
    "n03180011": "Desktop computer",
    "n03197337": "Digital watch",
    "n03272010": "Electric guitar",
    "n03272562": "Electric locomotive",
    "n03297495": "Espresso maker",
    "n03376595": "Folding chair",
    "n03445777": "Golf ball",
    "n03452741": "Grand piano",
    "n03584829": "Iron",
    "n03590841": "Jack-o'-lantern",
    "n03709823": "Mailbag",
    "n03773504": "Missile",
    "n03775071": "Mitten",
    "n03792782": "Mountain bike",
    "n03792972": "Mountain tent",
    "n03877472": "Pajama",
    "n03888257": "Parachute",
    "n03982430": "Pool table",
    "n04044716": "Radio telescope",
    "n04069434": "Reflex camera",
    "n04086273": "Revolver",
    "n04120489": "Running shoe",
    "n07753592": "Banana",
    "n07873807": "Pizza",
    "n11939491": "Daisy",
    "n13054560": "Bolete mushroom",
}


def get_class_names(raw_labels):
    names = []
    for idx, syn in enumerate(raw_labels):
        s = str(syn)
        names.append(SYNSET_TO_NAME.get(s, f"Class {idx} ({s})"))
    return names


@torch.no_grad()
def extract_features_and_predictions(model, dataset_items, time_low=20, time_high=460, batch_size=256, device="cuda"):
    """Extract 128D encoder embeddings (before linear classifier) and logits."""
    model.eval()
    model.to(device)

    embeddings_list = []
    logits_list = []
    labels_list = []
    subjects_list = []

    valid_items = [item for item in dataset_items if 450 <= item["eeg"].size(1) <= 600]

    for start in range(0, len(valid_items), batch_size):
        batch = valid_items[start : start + batch_size]
        x = torch.stack([
            item["eeg"].float().t()[time_low:time_high, :].contiguous()
            for item in batch
        ], dim=0).to(device)

        if hasattr(model, "get_embedding"):
            emb = model.get_embedding(x)
        else:
            # Fallback for old pickled checkpoints if get_embedding is not bound
            if x.dim() == 4:
                x = x.squeeze(1).permute(0, 2, 1)
            h = model.embedding(x)
            h = model.pos_encoder(h)
            h = model.dropout(h)
            for layer in model.encoder_layers:
                h = layer(h, None)
            emb = h.mean(dim=1)

        logits = model.classifier(emb)
        embeddings_list.append(emb.cpu().numpy())
        logits_list.append(logits.cpu().numpy())
        labels_list.extend(int(item["label"]) for item in batch)
        subjects_list.extend(int(item["subject"]) for item in batch)

    return (
        np.concatenate(embeddings_list, axis=0),
        np.concatenate(logits_list, axis=0),
        np.array(labels_list, dtype=np.int64),
        np.array(subjects_list, dtype=np.int64),
    )


def compute_mahalanobis_matrix(embeddings, subjects, reg_lambda=1e-3, out_dir="."):
    """
    Compute Pairwise Mahalanobis Distance Matrix across the 6 subjects
    following Equations (20)-(23) of the manuscript.
    """
    unique_subjs = sorted(np.unique(subjects))
    S = len(unique_subjs)
    d = embeddings.shape[1]

    centroids = {}
    covs = {}
    for s in unique_subjs:
        z_s = embeddings[subjects == s]
        centroids[s] = np.mean(z_s, axis=0)
        covs[s] = np.cov(z_s, rowvar=False, ddof=1)

    sigma_pool = sum(covs.values()) / S + reg_lambda * np.eye(d)
    sigma_inv = np.linalg.inv(sigma_pool)

    dist_matrix = np.zeros((S, S), dtype=np.float64)
    for i, s_i in enumerate(unique_subjs):
        for j, s_j in enumerate(unique_subjs):
            diff = centroids[s_i] - centroids[s_j]
            val = float(diff.T @ sigma_inv @ diff)
            dist_matrix[i, j] = np.sqrt(max(val, 0.0))

    df = pd.DataFrame(
        dist_matrix,
        index=[f"Subject {s}" for s in unique_subjs],
        columns=[f"Subject {s}" for s in unique_subjs],
    )
    df.to_csv(os.path.join(out_dir, "mahalanobis_distance_matrix.csv"))

    fig, ax = plt.subplots(figsize=(7, 5.8))
    sns.heatmap(
        df,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        cbar_kws={"label": "Mahalanobis Distance $D_M(s_i, s_j)$"},
        ax=ax,
    )
    ax.set_title("Pairwise Mahalanobis Distance Matrix Across Subjects")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_mahalanobis_matrix.png"), dpi=300)
    plt.close(fig)
    return df


def plot_global_intersubject_projections(embeddings, subjects, out_dir=".", max_points=3000):
    """Plot 2D t-SNE, UMAP, and LDA colored by subject (Figure 3 of Paper)."""
    rng = np.random.RandomState(42)
    if len(embeddings) > max_points:
        idx = rng.choice(len(embeddings), size=max_points, replace=False)
        Z = embeddings[idx]
        S = subjects[idx]
    else:
        Z, S = embeddings, subjects

    methods = []
    # 1. t-SNE
    tsne_2d = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto").fit_transform(Z)
    methods.append(("t-SNE", tsne_2d))

    # 2. UMAP
    if HAS_UMAP:
        umap_2d = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="euclidean", random_state=42).fit_transform(Z)
        methods.append(("UMAP", umap_2d))

    # 3. LDA (supervised by subject ID)
    lda_2d = LinearDiscriminantAnalysis(n_components=2).fit_transform(Z, S)
    methods.append(("LDA (by Subject)", lda_2d))

    fig, axes = plt.subplots(1, len(methods), figsize=(5.5 * len(methods), 4.8))
    if len(methods) == 1:
        axes = [axes]

    palette = sns.color_palette("tab10", 6)
    for ax, (name, coords) in zip(axes, methods):
        for s_idx, s in enumerate(sorted(np.unique(S))):
            mask = S == s
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=10,
                alpha=0.65,
                color=palette[s_idx],
                label=f"Subject {s}",
            )
        ax.set_title(f"Global Inter-Subject {name}")
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.legend(markerscale=2, fontsize=8, loc="best")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_global_intersubject_projections.png"), dpi=300)
    plt.close(fig)


def plot_single_class_intersubject(embeddings, labels, subjects, target_class=0, class_name="Class 0", out_dir="."):
    """Plot single-class samples colored by subject with centroids (Figure 4 of Paper)."""
    mask = labels == target_class
    Z_c = embeddings[mask]
    S_c = subjects[mask]

    if HAS_UMAP:
        coords = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(Z_c)
        proj_name = "UMAP"
    else:
        coords = TSNE(n_components=2, perplexity=20, random_state=42).fit_transform(Z_c)
        proj_name = "t-SNE"

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    palette = sns.color_palette("tab10", 6)
    for s_idx, s in enumerate(sorted(np.unique(S_c))):
        s_mask = S_c == s
        pts = coords[s_mask]
        ax.scatter(pts[:, 0], pts[:, 1], s=28, alpha=0.65, color=palette[s_idx], label=f"Subject {s}")
        centroid = pts.mean(axis=0)
        ax.scatter(
            centroid[0],
            centroid[1],
            s=160,
            marker="X",
            color=palette[s_idx],
            edgecolors="black",
            linewidths=1.5,
        )

    ax.set_title(f"{proj_name} of {class_name} Across Subjects (Centroids = X)")
    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_single_class_intersubject.png"), dpi=300)
    plt.close(fig)


def plot_per_subject_40classes(embeddings, labels, subjects, out_dir="."):
    """Plot 2x3 grid of per-subject 40-class UMAP embeddings (Figure 5 of Paper)."""
    unique_subjs = sorted(np.unique(subjects))
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    axes = axes.flatten()

    for idx, s in enumerate(unique_subjs):
        ax = axes[idx]
        mask = subjects == s
        Z_s = embeddings[mask]
        L_s = labels[mask]

        if HAS_UMAP:
            coords = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(Z_s)
            pname = "UMAP"
        else:
            coords = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(Z_s)
            pname = "t-SNE"

        sc = ax.scatter(coords[:, 0], coords[:, 1], c=L_s, cmap="tab20", s=8, alpha=0.75)
        ax.set_title(f"Subject {s} — 40 Classes ({pname})")
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig5_per_subject_40classes.png"), dpi=300)
    plt.close(fig)


def build_consensus_class_proximity_graph(embeddings, labels, subjects, class_names, k=5, min_consensus=2, out_dir="."):
    """
    Build the Consensus Class-Proximity Graph in 128D space across the 6 subjects
    following Section 3.6.3 & Figure 6 of the paper.
    """
    unique_subjs = sorted(np.unique(subjects))
    num_classes = 40
    edge_counts = defaultdict(int)

    for s in unique_subjs:
        mask_s = subjects == s
        Z_s = embeddings[mask_s]
        L_s = labels[mask_s]

        # Compute L2-normalized class centroids in 128D space
        centroids = np.zeros((num_classes, Z_s.shape[1]), dtype=np.float64)
        for c in range(num_classes):
            z_sc = Z_s[L_s == c]
            if len(z_sc) > 0:
                c_vec = z_sc.mean(axis=0)
                norm = np.linalg.norm(c_vec)
                centroids[c] = c_vec / (norm + 1e-12)

        # Pairwise Euclidean distance between normalized centroids
        dists = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=-1)
        np.fill_diagonal(dists, np.inf)

        # Mutual k-NN edges per subject
        knn_sets = [set(np.argsort(dists[c])[:k]) for c in range(num_classes)]
        for i in range(num_classes):
            for j in range(i + 1, num_classes):
                if j in knn_sets[i] and i in knn_sets[j]:
                    edge_counts[(i, j)] += 1

    # Save edge table
    rows = []
    for (i, j), count in sorted(edge_counts.items(), key=lambda x: (-x[1], x[0])):
        rows.append({
            "class_i": i,
            "name_i": class_names[i],
            "class_j": j,
            "name_j": class_names[j],
            "consensus_subjects": count,
        })
    edge_df = pd.DataFrame(rows)
    edge_df.to_csv(os.path.join(out_dir, "consensus_class_proximity_edges.csv"), index=False)

    # Plot spring/circular layout of consensus edges (weight >= min_consensus)
    fig, ax = plt.subplots(figsize=(10, 10))
    angles = np.linspace(0, 2 * np.pi, num_classes, endpoint=False)
    pos = {c: (np.cos(angles[c]), np.sin(angles[c])) for c in range(num_classes)}

    for (i, j), w in edge_counts.items():
        if w >= min_consensus:
            x0, y0 = pos[i]
            x1, y1 = pos[j]
            alpha = min(0.2 + 0.15 * w, 0.95)
            lw = 0.6 * w
            color = "#d95f02" if w >= 3 else "#7570b3"
            ax.plot([x0, x1], [y0, y1], color=color, linewidth=lw, alpha=alpha, zorder=1)

    for c in range(num_classes):
        x, y = pos[c]
        ax.scatter(x, y, s=220, color="#1b9e77", edgecolors="black", zorder=2)
        lbl_x, lbl_y = x * 1.13, y * 1.13
        ha = "left" if x >= 0 else "right"
        ax.text(lbl_x, lbl_y, f"{c}: {class_names[c]}", fontsize=7.5, ha=ha, va="center")

    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.axis("off")
    ax.set_title(f"Consensus Class-Proximity Graph in 128D Space (k={k}, Consensus >= {min_consensus} Subjects)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig6_consensus_class_proximity_graph.png"), dpi=300)
    plt.close(fig)
    return edge_df


def compute_confusion_and_top_pairs(logits, labels, class_names, out_dir=".", top_n=15):
    """
    Compute Row-Normalized Confusion Matrix (%) and Top Confused Class Pairings
    (Figure 7 & Table 9 of Paper).
    """
    preds = np.argmax(logits, axis=1)
    cm = confusion_matrix(labels, preds, labels=list(range(40)))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm * 100.0, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(
        cm_norm,
        cmap="Blues",
        xticklabels=[f"{i}" for i in range(40)],
        yticklabels=[f"{i}: {class_names[i]}" for i in range(40)],
        cbar_kws={"label": "Row-Normalized Percentage (%)"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Class Index")
    ax.set_ylabel("True Class")
    ax.set_title("Row-Normalized 40-Class Confusion Matrix (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig7_confusion_matrix_40classes.png"), dpi=300)
    plt.close(fig)

    # Extract top off-diagonal confused pairings
    off_diag = []
    for i in range(40):
        for j in range(40):
            if i != j and cm[i, j] > 0:
                off_diag.append({
                    "true_class_id": i,
                    "true_class_name": class_names[i],
                    "pred_class_id": j,
                    "pred_class_name": class_names[j],
                    "error_rate_pct": round(float(cm_norm[i, j]), 2),
                    "count": int(cm[i, j]),
                    "total_true": int(row_sums[i, 0]),
                })
    off_diag.sort(key=lambda x: (-x["error_rate_pct"], -x["count"]))
    df_top = pd.DataFrame(off_diag[:top_n])
    df_top.to_csv(os.path.join(out_dir, "table9_top_confused_class_pairs.csv"), index=False)
    return cm_norm, df_top


def main():
    parser = argparse.ArgumentParser(description="Visual Classification Analysis (Sec. 3.6 & 4.6)")
    parser.add_argument("-ed", "--eeg-dataset", default="data/eeg_55_95_std.pth")
    parser.add_argument("-m", "--model-path", required=True, help="Path to trained model .pth")
    parser.add_argument("-sp", "--splits-path", default="", help="Optional split path to evaluate test split confusion matrix")
    parser.add_argument("-o", "--out-dir", default="analysis_outputs")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Loading dataset from {args.eeg_dataset}...")
    loaded_data = torch.load(args.eeg_dataset, weights_only=False)
    dataset_items = loaded_data["dataset"]
    class_names = get_class_names(loaded_data["labels"])

    print(f"Loading model from {args.model_path}...")
    model = torch.load(args.model_path, map_location=args.device, weights_only=False)

    print("Extracting 128D embeddings across all subjects...")
    embeddings, logits, labels, subjects = extract_features_and_predictions(
        model, dataset_items, device=args.device
    )

    print("1. Computing Pairwise Mahalanobis Distance Matrix (Fig. 2)...")
    df_maha = compute_mahalanobis_matrix(embeddings, subjects, out_dir=args.out_dir)
    print(df_maha.round(2))

    print("2. Generating Global Inter-Subject Projections: t-SNE, UMAP, LDA (Fig. 3)...")
    plot_global_intersubject_projections(embeddings, subjects, out_dir=args.out_dir)

    print("3. Generating Single-Class Inter-Subject Projection (Fig. 4)...")
    plot_single_class_intersubject(
        embeddings, labels, subjects, target_class=0, class_name=class_names[0], out_dir=args.out_dir
    )

    print("4. Generating Per-Subject 40-Class Projections (Fig. 5)...")
    plot_per_subject_40classes(embeddings, labels, subjects, out_dir=args.out_dir)

    print("5. Building Consensus Class-Proximity Graph in 128D Space (Fig. 6)...")
    edge_df = build_consensus_class_proximity_graph(
        embeddings, labels, subjects, class_names, k=5, min_consensus=2, out_dir=args.out_dir
    )
    print("Top consensus class pairs:\n", edge_df.head(10))

    print("6. Computing 40-Class Confusion Matrix & Top Confused Pairs (Fig. 7 & Table 9)...")
    if args.splits_path and os.path.exists(args.splits_path):
        sp = torch.load(args.splits_path, weights_only=False)["splits"][0]["test"]
        test_items = [dataset_items[i] for i in sp if i < len(dataset_items)]
        _, te_logits, te_labels, _ = extract_features_and_predictions(
            model, test_items, device=args.device
        )
        _, df_top = compute_confusion_and_top_pairs(te_logits, te_labels, class_names, out_dir=args.out_dir)
    else:
        _, df_top = compute_confusion_and_top_pairs(logits, labels, class_names, out_dir=args.out_dir)
    print("Top confused class pairs:\n", df_top.head(10))
    print(f"All visual analysis artifacts saved to: {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
