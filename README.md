# Transformer-Based EEG Visual Classification: Cross-Subject Generalization and Contrastive Learning Strategies

Official code, exact data-split indices, and reproducibility package for the paper:
**Transformer-Based EEG Visual Classification: Cross-Subject Generalization and Contrastive Learning Strategies**
*María Cañero-López, Iván Martín-Fernández, Manuel Gil-Martín, Rubén San-Segundo*
(Grupo de Tecnología del Habla y Aprendizaje Automático, E.T.S.I. de Telecomunicación, Universidad Politécnica de Madrid, Spain)

## Repository Structure

```text
.
├── models/
│   ├── transformer2.py              # Lightweight Transformer Encoder (219,944 params)
│   ├── EEGChannelNet.py             # Baseline EEGChannelNet (5,490,978 params; Palazzo et al.)
│   ├── layers.py                    # Building blocks for EEGChannelNet
│   ├── ITSA.py                      # Riemannian Recentering (ITSA-Rec) & Full ITSA Procrustes
│   ├── supcon_loss.py               # Supervised Contrastive Loss (SupCon)
│   ├── simclr_loss.py               # NT-Xent Loss (SimCLR)
│   ├── simclr__eeg_augmentations.py # Label-preserving EEG augmentations
│   └── siamese_loss.py              # Siamese Triplet Loss
├── splits/
│   ├── MultiSubject/                # Exact Multi-Subject train/val/test indices
│   ├── SingleSubject/               # Exact Single-Subject indices (Subj 1 and Subj 2-6)
│   ├── LOSO/                        # Exact Leave-One-Subject-Out indices (Subj 1-6)
│   ├── PreTraining/                 # 5-subject pre-training splits (80/20 train/val; test=[])
│   └── FineTuning/                  # Target-subject fine-tuning splits (10/20 to 80/20, fixed test)
├── scripts/
│   ├── replicate_paper_tables.py
│   ├── run_all_strategies_all_subjects.py
│   ├── run_r1_phase1_audit.py           # Profiling, split audit, hierarchical CIs, embedding stability
│   ├── run_r1_1_blockwise_splits.py     # Contiguous-block & strict image-disjoint evaluation
│   ├── run_r1_3_multiseed_stats.py      # 5-seed runs & McNemar / paired t-tests
│   ├── run_r1_6_contrastive_ablation.py # Contrastive hyperparameter sensitivity study
│   ├── run_r1_7_and_8_loso_full_itsa.py # Full ITSA (Procrustes) vs ITSA-Rec & LOSO Test table
│   └── visual_analysis.py               # Mahalanobis, t-SNE, UMAP, LDA & confusion matrix
├── results/                         # CSV/JSON summaries of all reported tables
└── requirements.txt
```

## Dataset Setup

1. Download the official preprocessed **EEG-ImageNet** dataset (`eeg_55_95_std.pth`) from Palazzo et al. (2021).
2. Place `eeg_55_95_std.pth` inside a `data/` directory at the repository root.
3. **Preprocessing & Channel Ordering:**
   - Valid trials are filtered by duration: `450 <= T <= 600` samples (11,940 valid trials from 11,965 raw trials across 6 subjects and 40 balanced ImageNet classes).
   - Each trial is cropped to `[20:460]` (440 time steps at 1,000 Hz).
   - Native 128-channel ordering from `eeg_55_95_std.pth` is preserved without reordering.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing Key Experiments

```bash
# 1. Model profiling (params, FLOPs, latency), splits audit, hierarchical CIs & embedding stability
python scripts/run_r1_phase1_audit.py

# 2. Block-wise & strict image-disjoint split evaluation
python scripts/run_r1_1_blockwise_splits.py

# 3. 5-seed evaluation & paired statistical tests (Transformer vs EEGChannelNet & contrastive losses)
python scripts/run_r1_3_multiseed_stats.py

# 4. Contrastive hyperparameter sensitivity / ablation study
python scripts/run_r1_6_contrastive_ablation.py

# 5. Complete LOSO held-out test evaluation (ITSA-Rec vs Full ITSA + contrastive strategies)
python scripts/run_r1_7_and_8_loso_full_itsa.py
```

## Checkpoint Selection Rule

For all protocols, model checkpoints are selected exclusively by highest validation accuracy on the held-out validation partition, and test accuracy is reported at that selected checkpoint without accessing test labels during training or model selection.
