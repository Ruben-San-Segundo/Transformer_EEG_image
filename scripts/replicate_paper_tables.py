"""
Fast In-Memory Replication Script for Manuscript Tables (MLWA-S-26-03220)
=========================================================================
Loads `eeg_55_95_std.pth` once into memory and executes the exact training loop
of `transformer_eeg_signal_classification.py` with identical RNG seeding
(`torch.manual_seed(42)`, `np.random.seed(42)`) before every experiment.
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from models.transformer2 import Model
from models.ITSA import ITSAIntegrator
from models.supcon_loss import SupConLoss
from models.simclr__eeg_augmentations import EEGAugmentation
from models.simclr_loss import NTXentLoss
from models.siamese_loss import TripletLoss

RESULTS_DIR = os.path.join(SCRIPT_DIR, "replication_results")
os.makedirs(RESULTS_DIR, exist_ok=True)


class FastFilteredDataset(Dataset):
    def __init__(self, all_items, all_eegs, all_valid, subject=0, phase=""):
        if subject != 0:
            if phase == "pretrain":
                idxs = [i for i, item in enumerate(all_items) if item["subject"] != subject]
            else:
                idxs = [i for i, item in enumerate(all_items) if item["subject"] == subject]
        else:
            idxs = list(range(len(all_items)))

        self.data = [all_items[i] for i in idxs]
        self.eegs = [all_eegs[i] for i in idxs]
        self.valid = [all_valid[i] for i in idxs]
        self.size = len(self.data)

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        return self.eegs[i], self.data[i]["label"]


class FastSplitter(Dataset):
    def __init__(self, dataset: FastFilteredDataset, split_path: str, split_num: int = 0, split_name: str = "train"):
        self.dataset = dataset
        loaded = torch.load(split_path, weights_only=False)
        raw_idx = loaded["splits"][split_num][split_name]
        self.split_idx = [i for i in raw_idx if self.dataset.valid[i]]
        self.size = len(self.split_idx)

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        idx = self.split_idx[i]
        return self.dataset.eegs[idx], self.dataset.data[idx]["label"], self.dataset.data[idx]["subject"]


def run_experiment(
    all_items,
    all_eegs,
    all_valid,
    split_path,
    subject=0,
    phase="",
    pretrained_net="",
    strategy="baseline",
    experiment_type="single",
    epochs=200,
    batch_size=128,
    lr=0.001,
    lr_decay_by=0.95,
    lr_decay_every=10,
    save_path="",
):
    # Reset RNG state identically to fresh process start in transformer_eeg_signal_classification.py
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    cudnn.benchmark = True

    dataset = FastFilteredDataset(all_items, all_eegs, all_valid, subject=subject, phase=phase)
    splitters = {
        sp: FastSplitter(dataset, split_path=split_path, split_num=0, split_name=sp)
        for sp in ("train", "val", "test")
    }
    loaders = {
        sp: DataLoader(
            splitters[sp],
            batch_size=batch_size,
            drop_last=(len(splitters[sp]) >= batch_size),
            shuffle=True,
        )
        for sp in ("train", "val", "test")
    }

    itsa = None
    if strategy == "itsa":
        if experiment_type in ("multi", "single", "finetune"):
            itsa = ITSAIntegrator.from_dataset(dataset, splits_path=split_path, split_num=0)
        elif experiment_type == "loso":
            itsa = ITSAIntegrator.from_dataset_loso(dataset, splits_path=split_path, split_num=0)

    model_options = {"num_heads": 4, "num_layers": 1, "d_ff": 512, "d_model": 128, "dropout": 0.4}
    if strategy in ("supcon", "simclr"):
        model = Model(**model_options, proj_dim=128)
    else:
        model = Model(**model_options)

    if strategy == "supcon":
        supcon_loss_fn = SupConLoss(temperature=0.07)
        lambda_supcon = 0.05
    if strategy == "simclr":
        augmenter = EEGAugmentation()
        criterion_simclr = NTXentLoss(temperature=0.4, device="cuda").cuda()
        lambda_simclr = 1.0 if experiment_type == "loso" else 0.05
    if strategy == "siamese":
        triplet_margin = 0.6 if experiment_type in ("multi", "single") else 0.5
        lambda_siamese = 0.3 if experiment_type in ("multi", "single") else 0.05
        criterion_triplet = TripletLoss(margin=triplet_margin).cuda()

    if pretrained_net:
        model = torch.load(pretrained_net, weights_only=False)
        if strategy in ("supcon", "simclr") and getattr(model, "proj_head", None) is None:
            model.enable_proj_head(128)
        for param in model.parameters():
            param.requires_grad = True

    model.cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_decay_every, gamma=lr_decay_by)

    best_accuracy = 0.0
    best_accuracy_val = 0.0
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        losses = {"train": 0.0, "val": 0.0, "test": 0.0}
        accuracies = {"train": 0.0, "val": 0.0, "test": 0.0}
        counts = {"train": 0, "val": 0, "test": 0}

        for split in ("train", "val", "test"):
            if split == "train":
                model.train()
                torch.set_grad_enabled(True)
            else:
                model.eval()
                torch.set_grad_enabled(False)

            for inp, target, batch_subjects in loaders[split]:
                inp = inp.cuda(non_blocking=True)
                target = target.cuda(non_blocking=True)
                batch_subjects = batch_subjects.cuda(non_blocking=True)

                if itsa is not None:
                    mode = "augment" if split == "train" else "deterministic"
                    inp = itsa.transform_batch(inp, batch_subjects, mode=mode, alpha_range=(0.5, 0.95))

                if split == "train" and strategy == "supcon":
                    output, proj = model(inp, return_proj=True)
                    loss = F.cross_entropy(output, target) + lambda_supcon * supcon_loss_fn(proj, target)
                elif split == "train" and strategy == "simclr":
                    output = model(inp)
                    loss_ce = F.cross_entropy(output, target)
                    v1 = augmenter.random_augment(inp)
                    v2 = augmenter.random_augment(inp)
                    _, z_i = model(v1, return_proj=True)
                    _, z_j = model(v2, return_proj=True)
                    loss = loss_ce + lambda_simclr * criterion_simclr(z_i, z_j)
                elif split == "train" and strategy == "siamese":
                    output = model(inp)
                    loss_ce = F.cross_entropy(output, target)
                    emb = model.get_embedding(inp)
                    loss = loss_ce + lambda_siamese * criterion_triplet(emb, target)
                else:
                    output = model(inp)
                    loss = F.cross_entropy(output, target)

                losses[split] += loss.item()
                correct = output.data.max(1)[1].eq(target.data).sum().item()
                accuracies[split] += correct / inp.size(0)
                counts[split] += 1

                if split == "train":
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

        va = accuracies["val"] / counts["val"]
        tea = accuracies["test"] / counts["test"]
        if va >= best_accuracy_val:
            best_accuracy_val = va
            best_accuracy = tea
            best_epoch = epoch

        scheduler.step()

    if save_path:
        torch.save(model, save_path)

    return {
        "best_val_acc": round(best_accuracy_val * 100, 2),
        "best_test_acc": round(best_accuracy * 100, 2),
        "best_epoch": best_epoch,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tables",
        nargs="*",
        default=["table4_single", "table6_ft80"],
        choices=[
            "table4_single",
            "table4_multi",
            "table5_loso",
            "table6_ft80",
            "table6_all_ratios",
            "table7_single_strategies",
            "table7_ft_strategies",
        ],
    )
    args = parser.parse_args()

    print("Loading eeg_55_95_std.pth into memory...")
    t0 = time.time()
    loaded = torch.load(os.path.join(SCRIPT_DIR, "data", "eeg_55_95_std.pth"), weights_only=False)
    all_items = loaded["dataset"]
    all_eegs = [item["eeg"].float().t()[20:460, :].contiguous() for item in all_items]
    all_valid = [450 <= item["eeg"].size(1) <= 600 for item in all_items]
    print(f"Dataset ready in {time.time() - t0:.1f}s ({len(all_items)} samples).")

    if "table4_single" in args.tables:
        print("\n=== Replicating Table 4: Single-Subject Baseline (Subjects 1-6) ===")
        rows = []
        paper_ref = {1: 34.38, 2: 33.98, 3: 41.80, 4: 59.77, 5: 57.03, 6: 46.88}
        for s in range(1, 7):
            t_s = time.time()
            suffix = "1" if s == 1 else "23456"
            sp = os.path.join(SCRIPT_DIR, "Splits-SingleSubject", f"block_splits_by_single_subject{suffix}.pth")
            res = run_experiment(
                all_items, all_eegs, all_valid,
                split_path=sp, subject=s, strategy="baseline", experiment_type="single",
                save_path=os.path.join(RESULTS_DIR, f"single_baseline_sub{s}.pth"),
            )
            res.update({"subject": s, "paper_test_acc": paper_ref[s], "elapsed_s": round(time.time() - t_s, 1)})
            rows.append(res)
            print(f"  Subject {s}: Val={res['best_val_acc']:.2f}% | Test={res['best_test_acc']:.2f}% (Paper: {paper_ref[s]:.2f}%) @ Ep {res['best_epoch']} [{res['elapsed_s']}s]")
        df = pd.DataFrame(rows)
        print(f"  Mean Test Acc: {df['best_test_acc'].mean():.2f}% +/- {df['best_test_acc'].std():.2f}% (Paper: 45.64% +/- 11.12%)")
        df.to_csv(os.path.join(RESULTS_DIR, "table4_single_subject_baseline.csv"), index=False)

    if "table4_multi" in args.tables:
        print("\n=== Replicating Table 4: Multi-Subject Baseline ===")
        rows = []
        for name, sp in [
            ("multi_table2_split", os.path.join(SCRIPT_DIR, "Splits-MultiSubject", "splits_multi_subject_table2.pth")),
            ("multi_by_image_split", os.path.join(SCRIPT_DIR, "data", "block_splits_by_image_all.pth")),
        ]:
            t_s = time.time()
            res = run_experiment(
                all_items, all_eegs, all_valid,
                split_path=sp, subject=0, strategy="baseline", experiment_type="multi",
                save_path=os.path.join(RESULTS_DIR, f"{name}.pth"),
            )
            res.update({"split": name, "paper_test_acc": 39.68, "elapsed_s": round(time.time() - t_s, 1)})
            rows.append(res)
            print(f"  {name}: Val={res['best_val_acc']:.2f}% | Test={res['best_test_acc']:.2f}% (Paper: 39.68%) @ Ep {res['best_epoch']} [{res['elapsed_s']}s]")
        pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "table4_multi_subject_baseline.csv"), index=False)

    if "table5_loso" in args.tables:
        print("\n=== Replicating Table 5: LOSO Baseline (Subjects 1-6) ===")
        rows = []
        paper_ref = {1: 12.63, 2: 20.64, 3: 18.88, 4: 18.23, 5: 22.92, 6: 22.40}
        for s in range(1, 7):
            t_s = time.time()
            sp = os.path.join(SCRIPT_DIR, "Splits-LOSO", f"block_splits_LOSO_subject{s}.pth")
            res = run_experiment(
                all_items, all_eegs, all_valid,
                split_path=sp, subject=0, strategy="baseline", experiment_type="loso",
                save_path=os.path.join(RESULTS_DIR, f"loso_baseline_sub{s}.pth"),
            )
            res.update({"subject": s, "paper_test_acc": paper_ref[s], "elapsed_s": round(time.time() - t_s, 1)})
            rows.append(res)
            print(f"  LOSO Subject {s}: Val={res['best_val_acc']:.2f}% | Test={res['best_test_acc']:.2f}% (Paper: {paper_ref[s]:.2f}%) @ Ep {res['best_epoch']} [{res['elapsed_s']}s]")
        df = pd.DataFrame(rows)
        print(f"  Mean LOSO Test Acc: {df['best_test_acc'].mean():.2f}% +/- {df['best_test_acc'].std():.2f}% (Paper: 19.28% +/- 3.74%)")
        df.to_csv(os.path.join(RESULTS_DIR, "table5_loso_baseline.csv"), index=False)

    if "table6_ft80" in args.tables:
        print("\n=== Replicating Table 6: Fine-Tuning 80/20 Baseline (Subjects 1-6) ===")
        rows = []
        paper_ref = {1: 45.83, 2: 53.39, 3: 60.42, 4: 72.14, 5: 67.45, 6: 60.42}
        for s in range(1, 7):
            t_s = time.time()
            suffix = "1" if s == 1 else "23456"
            sp = os.path.join(SCRIPT_DIR, "Splits-PreTrained", "forExperimentsWithTrainedModel", f"splits_fineTuning_subject{suffix}.pth")
            base_ckpt = os.path.join(SCRIPT_DIR, "transformer--PreTrainedModels", "80 percent", f"transformer2__baseModel_for_subject{s}_epoch_200.pth")
            res = run_experiment(
                all_items, all_eegs, all_valid,
                split_path=sp, subject=s, pretrained_net=base_ckpt, strategy="baseline", experiment_type="finetune",
                save_path=os.path.join(RESULTS_DIR, f"ft80_baseline_sub{s}.pth"),
            )
            res.update({"subject": s, "ratio": "80/20", "paper_test_acc": paper_ref[s], "elapsed_s": round(time.time() - t_s, 1)})
            rows.append(res)
            print(f"  FT 80/20 Subject {s}: Val={res['best_val_acc']:.2f}% | Test={res['best_test_acc']:.2f}% (Paper: {paper_ref[s]:.2f}%) @ Ep {res['best_epoch']} [{res['elapsed_s']}s]")
        df = pd.DataFrame(rows)
        print(f"  Mean FT 80/20 Test Acc: {df['best_test_acc'].mean():.2f}% +/- {df['best_test_acc'].std():.2f}% (Paper: 59.94% +/- 9.48%)")
        df.to_csv(os.path.join(RESULTS_DIR, "table6_finetune80_baseline.csv"), index=False)

    if "table6_all_ratios" in args.tables:
        print("\n=== Replicating Table 6: Fine-Tuning All Ratios (80/20 to 10/20, Subjects 1-6) ===")
        rows = []
        for ratio in [80, 70, 60, 50, 40, 30, 20, 10]:
            for s in range(1, 7):
                t_s = time.time()
                suffix = "1" if s == 1 else "23456"
                if ratio == 80:
                    sp = os.path.join(SCRIPT_DIR, "Splits-PreTrained", "forExperimentsWithTrainedModel", f"splits_fineTuning_subject{suffix}.pth")
                else:
                    sp = os.path.join(SCRIPT_DIR, "Splits-PreTrained", "forExperimentsWithTrainedModel", f"splits_fineTuning_subject{suffix}_{ratio}percent.pth")
                base_ckpt = os.path.join(SCRIPT_DIR, "transformer--PreTrainedModels", "80 percent", f"transformer2__baseModel_for_subject{s}_epoch_200.pth")
                res = run_experiment(
                    all_items, all_eegs, all_valid,
                    split_path=sp, subject=s, pretrained_net=base_ckpt, strategy="baseline", experiment_type="finetune",
                )
                res.update({"subject": s, "ratio": f"{ratio}/20", "elapsed_s": round(time.time() - t_s, 1)})
                rows.append(res)
            sub_df = pd.DataFrame([r for r in rows if r["ratio"] == f"{ratio}/20"])
            print(f"  Ratio {ratio}/20 -> Mean Test Acc: {sub_df['best_test_acc'].mean():.2f}% +/- {sub_df['best_test_acc'].std():.2f}% (Subs: {list(sub_df['best_test_acc'])})")
        pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "table6_finetune_all_ratios.csv"), index=False)

    if "table7_single_strategies" in args.tables:
        print("\n=== Replicating Table 7: Single-Subject Contrastive & Alignment Strategies ===")
        rows = []
        for strat in ["simclr", "supcon", "siamese", "itsa"]:
            for s in range(1, 7):
                t_s = time.time()
                suffix = "1" if s == 1 else "23456"
                sp = os.path.join(SCRIPT_DIR, "Splits-SingleSubject", f"block_splits_by_single_subject{suffix}.pth")
                res = run_experiment(
                    all_items, all_eegs, all_valid,
                    split_path=sp, subject=s, strategy=strat, experiment_type="single",
                )
                res.update({"strategy": strat, "subject": s, "elapsed_s": round(time.time() - t_s, 1)})
                rows.append(res)
                print(f"  Single [{strat}] Sub {s}: Val={res['best_val_acc']:.2f}% | Test={res['best_test_acc']:.2f}% @ Ep {res['best_epoch']} [{res['elapsed_s']}s]")
            sub_df = pd.DataFrame([r for r in rows if r["strategy"] == strat])
            print(f"  --> Strategy {strat} Mean Test Acc: {sub_df['best_test_acc'].mean():.2f}% +/- {sub_df['best_test_acc'].std():.2f}%")
        pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "table7_single_strategies.csv"), index=False)


if __name__ == "__main__":
    main()
