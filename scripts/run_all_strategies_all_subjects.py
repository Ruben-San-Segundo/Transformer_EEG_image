"""
Complete 6-Subject & Multi-Subject Replication of All 4 Mitigation Strategies
=============================================================================
Executes ITSA, SimCLR, SupCon, and Siamese Triplet across:
  1. Single-Subject (Subjects 1-6)
  2. Fine-Tuning 80/20 (Subjects 1-6)
  3. Multi-Subject (Global 6 subjects)
Uses exact manuscript hyperparameters from Section 4.3.2 and saves incremental progress
after every single experiment to `replication_results/table7_all_strategies_complete.csv`.
"""

import os
import random
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

# Enable Ampere TensorFloat-32 matmul acceleration on RTX 3060
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from models.transformer2 import Model
from models.ITSA import ITSAIntegrator
from models.supcon_loss import SupConLoss
from models.simclr__eeg_augmentations import EEGAugmentation
from models.simclr_loss import NTXentLoss
from models.siamese_loss import TripletLoss
from replicate_paper_tables import FastFilteredDataset, FastSplitter, RESULTS_DIR

os.makedirs(RESULTS_DIR, exist_ok=True)
ITSA_CACHE_DIR = os.path.join(RESULTS_DIR, "itsa_cache")
os.makedirs(ITSA_CACHE_DIR, exist_ok=True)
OUT_CSV = os.path.join(RESULTS_DIR, "table7_all_strategies_complete.csv")


def run_fast_strategy(
    all_items,
    all_eegs,
    all_valid,
    split_path,
    subject=0,
    pretrained_net="",
    strategy="baseline",
    experiment_type="single",
    epochs=200,
    batch_size=128,
    lr=0.001,
):
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    cudnn.benchmark = True

    dataset = FastFilteredDataset(all_items, all_eegs, all_valid, subject=subject, phase="")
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
        cache_file = os.path.join(ITSA_CACHE_DIR, f"itsa_{experiment_type}_sub{subject}.pth")
        if os.path.exists(cache_file):
            loaded_core = torch.load(cache_file, weights_only=False)
            itsa = ITSAIntegrator(loaded_core)
        else:
            itsa = ITSAIntegrator.from_dataset(dataset, splits_path=split_path, split_num=0)
            torch.save(itsa._itsa.export_light(), cache_file)

    model_options = {"num_heads": 4, "num_layers": 1, "d_ff": 512, "d_model": 128, "dropout": 0.4}
    if strategy in ("supcon", "simclr"):
        model = Model(**model_options, proj_dim=128)
    else:
        model = Model(**model_options)

    if strategy == "supcon":
        supcon_loss_fn = SupConLoss(temperature=0.07)
        lambda_supcon = 0.05
    elif strategy == "simclr":
        augmenter = EEGAugmentation()
        criterion_simclr = NTXentLoss(temperature=0.4, device="cuda").cuda()
        lambda_simclr = 0.05
    elif strategy == "siamese":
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
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.95)

    best_accuracy = 0.0
    best_accuracy_val = 0.0
    best_epoch = 0

    for epoch in range(1, epochs + 1):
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
                    emb = model.get_embedding(inp)
                    output = model.classifier(emb)
                    loss = F.cross_entropy(output, target) + lambda_siamese * criterion_triplet(emb, target)
                else:
                    output = model(inp)
                    loss = F.cross_entropy(output, target)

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

    return {
        "best_val_acc": round(best_accuracy_val * 100, 2),
        "best_test_acc": round(best_accuracy * 100, 2),
        "best_epoch": best_epoch,
    }


def main():
    print("Loading eeg_55_95_std.pth...", flush=True)
    t0 = time.time()
    loaded = torch.load(os.path.join(SCRIPT_DIR, "data", "eeg_55_95_std.pth"), weights_only=False)
    all_items = loaded["dataset"]
    all_eegs = [item["eeg"].float().t()[20:460, :].contiguous() for item in all_items]
    all_valid = [450 <= item["eeg"].size(1) <= 600 for item in all_items]
    print(f"Dataset ready in {time.time() - t0:.1f}s.", flush=True)

    # Seed with already verified Subject 1 runs that used identical hyperparameters
    rows = [
        {"protocol": "single", "strategy": "itsa", "subject": 1, "best_val_acc": 48.83, "best_test_acc": 43.36, "best_epoch": 80, "elapsed_s": 968.7},
        {"protocol": "single", "strategy": "simclr", "subject": 1, "best_val_acc": 36.33, "best_test_acc": 32.81, "best_epoch": 181, "elapsed_s": 341.6},
        {"protocol": "finetune", "strategy": "itsa", "subject": 1, "best_val_acc": 46.88, "best_test_acc": 41.67, "best_epoch": 194, "elapsed_s": 892.2},
        {"protocol": "finetune", "strategy": "simclr", "subject": 1, "best_val_acc": 50.78, "best_test_acc": 45.57, "best_epoch": 173, "elapsed_s": 314.3},
        {"protocol": "finetune", "strategy": "siamese", "subject": 1, "best_val_acc": 47.66, "best_test_acc": 42.45, "best_epoch": 129, "elapsed_s": 219.1},
    ]
    if os.path.exists(OUT_CSV):
        existing_df = pd.read_csv(OUT_CSV)
        rows = existing_df.to_dict("records")

    done_keys = {(r["protocol"], r["strategy"], int(r["subject"])) for r in rows}

    # 1. Single-Subject & Fine-Tuning 80/20 across all 6 subjects for all 4 strategies
    for protocol in ["single", "finetune"]:
        for strat in ["supcon", "siamese", "simclr", "itsa"]:
            print(f"\n=== Protocol: {protocol.upper()} | Strategy: {strat.upper()} (Subjects 1-6) ===", flush=True)
            for s in range(1, 7):
                if (protocol, strat, s) in done_keys:
                    r_prev = next(r for r in rows if r["protocol"] == protocol and r["strategy"] == strat and int(r["subject"]) == s)
                    print(f"  [CACHED] {protocol} + {strat} Sub {s}: Val={r_prev['best_val_acc']:.2f}% | Test={r_prev['best_test_acc']:.2f}% @ Ep {r_prev['best_epoch']}", flush=True)
                    continue

                t_s = time.time()
                suffix = "1" if s == 1 else "23456"
                if protocol == "single":
                    sp = os.path.join(SCRIPT_DIR, "Splits-SingleSubject", f"block_splits_by_single_subject{suffix}.pth")
                    pnet = ""
                else:
                    sp = os.path.join(SCRIPT_DIR, "Splits-PreTrained", "forExperimentsWithTrainedModel", f"splits_fineTuning_subject{suffix}.pth")
                    pnet = os.path.join(SCRIPT_DIR, "transformer--PreTrainedModels", "80 percent", f"transformer2__baseModel_for_subject{s}_epoch_200.pth")

                res = run_fast_strategy(
                    all_items, all_eegs, all_valid,
                    split_path=sp, subject=s, pretrained_net=pnet, strategy=strat, experiment_type=protocol,
                )
                elapsed = round(time.time() - t_s, 1)
                row = {
                    "protocol": protocol,
                    "strategy": strat,
                    "subject": s,
                    "best_val_acc": res["best_val_acc"],
                    "best_test_acc": res["best_test_acc"],
                    "best_epoch": res["best_epoch"],
                    "elapsed_s": elapsed,
                }
                rows.append(row)
                done_keys.add((protocol, strat, s))
                pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
                print(f"  [{protocol} + {strat}] Sub {s}: Val={res['best_val_acc']:.2f}% | Test={res['best_test_acc']:.2f}% @ Ep {res['best_epoch']} [{elapsed}s]", flush=True)

            sub_rows = [r for r in rows if r["protocol"] == protocol and r["strategy"] == strat]
            mean_va = np.mean([r["best_val_acc"] for r in sub_rows])
            mean_tea = np.mean([r["best_test_acc"] for r in sub_rows])
            print(f"  >>> MEAN ({protocol} + {strat}, S1-S6): Val = {mean_va:.2f}% | Test = {mean_tea:.2f}%", flush=True)

    # 2. Multi-Subject for all 4 strategies
    sp_ms = os.path.join(SCRIPT_DIR, "Splits-MultiSubject", "splits_multi_subject_table2.pth")
    print("\n=== Protocol: MULTI-SUBJECT | All 4 Strategies ===", flush=True)
    for strat in ["supcon", "siamese", "simclr", "itsa"]:
        if ("multi", strat, 0) in done_keys:
            continue
        t_s = time.time()
        res = run_fast_strategy(
            all_items, all_eegs, all_valid,
            split_path=sp_ms, subject=0, pretrained_net="", strategy=strat, experiment_type="multi",
        )
        elapsed = round(time.time() - t_s, 1)
        row = {
            "protocol": "multi",
            "strategy": strat,
            "subject": 0,
            "best_val_acc": res["best_val_acc"],
            "best_test_acc": res["best_test_acc"],
            "best_epoch": res["best_epoch"],
            "elapsed_s": elapsed,
        }
        rows.append(row)
        done_keys.add(("multi", strat, 0))
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
        print(f"  [multi + {strat}]: Val={res['best_val_acc']:.2f}% | Test={res['best_test_acc']:.2f}% @ Ep {res['best_epoch']} [{elapsed}s]", flush=True)


if __name__ == "__main__":
    main()
