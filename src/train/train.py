"""Train MultiSourceModel on self-supervised edge existence (the evaluation ground truth is never used).

One step = one target hour t of the train split (hours 24-191). The model sees the 24 previous hours (all four
sources) and must separate the real edges of hour t (target 1) from sampled non-edges (target 0): binary cross-entropy.
After every epoch the same task is measured on the validation hours 192-239 with FIXED negatives (loss, average
precision, ROC-AUC). The epoch with the best validation AP is kept; training stops after `early_stopping_patience`
epochs without improvement.

Outputs in checkpoints/<method>/: best.pt, last.pt, history.json, train.log

    python src/train/train.py                                                     # full run (configs/train.yaml)
    python src/train/train.py --epochs 1 --max-train-hours 3 --max-val-hours 2    # quick smoke run
    python src/train/train.py --resume                                            # continue from last.pt
    python src/train/train.py --method-name ms_mean --set model.fusion.strategy=mean     # an experiment
    python src/train/train.py --method-name only_auth --set "model.sources=[auth]"

Experiments (scripts/run_experiments.sh) differ only by --method-name and --set: each one gets its own
checkpoints/<method>/ and data/scores/<method>/ folder, and the resolved configs are stored in the checkpoint.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.data.dataset import TemporalEdgeDataset, collate_single  # noqa: E402
from src.train.common import (build_model, checkpoint_dir, count_parameters, load_checkpoint, load_model_config,  # noqa: E402
                              load_train_config, make_run_logger, apply_overrides, pair_history_for, pick_device,
                              prune_hour_cache, sample_to_device, save_checkpoint, set_seed)
from src.train.link_metrics import average_precision, roc_auc  # noqa: E402


def train_one_epoch(model, loader, optimizer, device, grad_clip: float, log, log_every: int) -> dict:
    """One pass over the training hours. Returns the mean loss per hour and the number of steps."""
    model.train()
    loss_fn = nn.BCEWithLogitsLoss()
    losses = []
    t0 = time.time()
    for step, sample in enumerate(loader, 1):
        sample = sample_to_device(sample, device)
        logits = model(sample)["logits"]
        loss = loss_fn(logits, sample["target"]["label"])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at target hour {sample['t']}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        losses.append(loss.item())
        if step % log_every == 0:
            log.info(f"  step {step}/{len(loader)}  hour {sample['t']}  loss {np.mean(losses[-log_every:]):.4f}"
                     f"  ({(time.time() - t0) / step:.1f}s/step)")
    return {"train_loss": float(np.mean(losses)) if losses else float("nan"), "train_steps": len(losses)}


@torch.no_grad()
def validate(model, dataset, device) -> dict:
    """Edge-existence quality on the validation hours: loss, AP and ROC-AUC over all target pairs pooled."""
    model.eval()
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss, n_pairs = 0.0, 0
    ys, scores = [], []
    cache: dict = {}                  # validation hours are consecutive: reuse each context hour's encoding
    for i in range(len(dataset)):
        sample = sample_to_device(dataset[i], device)
        logits = model(sample, hour_cache=cache)["logits"]
        target = sample["target"]["label"]
        total_loss += loss_fn(logits, target).item()
        n_pairs += target.numel()
        ys.append(target.cpu().numpy())
        scores.append(logits.float().cpu().numpy())
        prune_hour_cache(cache, sample["t"] + 1 - dataset.W)
    y, s = np.concatenate(ys), np.concatenate(scores)
    return {"val_loss": total_loss / max(n_pairs, 1), "val_ap": average_precision(y, s), "val_roc_auc": roc_auc(y, s),
            "val_pairs": n_pairs, "val_positive_share": float(y.mean()) if len(y) else float("nan")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--epochs", type=int, default=None, help="override configs/train.yaml")
    ap.add_argument("--max-train-hours", type=int, default=None, help="use only the first N training hours (smoke run)")
    ap.add_argument("--max-val-hours", type=int, default=None, help="use only the first N validation hours (smoke run)")
    ap.add_argument("--device", default=None, help="cpu, cuda, mps or auto (default: configs/train.yaml)")
    ap.add_argument("--resume", action="store_true", help="continue from checkpoints/<method>/last.pt")
    ap.add_argument("--method-name", default=None, help="run name (checkpoint and score folder); default from train.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. learning_rate=0.0005 or model.fusion.strategy=attention")
    args = ap.parse_args()

    cfg = load_train_config()
    model_cfg = load_model_config()
    apply_overrides(cfg, model_cfg, args.set)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.method_name:
        cfg["method_name"] = args.method_name
    out_dir = checkpoint_dir(cfg["method_name"])
    log = make_run_logger("train", out_dir / "train.log")
    device = pick_device(args.device or cfg["device"])
    set_seed(cfg["seed"])

    # ---- data: train hours with fresh negatives each epoch, validation hours with fixed negatives (epoch 0)
    mtp = cfg["max_target_positives"]
    pairs = pair_history_for(model_cfg)
    train_ds = TemporalEdgeDataset("train", mode="train", seed=cfg["seed"], max_target_positives=mtp, pair_history=pairs)
    val_ds = TemporalEdgeDataset("val", mode="train", seed=cfg["seed"], epoch=0, max_target_positives=mtp,
                                 pair_history=pairs)
    if args.max_train_hours:
        train_ds.targets = train_ds.targets[: args.max_train_hours]
    if args.max_val_hours:
        val_ds.targets = val_ds.targets[: args.max_val_hours]

    # ---- model and optimiser
    model = build_model(model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    start_epoch, best_ap, history, stale = 0, -math.inf, [], 0
    if args.resume:
        ckpt = load_checkpoint(out_dir / "last.pt", device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch, best_ap, history = ckpt["epoch"] + 1, ckpt["best_metric"], ckpt["history"]
        best_idx = max((i for i, h in enumerate(history) if h["val_ap"] == best_ap), default=len(history) - 1)
        stale = len(history) - 1 - best_idx           # epochs since the best one, for early stopping
        log.info(f"resumed from epoch {ckpt['epoch']} (best val AP {best_ap:.4f})")

    if args.set:
        log.info(f"run {cfg['method_name']} overrides: {' '.join(args.set)}")
    log.info(f"device {device} | {count_parameters(model):,} parameters | train hours {len(train_ds)} "
             f"| val hours {len(val_ds)} | epochs {cfg['epochs']}")

    for epoch in range(start_epoch, cfg["epochs"]):
        t0 = time.time()
        train_ds.set_epoch(epoch)                     # new negatives every epoch, deterministic in (seed, epoch, hour)
        loader = torch.utils.data.DataLoader(
            train_ds, batch_size=1, shuffle=cfg["shuffle"], collate_fn=collate_single, num_workers=cfg["num_workers"],
            generator=torch.Generator().manual_seed(cfg["seed"] + epoch))
        row = {"epoch": epoch}
        row.update(train_one_epoch(model, loader, optimizer, device, cfg["grad_clip_norm"], log, cfg["log_every"]))
        row.update(validate(model, val_ds, device))
        row["epoch_sec"] = round(time.time() - t0, 1)
        history.append(row)

        improved = row["val_ap"] > best_ap
        if improved:
            best_ap, stale = row["val_ap"], 0
            save_checkpoint(out_dir / "best.pt", model, optimizer, epoch, best_ap, history, model_cfg, cfg)
        else:
            stale += 1
        save_checkpoint(out_dir / "last.pt", model, optimizer, epoch, best_ap, history, model_cfg, cfg)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        log.info(f"epoch {epoch}: train loss {row['train_loss']:.4f} | val loss {row['val_loss']:.4f} "
                 f"AP {row['val_ap']:.4f} ROC {row['val_roc_auc']:.4f} | {row['epoch_sec']:.0f}s"
                 f"{'  <- best' if improved else ''}")
        if stale >= cfg["early_stopping_patience"]:
            log.info(f"early stopping: no validation AP gain for {stale} epochs")
            break

    log.info(f"done. best validation AP {best_ap:.4f} -> {out_dir / 'best.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
