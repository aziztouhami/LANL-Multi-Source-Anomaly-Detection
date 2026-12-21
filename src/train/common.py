"""Shared helpers for training and scoring: configs, device, seeds, moving samples, building and saving the model.

Training code never touches the evaluation ground truth (tests/test_no_label_leakage.py checks this file too).
"""
from __future__ import annotations

import logging
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.data.dataset import PairHistory  # noqa: E402
from src.data.prep_utils import check_split_hash, split_hash  # noqa: E402
from src.models.multi_source_model import MultiSourceModel  # noqa: E402
from src.utils import paths as P  # noqa: E402


# --------------------------------------------------------------------------- configs
def load_static_config(name: str) -> dict:
    """Hand-written configs (model.yaml, train.yaml) always come from configs/, also in debug mode."""
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def load_model_config() -> dict:
    return load_static_config("model.yaml")["model"]


def load_train_config() -> dict:
    return load_static_config("train.yaml")


def apply_overrides(train_cfg: dict, model_cfg: dict, assignments: list[str] | None) -> None:
    """Apply command-line `--set key=value` overrides in place (values parsed as YAML: 0.0005, true, [auth, dns]).

    Keys starting with `model.` go to the model config (e.g. model.fusion.strategy=mean, model.sources=[auth,proc]),
    every other key to the training config (e.g. learning_rate=0.0005). Unknown keys are refused, except
    model.sources (optional) and model.fusion.strategy (optional), so a typo cannot silently do nothing.
    """
    optional = {("sources",), ("fusion", "strategy")}
    for item in assignments or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        path = key.strip().split(".")
        target = train_cfg
        if path[0] == "model":
            target, path = model_cfg, path[1:]
        node = target
        for part in path[:-1]:
            if not isinstance(node.get(part), dict):
                raise KeyError(f"--set {key}: no section {part!r}")
            node = node[part]
        if path[-1] not in node and tuple(path) not in optional:
            raise KeyError(f"--set {key}: unknown key {path[-1]!r}")
        node[path[-1]] = value


def make_run_logger(name: str, log_file: Path) -> logging.Logger:
    """Log to the console and to a file next to the checkpoints (the pipeline logger writes to reports/prep/)."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s [%(name)s] %(message)s", "%H:%M:%S")
    for h in (logging.FileHandler(log_file, mode="a", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def prune_hour_cache(cache: dict, first_needed_hour: int) -> None:
    """Drop cached hour encodings that no later target hour will use (keeps memory at ~W hours)."""
    for h in [h for h in cache if h < first_needed_hour]:
        del cache[h]


# --------------------------------------------------------------------------- reproducibility and device
def set_seed(seed: int) -> None:
    """Same seed -> same initial weights and same order of training hours."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --------------------------------------------------------------------------- moving a sample to the GPU
def sample_to_device(sample: dict, device: torch.device) -> dict:
    """Copy every tensor the model reads (context hours, index maps, target) to `device`. Other fields are kept as is."""
    out = dict(sample)
    out["context"] = [h.to(device) for h in sample["context"]]
    out["context_union_idx"] = [i.to(device) for i in sample["context_union_idx"]]
    out["comp_union"] = sample["comp_union"].to(device)
    out["target"] = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in sample["target"].items()}
    return out


def pair_history_for(model_cfg: dict) -> PairHistory | None:
    """The pair-history index when the edge scorer reads it, else None (it takes time and memory to build)."""
    dim = model_cfg["edge_scorer"].get("pair_dim", 0)
    if dim not in (0, PairHistory.DIM):
        raise ValueError(f"edge_scorer.pair_dim must be 0 or {PairHistory.DIM}, got {dim}")
    return PairHistory() if dim else None


# --------------------------------------------------------------------------- model and checkpoints
def build_model(model_cfg: dict | None = None) -> MultiSourceModel:
    return MultiSourceModel(model_cfg or load_model_config())


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def checkpoint_dir(method: str) -> Path:
    return P.CHECKPOINTS / method


def save_checkpoint(path: Path, model, optimizer, epoch: int, best_metric: float, history: list,
                    model_cfg: dict, train_cfg: dict) -> None:
    """Everything needed to resume training or to score later, plus the split hash it was trained under."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "epoch": epoch,
        "best_metric": best_metric,
        "history": history,
        "model_config": model_cfg,
        "train_config": train_cfg,
        "split_hash": split_hash(),
        "saved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, path)


def load_checkpoint(path: Path, device: torch.device) -> dict:
    """Refuses a checkpoint trained under a different configs/splits.yaml (same rule as every data artifact)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    check_split_hash(ckpt, f"checkpoint {path.name}")
    return ckpt
