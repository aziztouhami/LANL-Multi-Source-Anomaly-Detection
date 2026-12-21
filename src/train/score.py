"""Write the trained model's anomaly scores -> data/scores/<method>/hour_HHHH.npy for every hour of val, test and quiet.

score = -logit. The model outputs the log-odds that an edge EXISTS given the previous 24 hours, so an edge it did not
expect gets a low logit and therefore a HIGH anomaly score (higher = more suspicious, as src/eval/evaluate.py expects).
Each file holds one float32 per edge of that hour, in the edge_index order of the window file (TemporalEdgeDataset
mode="score"), exactly like src/eval/baselines.py. A meta.json marks the method as complete for evaluate.py.

    python src/train/score.py                                   # uses checkpoints/<method>/best.pt
    python src/train/score.py --checkpoint path/to/model.pt --force
then
    python src/eval/evaluate.py --methods random train_rarity novelty causal_rarity src_fanout multi_source
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.data.dataset import TemporalEdgeDataset  # noqa: E402
from src.data.prep_utils import save_json, split_hash  # noqa: E402
from src.train.common import (build_model, checkpoint_dir, load_checkpoint, load_train_config, make_run_logger,  # noqa: E402
                              pair_history_for, pick_device, prune_hour_cache, sample_to_device)
from src.utils import paths as P  # noqa: E402

SCORED_SPLITS = ("val", "test", "quiet")     # hours 192-887: what evaluate.py reads (thresholds on val, results on test)


@torch.no_grad()
def score_split(model, dataset: TemporalEdgeDataset, out_dir: Path, device, force: bool, log) -> int:
    """Score every target hour of one split in chronological order (so context encodings can be reused)."""
    model.eval()
    cache: dict = {}
    written = 0
    for i, t in enumerate(dataset.targets):
        path = out_dir / f"hour_{t:04d}.npy"
        if path.exists() and not force:
            continue
        sample = sample_to_device(dataset[i], device)
        logits = model(sample, hour_cache=cache)["logits"]
        scores = (-logits).float().cpu().numpy().astype(np.float32)
        if len(scores) != sample["target"]["n_edges"]:
            raise RuntimeError(f"hour {t}: {len(scores)} scores for {sample['target']['n_edges']} edges")
        np.save(path, scores)
        written += 1
        prune_hour_cache(cache, t + 1 - dataset.W)    # the next hour's context starts at t + 1 - W
        if written % 24 == 0:
            log.info(f"  {dataset.split}: hour {t} done ({written} written)")
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, default=None, help="default: checkpoints/<method>/best.pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--force", action="store_true", help="rewrite hours that already have a score file")
    ap.add_argument("--method-name", default=None, help="run to score (same name as in train.py); default from train.yaml")
    args = ap.parse_args()

    cfg = load_train_config()
    method = args.method_name or cfg["method_name"]
    ckpt_path = args.checkpoint or checkpoint_dir(method) / "best.pt"
    out_dir = P.SCORES / method
    out_dir.mkdir(parents=True, exist_ok=True)
    log = make_run_logger("score", checkpoint_dir(method) / "score.log")
    device = pick_device(args.device or cfg["device"])

    ckpt = load_checkpoint(ckpt_path, device)          # refuses a checkpoint from another split
    model = build_model(ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    log.info(f"scoring with {ckpt_path} (epoch {ckpt['epoch']}, val AP {ckpt['best_metric']:.4f}) on {device}")

    t0 = time.time()
    hours = []
    pairs = pair_history_for(ckpt["model_config"])
    for split in SCORED_SPLITS:
        ds = TemporalEdgeDataset(split, mode="score", pair_history=pairs)
        n = score_split(model, ds, out_dir, device, args.force, log)
        hours += ds.targets
        log.info(f"{split}: {len(ds)} hours, {n} written")

    save_json({"method": method, "hours": [min(hours), max(hours)], "n_hours": len(hours), "uses_labels": False,
               "split_hash": split_hash(), "definition": "-logit of MultiSourceModel edge-existence prediction "
               "(24 context hours, all four sources)", "checkpoint": P.rel(ckpt_path), "checkpoint_epoch": ckpt["epoch"],
               "model_sources": ckpt["model_config"].get("sources") or ["auth", "proc", "flows", "dns"],
               "fusion_strategy": ckpt["model_config"]["fusion"].get("strategy", "concat"),
               "pair_dim": ckpt["model_config"]["edge_scorer"].get("pair_dim", 0),
               "elapsed_sec": round(time.time() - t0, 1)}, out_dir / "meta.json")
    log.info(f"done in {time.time() - t0:.0f}s -> {P.rel(out_dir)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
