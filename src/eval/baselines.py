"""Step 9: non-learned baselines -> data/scores/<method>/hour_HHHH.npy (float32, aligned with each hour's edge_index).

No labels are read here: every score is computed from the window files and the train-only vocab artifacts.
  random          uniform random scores (seed 495, per hour) -- sanity floor
  train_rarity    -log((1 + train_count(src,dst)) / (1 + total_train_edge_events)); frozen train counts
                  (note: train contains 50 red-team events, so their pairs count as "known")
  novelty         edge_prior_hours == 0 first, ties broken by train_rarity
  causal_rarity   -log((1 + edge_prior_hours) / (1 + t)); uses all PAST hours, never the future
  src_fanout      number of never-seen-before destinations of the source host this hour (edges with edge_prior_hours == 0),
                  assigned to each of its edges; ties broken by causal_rarity (lateral-movement heuristic)

    python src/eval/baselines.py [--force] [--methods ...]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.feature_spec import FeatureSpec  # noqa: E402
from src.data.prep_utils import check_split_hash, load_json, make_logger, save_json, split_hash  # noqa: E402
from src.utils import paths as P  # noqa: E402

METHODS = ["random", "train_rarity", "novelty", "causal_rarity", "src_fanout"]
KEY_MULT = 1 << 20
SEED = 495


class Context:
    def __init__(self):
        te = pl.read_parquet(P.VOCAB / "train_edges.parquet")
        keys = (te["src_comp"].cast(pl.Int64) * KEY_MULT + te["dst_comp"]).to_numpy()
        order = np.argsort(keys)
        self.keys, self.counts = keys[order], te["n_events"].to_numpy()[order].astype(np.float64)
        self.total = float(self.counts.sum())
        self.ep = FeatureSpec().names("edge").index("edge_prior_hours")

    def train_count(self, k: np.ndarray) -> np.ndarray:
        i = np.searchsorted(self.keys, k)
        i[i >= len(self.keys)] = 0
        return np.where(self.keys[i] == k, self.counts[i], 0.0)


def scores_for_hour(h: int, a: dict, ctx: Context) -> dict[str, np.ndarray]:
    hosts, ei = a["host_comp_ids"], a["edge_index"]
    n = ei.shape[1]
    src, dst = hosts[ei[0]].astype(np.int64), hosts[ei[1]].astype(np.int64)
    prior = a["edge_attr"][:, ctx.ep].astype(np.float64)
    rarity = -np.log((1.0 + ctx.train_count(src * KEY_MULT + dst)) / (1.0 + ctx.total))
    causal = -np.log((1.0 + prior) / (1.0 + h))
    new = prior == 0
    fan = np.bincount(ei[0][new], minlength=len(hosts))[ei[0]].astype(np.float64)
    out = {"random": np.random.default_rng([SEED, h]).random(n),
           "train_rarity": rarity,
           "novelty": new * 1000.0 + rarity,              # rarity <= log(1 + total) < 1000
           "causal_rarity": causal,
           "src_fanout": fan * 100.0 + causal}           # causal <= log(889) < 100
    return {k: v.astype(np.float32) for k, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    args = ap.parse_args()
    todo = [m for m in args.methods if args.force or not (P.SCORES / m / "meta.json").exists()]
    if not todo:
        print("[baselines] all scores exist -> skipping (use --force)")
        return 0
    log = make_logger("baselines")
    check_split_hash(load_json(P.VOCAB / "vocab_meta.json"), "data/vocab")
    t0 = time.time()
    ctx = Context()
    hours = pl.read_parquet(P.WINDOWS / "index.parquet")["hour"].to_list()
    for m in todo:
        (P.SCORES / m).mkdir(parents=True, exist_ok=True)
    for h in hours:
        with np.load(P.WINDOWS / "hours" / f"hour_{h:04d}.npz") as z:
            a = {k: z[k] for k in ("host_comp_ids", "edge_index", "edge_attr")}
        sc = scores_for_hour(h, a, ctx)
        for m in todo:
            np.save(P.SCORES / m / f"hour_{h:04d}.npy", sc[m])
    for m in todo:
        save_json({"method": m, "hours": [hours[0], hours[-1]], "n_hours": len(hours), "uses_labels": False,
                   "split_hash": split_hash(), "definition": __doc__.split(m, 1)[1].split("\n")[0].strip(),
                   "elapsed_sec_all_methods": round(time.time() - t0, 1)}, P.SCORES / m / "meta.json")
    log.info(f"scored {len(hours)} hours for {todo} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
