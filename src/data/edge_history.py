"""Step 8.2: edge history from the window files (no labels) -> data/windows/edge_first_seen.parquet.

For every non-self-loop (src_comp, dst_comp) edge: first_hour, n_hours and the sorted list of hours it appears in.
Used for historical negatives: at target hour t, candidates = edges with first_hour < t that are absent at hour t.
Verified against edge_prior_hours stored in the windows (= number of listed hours < t) for 5 sampled hours.

    python src/data/edge_history.py [--force]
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
from src.data.prep_utils import ROOT, check_split_hash, load_json, make_logger, save_json  # noqa: E402

from src.utils import paths as _P  # noqa: E402
WIN = _P.WINDOWS
OUT = WIN / "edge_first_seen.parquet"
KEY_MULT = 1 << 20


def edge_keys(path: Path) -> np.ndarray:
    with np.load(path) as z:
        hosts, ei = z["host_comp_ids"], z["edge_index"]
    return hosts[ei[0]].astype(np.int64) * KEY_MULT + hosts[ei[1]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        print(f"[edge_history] {OUT} exists -> skipping (use --force)")
        return 0
    log = make_logger("edge_history")
    t0 = time.time()
    check_split_hash(load_json(WIN / "windows_meta.json"), "data/windows")
    hours = pl.read_parquet(WIN / "index.parquet")["hour"].to_list()
    keys, hrs = [], []
    for h in hours:
        k = edge_keys(WIN / "hours" / f"hour_{h:04d}.npz")
        keys.append(k)
        hrs.append(np.full(len(k), h, np.int16))
    df = (pl.DataFrame({"key": np.concatenate(keys), "hour": np.concatenate(hrs)})
          .group_by("key").agg(pl.col("hour").min().alias("first_hour"), pl.len().cast(pl.Int32).alias("n_hours"),
                               pl.col("hour").sort().alias("hours"))
          .with_columns((pl.col("key") // KEY_MULT).cast(pl.Int32).alias("src_comp"), (pl.col("key") % KEY_MULT).cast(pl.Int32).alias("dst_comp"))
          .sort("first_hour", "key").select("src_comp", "dst_comp", "key", "first_hour", "n_hours", "hours"))
    df.write_parquet(OUT)

    # verification against the causal edge_prior_hours stored in the windows
    spec = FeatureSpec()
    ep = spec.names("edge").index("edge_prior_hours")
    rng = np.random.default_rng(495)
    sample = sorted(int(h) for h in rng.choice(hours, 5, replace=False))
    lookup = dict(zip(df["key"].to_list(), df["hours"].to_list()))
    bad = []
    for h in sample:
        with np.load(WIN / "hours" / f"hour_{h:04d}.npz") as z:
            prior = z["edge_attr"][:, ep]
        k = edge_keys(WIN / "hours" / f"hour_{h:04d}.npz")
        exp = np.array([int(np.searchsorted(np.asarray(lookup[x]), h)) for x in k])
        if not np.array_equal(exp, prior.astype(np.int64)):
            bad.append(h)
    stats = {"edges": df.height, "edge_hours": int(df["n_hours"].sum()), "verified_hours": sample, "verification": "PASS" if not bad else f"FAIL {bad}",
             "elapsed_sec": round(time.time() - t0, 1), "split_hash": load_json(WIN / "windows_meta.json")["split_hash"]}
    save_json(stats, WIN / "edge_first_seen_meta.json")
    log.info(stats)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
