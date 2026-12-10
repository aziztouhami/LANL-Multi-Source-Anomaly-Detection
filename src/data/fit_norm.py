"""Step 6.4: fit normalisation stats on TRAIN windows only -> data/vocab/norm_stats.json.

Per block (edge_attr, node_x, proc_scalars, dns_scalars, flow_minute_x, flow_scalars) and feature:
transform from features.yaml (log1p on counts/bytes/packets/durations/offsets/prior-hour counts, none otherwise),
then mean and std (floor 1e-6). flow_minute_x stats cover ALL 60 bins of every host-hour with flows: inactive
minutes are zeros, which add 0 to the sums (log1p(0) = 0), so the count is n_f * 60 (computed analytically).
Leakage guard: every window must have hour < train end (assert_train). A second pass applies the fitted
normaliser to the train data (flows densified) and records the achieved mean/std (should be ~0 / ~1).

    python src/data/fit_norm.py [--force]
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.feature_spec import FeatureSpec  # noqa: E402
from src.data.prep_utils import (ROOT, TRAIN_END, VOCAB_READ_DIR, assert_train, check_split_hash, load_json,  # noqa: E402
                                 make_logger, save_json, split_hash)
from src.data.window_core import load_npz  # noqa: E402

from src.utils import paths as _P  # noqa: E402
WIN = _P.WINDOWS
OUT = VOCAB_READ_DIR / "norm_stats.json"
BLOCK_SPEC = {"edge_attr": "edge", "node_x": "node", "proc_scalars": "proc_scalars", "dns_scalars": "dns_scalars",
              "flow_minute_x": "flows_bin", "flow_scalars": "flows_scalars"}
STD_FLOOR = 1e-6


def train_files(index: pl.DataFrame) -> list[Path]:
    tr = assert_train(index.filter(pl.col("part") == "train").select("hour"))   # leakage guard on the selection
    from src.utils import paths as _Pp
    if tr.height != TRAIN_END and not _Pp.DEBUG_DAYS:
        raise RuntimeError(f"expected {TRAIN_END} train hours, found {tr.height}")
    if tr.height == 0:
        raise RuntimeError("no train hours in the windows")
    return [WIN / "hours" / f"hour_{h:04d}.npz" for h in tr["hour"].to_list()]


def load_train_window(p: Path) -> dict:
    a = load_npz(p)
    assert_train(pl.DataFrame({"hour": [int(a["meta"][0])]}))                     # leakage guard per file
    return a


def block_rows(a: dict, b: str) -> np.ndarray:
    """Rows the Dataset actually feeds: node_x only for hosts with >= 1 source (configs/dataset.yaml
    drop_hosts_without_any_source); the other blocks only contain hosts with that source anyway."""
    if b == "node_x":
        return a[b][a["host_masks"].any(axis=1)]
    return a[b]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        print(f"[fit_norm] {OUT} exists -> skipping (use --force)")
        return 0
    log = make_logger("fit_norm")
    t0 = time.time()
    check_split_hash(load_json(WIN / "windows_meta.json"), "data/windows")
    spec = FeatureSpec()
    files = train_files(pl.read_parquet(WIN / "index.parquet"))
    lg = {b: np.array([t == "log1p" for t in spec.transforms(s)]) for b, s in BLOCK_SPEC.items()}
    S = {b: np.zeros(spec.dim(s)) for b, s in BLOCK_SPEC.items()}
    Q = {b: np.zeros(spec.dim(s)) for b, s in BLOCK_SPEC.items()}
    N = {b: 0 for b in BLOCK_SPEC}

    for p in files:
        a = load_train_window(p)
        for b in BLOCK_SPEC:
            x = block_rows(a, b).astype(np.float64)
            x[:, lg[b]] = np.log1p(x[:, lg[b]])
            S[b] += x.sum(0)
            Q[b] += (x * x).sum(0)
            N[b] += len(a["flow_host"]) * 60 if b == "flow_minute_x" else x.shape[0]
    blocks, const = {}, {}
    for b, s in BLOCK_SPEC.items():
        mean = S[b] / N[b]
        var = np.maximum(Q[b] / N[b] - mean ** 2, 0.0)
        raw_std = np.sqrt(var)
        names = spec.names(s)
        const[b] = [n for n, v in zip(names, raw_std) if v < STD_FLOOR]
        blocks[b] = {"spec_block": s, "features": names, "log1p": lg[b].tolist(), "mean": mean.tolist(),
                     "std": np.maximum(raw_std, STD_FLOOR).tolist(), "raw_std": raw_std.tolist(), "count": int(N[b]),
                     "count_definition": "host-hours with flows x 60 minute bins (inactive minutes = 0)" if b == "flow_minute_x"
                     else ("host-hours with >= 1 source (hosts without any source are dropped by the Dataset)" if b == "node_x" else "rows")}
    stats = {"split_hash": split_hash(), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "fit_on": f"train windows hours [0,{TRAIN_END}) ({len(files)} files)", "std_floor": STD_FLOOR,
             "log1p_features": {b: [n for n, l in zip(blocks[b]["features"], blocks[b]["log1p"]) if l] for b in blocks},
             "not_normalised": ["time_features", "host_masks", "source_available", "sequences (token ids)"],
             "constant_in_train": const, "blocks": blocks}
    save_json(stats, OUT)
    log.info(f"fitted on {len(files)} train hours in {time.time() - t0:.0f}s; constant: {const}")

    # ---------------------------------------------------------------- pass 2: achieved stats with apply_norm
    from src.data.normalize import Normalizer
    norm = Normalizer(OUT)
    S2 = {b: 0.0 for b in BLOCK_SPEC}
    S2 = {b: np.zeros(spec.dim(s)) for b, s in BLOCK_SPEC.items()}
    Q2 = {b: np.zeros(spec.dim(s)) for b, s in BLOCK_SPEC.items()}
    N2 = {b: 0 for b in BLOCK_SPEC}
    from src.data.normalize import densify_flows
    for p in files:
        a = load_train_window(p)
        for b in BLOCK_SPEC:
            if b == "flow_minute_x":
                x = densify_flows(a["flow_minute_host"], a["flow_minute"], a["flow_minute_x"], len(a["flow_host"])).reshape(-1, spec.dim("flows_bin"))
            else:
                x = block_rows(a, b)
            y = norm(b, x).astype(np.float64)
            S2[b] += y.sum(0); Q2[b] += (y * y).sum(0); N2[b] += y.shape[0]
    achieved = {}
    for b in BLOCK_SPEC:
        m = S2[b] / N2[b]
        sd = np.sqrt(np.maximum(Q2[b] / N2[b] - m ** 2, 0))
        nonconst = np.array(stats["blocks"][b]["raw_std"]) >= STD_FLOOR
        achieved[b] = {"mean": m.tolist(), "std": sd.tolist(), "rows": int(N2[b]),
                       "max_abs_mean_nonconst": float(np.abs(m[nonconst]).max()) if nonconst.any() else 0.0,
                       "max_abs_std_minus_1_nonconst": float(np.abs(sd[nonconst] - 1).max()) if nonconst.any() else 0.0}
        if N2[b] != N[b]:
            raise RuntimeError(f"{b}: pass-2 rows {N2[b]} != pass-1 count {N[b]}")
    stats["achieved_on_train_after_apply_norm"] = achieved
    stats["elapsed_sec"] = round(time.time() - t0, 1)
    save_json(stats, OUT)
    log.info("achieved max |mean| / max |std-1| (non-constant): " +
             ", ".join(f"{b} {v['max_abs_mean_nonconst']:.2e}/{v['max_abs_std_minus_1_nonconst']:.2e}" for b, v in achieved.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
