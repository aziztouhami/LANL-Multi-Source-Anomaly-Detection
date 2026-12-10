"""Step 7: build red-team ground-truth label files (EVALUATION ONLY) -> data/labels/.

Lives in src/eval/ on purpose: tests/test_no_label_leakage.py fails if anything under src/data, src/train or src/models
imports src.eval.labels or opens data/labels/.

IMPORTANT: a positive label means "known red-team activity". Every other edge / host in the windows is UNLABELED,
not benign. The red-team file only lists the compromise activity that was recorded, so precision computed with these
labels is "precision with respect to known red-team activity".

Matching rule (from the Step-3 audit): a red-team row (time, user, src_comp, dst_comp) matches auth events with the
same time (tolerance 0 s), auth src_userdom == red-team userdom, same src_comp and dst_comp. Wider tolerances
(±1 s, ±60 s, ±3600 s) and user == dst_user add no new matched rows (reports/audit/redteam_match_rates.csv).

Outputs
  redteam_events.parquet     one row per DISTINCT red-team event (749 raw rows -> 715 events)
  edge_hour_labels.parquet   one row per positive (hour, src_comp, dst_comp)
  host_hour_labels.parquet   one row per positive (hour, comp_id) with role flags
  hours/hour_HHHH.npz        edge_label [n_edges] int8, host_label [n_hosts] int8 (bit 1 = rt src, bit 2 = rt dst),
                             only for hours with red-team events (manifest.json lists them; other hours = all zeros)
  labels_meta.json           counts, split hash, matching rule, duplicates, unmatchable pairs

    python src/eval/build_labels.py [--force]
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.prep_utils import (CLEAN_READ_DIR, ROOT, SPLITS, VOCAB_READ_DIR, check_split_hash, load_json,  # noqa: E402
                                 make_logger, save_json, split_hash)
from src.data.window_core import load_npz, save_npz  # noqa: E402

from src.utils import paths as _P  # noqa: E402
LABEL_DIR = _P.LABELS
WIN = _P.WINDOWS
PARTS = ["train", "val", "test_T1", "test_T2", "quiet"]


def part_expr(col: str = "hour") -> pl.Expr:
    e = pl.lit("out_of_scope")
    for p in reversed(PARTS):
        v = SPLITS["parts"][p]
        e = pl.when((pl.col(col) >= v["start_hour"]) & (pl.col(col) < v["end_hour"])).then(pl.lit(p)).otherwise(e)
    return e


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if (LABEL_DIR / "labels_meta.json").exists() and not args.force:
        print("[build_labels] data/labels/labels_meta.json exists -> skipping (use --force)")
        return 0
    log = make_logger("build_labels")
    t0 = time.time()
    check_split_hash(load_json(WIN / "windows_meta.json"), "data/windows")

    raw = pl.read_parquet(sorted((CLEAN_READ_DIR / "redteam").rglob("part.parquet")))
    key = ["time", "userdom", "src_comp", "dst_comp"]
    ev = (raw.group_by(key + ["hour", "day"]).agg(pl.len().cast(pl.Int32).alias("n_raw_rows"))
          .sort(key).with_row_index("event_id").with_columns(pl.col("event_id").cast(pl.Int32), part_expr().alias("part")))
    log.info(f"raw rows {raw.height} -> distinct events {ev.height}")

    # ---- exact matches in auth + presence of each red-team pair anywhere in auth (all days)
    pairs = ev.select("src_comp", "dst_comp").unique()
    matched, pair_seen = [], []
    for p in sorted((CLEAN_READ_DIR / "auth").glob("day=*")):
        lf = pl.scan_parquet(str(p / "part.parquet"))
        pair_seen.append(lf.select("src_comp", "dst_comp").join(pairs.lazy(), on=["src_comp", "dst_comp"], how="semi")
                         .unique().collect())
        d = int(p.name.split("=")[1])
        if d in set(ev["day"].to_list()):
            matched.append(lf.select("time", pl.col("src_userdom").alias("userdom"), "src_comp", "dst_comp")
                           .join(ev.lazy().select(key), on=key, how="semi").group_by(key).agg(pl.len().alias("n")).collect())
    m = pl.concat(matched).group_by(key).agg(pl.col("n").sum())
    pairs_in_auth = pl.concat(pair_seen).unique().with_columns(pl.lit(True).alias("_in_auth"))
    ev = (ev.join(m, on=key, how="left").with_columns(pl.col("n").fill_null(0).cast(pl.Int32).alias("n_matched_auth_events")).drop("n")
          .join(pairs_in_auth, on=["src_comp", "dst_comp"], how="left")
          .with_columns((~pl.col("_in_auth").fill_null(False)).alias("pair_never_in_auth")).drop("_in_auth"))
    first = ev.group_by("src_comp", "dst_comp").agg(pl.col("event_id").sort_by("time", "event_id").first().alias("_first"))
    tr = pl.read_parquet(VOCAB_READ_DIR / "train_edges.parquet").select("src_comp", "dst_comp").with_columns(pl.lit(True).alias("_tr"))
    ev = (ev.join(first, on=["src_comp", "dst_comp"]).with_columns((pl.col("event_id") == pl.col("_first")).alias("first_event_of_pair"))
          .drop("_first").join(tr, on=["src_comp", "dst_comp"], how="left")
          .with_columns(pl.col("_tr").fill_null(False).alias("pair_seen_in_train")).drop("_tr").sort("event_id"))

    # ---- locate every event in its hour's window
    loc_rows, hour_cache = [], {}
    for h in sorted(ev["hour"].unique().to_list()):
        a = load_npz(WIN / "hours" / f"hour_{h:04d}.npz")
        hosts = a["host_comp_ids"]
        src_c, dst_c = hosts[a["edge_index"][0]], hosts[a["edge_index"][1]]
        ekey = {(int(s), int(t)): i for i, (s, t) in enumerate(zip(src_c, dst_c))}
        hpos = {int(c): i for i, c in enumerate(hosts)}
        hour_cache[h] = (len(src_c), len(hosts), ekey, hpos)
        for r in ev.filter(pl.col("hour") == h).iter_rows(named=True):
            loc_rows.append({"event_id": r["event_id"], "local_src_idx": hpos.get(r["src_comp"], -1),
                             "local_dst_idx": hpos.get(r["dst_comp"], -1), "edge_idx": ekey.get((r["src_comp"], r["dst_comp"]), -1)})
    loc = pl.DataFrame(loc_rows, schema={"event_id": pl.Int32, "local_src_idx": pl.Int32, "local_dst_idx": pl.Int32, "edge_idx": pl.Int32})
    ev = ev.join(loc, on="event_id").with_columns((pl.col("edge_idx") >= 0).alias("in_window_graph")).sort("event_id")
    cols = ["event_id", "time", "hour", "day", "part", "userdom", "src_comp", "dst_comp", "n_raw_rows", "n_matched_auth_events",
            "in_window_graph", "local_src_idx", "local_dst_idx", "edge_idx", "pair_never_in_auth", "first_event_of_pair",
            "pair_seen_in_train"]
    ev = ev.select(cols)

    edge_h = (ev.group_by("hour", "part", "src_comp", "dst_comp", "edge_idx", "pair_seen_in_train")
              .agg(pl.len().cast(pl.Int32).alias("n_redteam_events"), pl.col("userdom").n_unique().cast(pl.Int32).alias("n_distinct_users"))
              .sort("hour", "src_comp", "dst_comp"))
    host_h = (pl.concat([ev.select("hour", "part", pl.col("src_comp").alias("comp_id"), pl.lit(True).alias("is_rt_src"),
                                   pl.lit(False).alias("is_rt_dst"), "event_id"),
                         ev.select("hour", "part", pl.col("dst_comp").alias("comp_id"), pl.lit(False).alias("is_rt_src"),
                                   pl.lit(True).alias("is_rt_dst"), "event_id")])
              .group_by("hour", "part", "comp_id").agg(pl.col("is_rt_src").any(), pl.col("is_rt_dst").any(),
                                                         pl.col("event_id").n_unique().cast(pl.Int32).alias("n_redteam_events"))
              .with_columns(pl.struct("hour", "comp_id").map_elements(
                  lambda s: hour_cache[s["hour"]][3].get(s["comp_id"], -1), return_dtype=pl.Int32).alias("local_idx"))
              .sort("hour", "comp_id"))

    tmp = LABEL_DIR.parent / f"{LABEL_DIR.name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "hours").mkdir(parents=True)
    ev.write_parquet(tmp / "redteam_events.parquet")
    edge_h.write_parquet(tmp / "edge_hour_labels.parquet")
    host_h.write_parquet(tmp / "host_hour_labels.parquet")
    manifest = []
    for h, (ne, nh, _, _) in sorted(hour_cache.items()):
        el = np.zeros(ne, np.int8)
        ix = edge_h.filter((pl.col("hour") == h) & (pl.col("edge_idx") >= 0))["edge_idx"].to_numpy()
        el[ix] = 1
        hl = np.zeros(nh, np.int8)
        hh = host_h.filter((pl.col("hour") == h) & (pl.col("local_idx") >= 0))
        li = hh["local_idx"].to_numpy()
        hl[li] = (hh["is_rt_src"].cast(pl.Int8).to_numpy() * 1 + hh["is_rt_dst"].cast(pl.Int8).to_numpy() * 2)
        sha = save_npz(tmp / "hours" / f"hour_{h:04d}.npz", {"edge_label": el, "host_label": hl})
        manifest.append({"hour": h, "n_edges": ne, "n_hosts": nh, "positive_edges": int(el.sum()),
                         "positive_hosts": int((hl > 0).sum()), "sha256": sha})
    save_json({"hours": manifest, "note": "hours not listed have all-zero labels (UNLABELED, not benign)"}, tmp / "manifest.json")

    never = ev.filter(pl.col("pair_never_in_auth"))
    audit_rates = pl.read_csv(_P.AUDIT_REPORTS / "redteam_match_rates.csv")
    meta = {
        "split_hash": split_hash(), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": "EVALUATION ONLY. Positive = known red-team activity; everything else is UNLABELED (not benign).",
        "raw_rows": raw.height, "distinct_events": ev.height, "duplicate_rows_collapsed": raw.height - ev.height,
        "duplicate_rule": "events are distinct on (time, userdom, src_comp, dst_comp); n_raw_rows counts the collapsed rows",
        "matching_rule": {"time_tolerance_s": 0, "user": "red-team userdom == auth src_userdom",
                          "computers": "same src_comp and dst_comp",
                          "audit_match_rates_by_tolerance": audit_rates.to_dicts()},
        "events_with_exact_auth_match": int((ev["n_matched_auth_events"] > 0).sum()),
        "raw_rows_with_exact_auth_match": int(ev.filter(pl.col("n_matched_auth_events") > 0)["n_raw_rows"].sum()),
        "events_in_window_graph": int(ev["in_window_graph"].sum()),
        "unmatchable": {"pairs_never_in_auth": never.select("src_comp", "dst_comp").n_unique(),
                        "events": never.height, "raw_rows": int(never["n_raw_rows"].sum()),
                        "pairs": never.select("src_comp", "dst_comp").unique().sort("src_comp", "dst_comp").to_dicts()},
        "positive_edge_hours": edge_h.height, "positive_edge_hours_in_graph": int((edge_h["edge_idx"] >= 0).sum()),
        "positive_host_hours": host_h.height, "hours_with_labels": len(manifest),
        "hour_range": [int(ev["hour"].min()), int(ev["hour"].max())],
        "self_loops": int((ev["src_comp"] == ev["dst_comp"]).sum()),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    save_json(meta, tmp / "labels_meta.json")
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("hours",):
        shutil.rmtree(LABEL_DIR / sub, ignore_errors=True)
    for f in tmp.iterdir():
        f.replace(LABEL_DIR / f.name)
    tmp.rmdir()
    log.info({k: v for k, v in meta.items() if k not in ("matching_rule", "unmatchable")})
    log.info(f"unmatchable: {meta['unmatchable']['events']} events / {meta['unmatchable']['raw_rows']} raw rows on "
             f"{meta['unmatchable']['pairs_never_in_auth']} pairs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
