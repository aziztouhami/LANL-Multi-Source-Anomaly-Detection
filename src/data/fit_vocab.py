"""Step 5.1: fit everything frequency-based on the TRAIN split only -> data/vocab/.

  proc_vocab.parquet      token_idx, proc_id, proc_name, train_count
  dns_vocab.parquet       token_idx, resolved_comp (comp_id), comp_name, train_count
  port_buckets.json       ordered bucket list (+ train shares)
  port_bucket_map.parquet port_id -> bucket_idx for ALL port_ids
  train_activity.parquet  per comp_id: train events per source/role + seen_in_train
  train_edges.parquet     per non-self-loop auth edge: train events, train hours
  vocab_meta.json         K, coverage, special tokens, buckets, split hash, date

Leakage control: every function that touches rows calls assert_train() first (max(hour) < train end).
Red-team data is never read. Ties are broken by ID, so the output is deterministic.

    python src/data/fit_vocab.py [--force]
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.prep_utils import (DEBUG_DAYS, MAP_READ_DIR as MAP_DIR, PREP, TRAIN_END, TRAIN_START, VOCAB_DIR, assert_train,  # noqa: E402
                                 frame_hash, load_json, make_logger, read_train_day, save_json, split_hash, train_days)

VC = PREP["vocab"]
PB = PREP["port_buckets"]
SPECIAL = VC["special_tokens"]
FIRST_TOKEN = max(SPECIAL.values()) + 1
ANON, WK, REG, DYN = "ANON", "WELLKNOWN_OTHER", "REGISTERED_OTHER", "DYNAMIC_OTHER"


# --------------------------------------------------------------------------- row-level (assert first)
def count_values(df: pl.DataFrame, col: str) -> pl.DataFrame:
    """Train counts of one column -> (col, n)."""
    assert_train(df)
    return df.group_by(col).agg(pl.len().cast(pl.Int64).alias("n"))


def auth_activity(df: pl.DataFrame) -> pl.DataFrame:
    """Per comp: auth events as src / as dst (non-self-loop) and self-loop events. -> (comp_id, col, n)."""
    assert_train(df)
    nl = df.filter(~pl.col("is_self_loop"))
    sl = df.filter(pl.col("is_self_loop"))
    return pl.concat([
        nl.group_by(pl.col("src_comp").alias("comp_id")).agg(pl.len().cast(pl.Int64).alias("n")).with_columns(pl.lit("auth_out").alias("col")),
        nl.group_by(pl.col("dst_comp").alias("comp_id")).agg(pl.len().cast(pl.Int64).alias("n")).with_columns(pl.lit("auth_in").alias("col")),
        sl.group_by(pl.col("src_comp").alias("comp_id")).agg(pl.len().cast(pl.Int64).alias("n")).with_columns(pl.lit("auth_self").alias("col")),
    ]).select("comp_id", "col", "n")


def role_activity(df: pl.DataFrame, comp_col: str, name: str) -> pl.DataFrame:
    assert_train(df)
    return (df.group_by(pl.col(comp_col).alias("comp_id")).agg(pl.len().cast(pl.Int64).alias("n"))
            .with_columns(pl.lit(name).alias("col")).select("comp_id", "col", "n"))


def edge_counts(df: pl.DataFrame) -> pl.DataFrame:
    """Non-self-loop auth edges -> (src_comp, dst_comp, n_events, n_hours) for this chunk."""
    assert_train(df)
    return (df.filter(~pl.col("is_self_loop")).group_by("src_comp", "dst_comp")
            .agg(pl.len().cast(pl.Int64).alias("n_events"), pl.col("hour").n_unique().cast(pl.Int64).alias("n_hours")))


# --------------------------------------------------------------------------- count-level (pure)
def choose_vocab(counts: pl.DataFrame, id_col: str, coverage: float = VC["coverage"], min_count: int = VC["min_count"],
                 max_size: int = VC["max_size"]) -> tuple[pl.DataFrame, dict]:
    """K = smallest k (by count desc, ties by id asc) covering >= coverage of events, among ids with count >= min_count,
    capped at max_size. Returns (vocab with token_idx, info)."""
    c = counts.sort(["n", id_col], descending=[True, False])
    total = int(c["n"].sum())
    eligible = c.filter(pl.col("n") >= min_count)
    cum = eligible["n"].cum_sum()
    reach = (cum >= coverage * total).arg_true()
    k_cov = int(reach[0]) + 1 if reach.len() else eligible.height
    k = min(k_cov, max_size)
    vocab = eligible.head(k).with_columns(pl.int_range(FIRST_TOKEN, FIRST_TOKEN + k, dtype=pl.Int32).alias("token_idx"))
    covered = int(vocab["n"].sum())
    info = {"K": k, "train_events": total, "train_coverage": covered / total if total else None,
            "distinct_in_train": c.height, "below_min_count": int((c["n"] < min_count).sum()),
            "coverage_target_reached": bool(reach.len()) and k_cov <= max_size, "capped": k_cov > max_size,
            "min_count": min_count, "coverage_target": coverage, "max_size": max_size}
    return vocab.rename({"n": "train_count"}), info


def fit_port_buckets(dst_counts: pl.DataFrame, ports: pl.DataFrame) -> tuple[list[dict], pl.DataFrame]:
    """dst_counts: (dst_port_id, n) on train; ports: mapping table (port_id, port, port_is_anon, port_num)."""
    tot = int(dst_counts["n"].sum())
    c = (dst_counts.rename({"dst_port_id": "port_id"}).join(ports, on="port_id", how="left")
         .with_columns((pl.col("n") / tot).alias("share")))
    own = (c.filter(~pl.col("port_is_anon") & (pl.col("share") >= PB["own_bucket_min_share"]))
           .sort(["n", "port_id"], descending=[True, False]).head(PB["max_own_buckets"]))
    buckets = [{"bucket": f"PORT_{r['port']}", "port_id": r["port_id"], "port": r["port"]} for r in own.iter_rows(named=True)]
    buckets += [{"bucket": WK}, {"bucket": REG}, {"bucket": DYN}, {"bucket": ANON}]
    idx = {b["bucket"]: i for i, b in enumerate(buckets)}
    own_map = {r["port_id"]: idx[f"PORT_{r['port']}"] for r in own.iter_rows(named=True)}
    m = ports.with_columns(
        pl.when(pl.col("port_id").is_in(list(own_map))).then(pl.col("port_id").replace_strict(own_map, default=-1))
        .when(pl.col("port_is_anon")).then(pl.lit(idx[ANON]))
        .when(pl.col("port_num") <= PB["wellknown_max"]).then(pl.lit(idx[WK]))
        .when(pl.col("port_num") <= PB["registered_max"]).then(pl.lit(idx[REG]))
        .otherwise(pl.lit(idx[DYN])).cast(pl.Int8).alias("bucket_idx"))
    m = m.with_columns(pl.col("bucket_idx").replace_strict({i: b["bucket"] for i, b in enumerate(buckets)},
                                                           return_dtype=pl.String).alias("bucket"))
    share = (c.join(m.select("port_id", "bucket_idx"), on="port_id").group_by("bucket_idx").agg(pl.col("n").sum()))
    sh = {r["bucket_idx"]: r["n"] / tot for r in share.iter_rows(named=True)}
    for i, b in enumerate(buckets):
        b["bucket_idx"] = i
        b["train_share_dst"] = sh.get(i, 0.0)
    return buckets, m.select("port_id", "port", "bucket_idx", "bucket")


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    meta_path = VOCAB_DIR / "vocab_meta.json"
    if meta_path.exists() and not args.force:
        print(f"[fit_vocab] {meta_path} exists -> skipping (use --force)")
        return 0
    log = make_logger("fit_vocab")
    t0 = time.time()
    days = train_days()
    log.info(f"train hours [{TRAIN_START},{TRAIN_END}) -> days {days}")

    proc_c, dns_c, port_c, port_src_c, act, edges = [], [], [], [], [], []
    for d in days:
        p = read_train_day("proc", d, ["comp", "proc_id"])
        proc_c.append(count_values(p, "proc_id")); act.append(role_activity(p, "comp", "proc"))
        n = read_train_day("dns", d, ["src_comp", "resolved_comp"])
        dns_c.append(count_values(n, "resolved_comp"))
        act += [role_activity(n, "src_comp", "dns_src"), role_activity(n, "resolved_comp", "dns_resolved")]
        f = read_train_day("flows", d, ["src_comp", "dst_comp", "src_port_id", "dst_port_id"])
        port_c.append(count_values(f, "dst_port_id")); port_src_c.append(count_values(f, "src_port_id"))
        act += [role_activity(f, "src_comp", "flows_out"), role_activity(f, "dst_comp", "flows_in")]
        a = read_train_day("auth", d, ["src_comp", "dst_comp", "is_self_loop"])
        act.append(auth_activity(a)); edges.append(edge_counts(a))
        del a
        log.info(f"day {d}: done ({time.time() - t0:.0f}s)")

    def comb(frames, key):
        return pl.concat(frames).group_by(key).agg(pl.col("n").sum())

    procs = pl.read_parquet(MAP_DIR / "processes.parquet")
    comps = pl.read_parquet(MAP_DIR / "computers.parquet", columns=["comp_id", "comp_name"])
    ports = pl.read_parquet(MAP_DIR / "ports.parquet")

    pv, pinfo = choose_vocab(comb(proc_c, "proc_id"), "proc_id")
    pv = pv.join(procs, on="proc_id", how="left").select("token_idx", "proc_id", "proc_name", "train_count")
    dv, dinfo = choose_vocab(comb(dns_c, "resolved_comp"), "resolved_comp")
    dv = (dv.join(comps.rename({"comp_id": "resolved_comp"}), on="resolved_comp", how="left")
          .select("token_idx", "resolved_comp", "comp_name", "train_count"))
    buckets, bmap = fit_port_buckets(comb(port_c, "dst_port_id"), ports)
    src_share = (comb(port_src_c, "src_port_id").rename({"src_port_id": "port_id"}).join(bmap, on="port_id")
                 .group_by("bucket_idx").agg(pl.col("n").sum()))
    tot_src = src_share["n"].sum()
    for b in buckets:
        b["train_share_src"] = float(src_share.filter(pl.col("bucket_idx") == b["bucket_idx"])["n"].sum() / tot_src) if tot_src else 0.0

    a = pl.concat(act).group_by("comp_id", "col").agg(pl.col("n").sum()).pivot(on="col", index="comp_id", values="n")
    cols = ["auth_out", "auth_in", "auth_self", "proc", "flows_out", "flows_in", "dns_src", "dns_resolved"]
    activity = (comps.join(a, on="comp_id", how="left")
                .with_columns([pl.col(c).fill_null(0).cast(pl.Int64) if c in a.columns else pl.lit(0, pl.Int64).alias(c) for c in cols])
                .with_columns((pl.sum_horizontal(cols) > 0).alias("seen_in_train"),
                              (pl.sum_horizontal(["auth_out", "auth_in", "auth_self"]) > 0).alias("seen_in_train_auth"))
                .select("comp_id", "comp_name", *cols, "seen_in_train", "seen_in_train_auth").sort("comp_id"))
    te = (pl.concat(edges).group_by("src_comp", "dst_comp").agg(pl.col("n_events").sum(), pl.col("n_hours").sum())
          .sort("src_comp", "dst_comp"))

    pv.write_parquet(VOCAB_DIR / "proc_vocab.parquet")
    dv.write_parquet(VOCAB_DIR / "dns_vocab.parquet")
    bmap.write_parquet(VOCAB_DIR / "port_bucket_map.parquet")
    save_json({"buckets": buckets, "n_buckets": len(buckets)}, VOCAB_DIR / "port_buckets.json")
    activity.write_parquet(VOCAB_DIR / "train_activity.parquet")
    te.write_parquet(VOCAB_DIR / "train_edges.parquet")

    meta = {
        "split_hash": split_hash(), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "debug_days": DEBUG_DAYS, "train_hours": [TRAIN_START, TRAIN_END], "train_days_read": days,
        "special_tokens": SPECIAL, "first_real_token": FIRST_TOKEN,
        "proc": pinfo | {"vocab_size_with_specials": pinfo["K"] + FIRST_TOKEN},
        "dns": dinfo | {"vocab_size_with_specials": dinfo["K"] + FIRST_TOKEN},
        "port_buckets": [b["bucket"] for b in buckets], "n_port_buckets": len(buckets),
        "port_bucket_map_rows": bmap.height, "ports_in_mapping_table": ports.height,
        "train_activity": {"computers": activity.height, "seen_in_train": int(activity["seen_in_train"].sum()),
                           "seen_in_train_auth": int(activity["seen_in_train_auth"].sum())},
        "train_edges": {"edges": te.height, "events": int(te["n_events"].sum())},
        "hashes": {n: frame_hash(df) for n, df in [("proc_vocab", pv), ("dns_vocab", dv), ("port_bucket_map", bmap),
                                                  ("train_activity", activity), ("train_edges", te)]},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    prev = load_json(meta_path)["hashes"] if meta_path.exists() else None
    meta["deterministic_vs_previous_run"] = None if prev is None else {k: prev.get(k) == v for k, v in meta["hashes"].items()}
    save_json(meta, meta_path)
    log.info(f"proc: {pinfo}")
    log.info(f"dns: {dinfo}")
    log.info(f"buckets: {[(b['bucket'], round(b['train_share_dst'], 4)) for b in buckets]}")
    log.info(f"activity: {meta['train_activity']}  edges: {meta['train_edges']}")
    log.info(f"deterministic: {meta['deterministic_vs_previous_run']}  elapsed {meta['elapsed_sec']}s")
    if bmap.height != ports.height:
        log.error("port bucket map does not cover every port_id")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
