"""Step 4.4: apply cleaning rules + ID encoding -> data/clean/<source>/day=DD/part.parquet (compact ints, zstd).

No row is dropped and the original (time-sorted) row order is kept. Per day it also counts how many values
each cleaning rule changed and how many exact duplicate rows exist (reported only, never dropped).
Resumable: a source with data/clean/<source>/_SUCCESS.json is skipped unless --force.
Written to <source>.tmp/ and renamed only after success.

    python src/data/encode.py [--sources redteam dns flows proc auth] [--force]
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data import clean_rules as R  # noqa: E402
from src.data.prep_utils import (CLEAN_DIR, DEBUG_DAYS, GB, MAP_DIR, PREP, REPORT_DIR, SOURCES, dir_size,  # noqa: E402
                                 iter_raw, load_json, make_logger, save_json)


class Maps:
    def __init__(self):
        self.comp = pl.read_parquet(MAP_DIR / "computers.parquet", columns=["comp_name", "comp_id"])
        self.userdom = pl.read_parquet(MAP_DIR / "userdoms.parquet", columns=["userdom", "userdom_id"])
        self.proc = pl.read_parquet(MAP_DIR / "processes.parquet", columns=["proc_name", "proc_id"])
        self.port = pl.read_parquet(MAP_DIR / "ports.parquet", columns=["port", "port_id"])
        self.enums = load_json(MAP_DIR / "enums.json")

    @staticmethod
    def _rs(expr: pl.Expr, table: pl.DataFrame, key: str, val: str) -> pl.Expr:
        return expr.replace_strict(table[key], table[val], return_dtype=pl.Int32)

    def comp_id(self, col):
        return self._rs(pl.col(col), self.comp, "comp_name", "comp_id")

    def userdom_id(self, col):
        return self._rs(pl.col(col), self.userdom, "userdom", "userdom_id")

    def proc_id(self, col):
        return self._rs(pl.col(col), self.proc, "proc_name", "proc_id")

    def port_id(self, col):
        return self._rs(pl.col(col), self.port, "port", "port_id")

    def enum(self, col, name):
        m = self.enums[name]
        return pl.col(col).replace_strict(list(m.keys()), list(m.values()), return_dtype=pl.Int8)


def encoded_columns(source: str, M: Maps) -> list[pl.Expr]:
    base = [pl.col("time").cast(pl.Int32), pl.col("hour"), pl.col("day")]
    if source == "auth":
        return base + [
            M.comp_id("src_comp").alias("src_comp"), M.comp_id("dst_comp").alias("dst_comp"),
            M.userdom_id("src_user_full").alias("src_userdom"), M.userdom_id("dst_user_full").alias("dst_userdom"),
            M.enum("src_user_cat", "user_category").alias("src_user_cat"),
            M.enum("dst_user_cat", "user_category").alias("dst_user_cat"),
            M.enum("auth_type_c", "auth_type").alias("auth_type"), M.enum("logon_type_c", "logon_type").alias("logon_type"),
            M.enum("auth_orient_c", "auth_orient").alias("auth_orient"), M.enum("outcome_c", "outcome").alias("outcome"),
            pl.col("is_self_loop")]
    if source == "proc":
        return base + [M.comp_id("comp").alias("comp"), M.userdom_id("user_full").alias("userdom"),
                       M.enum("user_cat", "user_category").alias("user_cat"), M.proc_id("proc_name_c").alias("proc_id"),
                       M.enum("start_end_c", "start_end").alias("start_end")]
    if source == "flows":
        return base + [pl.col("duration").cast(pl.Int32), M.comp_id("src_comp").alias("src_comp"),
                       M.port_id("src_port_c").alias("src_port_id"), M.comp_id("dst_comp").alias("dst_comp"),
                       M.port_id("dst_port_c").alias("dst_port_id"), M.enum("protocol_c", "protocol").alias("protocol"),
                       pl.col("packets").cast(pl.Int64), pl.col("bytes").cast(pl.Int64)]
    if source == "dns":
        return base + [M.comp_id("src_comp").alias("src_comp"), M.comp_id("resolved_comp").alias("resolved_comp")]
    if source == "redteam":
        return base + [M.userdom_id("user_full").alias("userdom"), M.enum("user_cat", "user_category").alias("user_cat"),
                       M.comp_id("src_comp").alias("src_comp"), M.comp_id("dst_comp").alias("dst_comp")]
    raise ValueError(source)


def encode_source(source: str, M: Maps, force: bool) -> dict | None:
    final, tmp = CLEAN_DIR / source, CLEAN_DIR / f"{source}.tmp"
    if (final / "_SUCCESS.json").exists() and not force:
        print(f"[encode] {source}: done already -> skipping (use --force)")
        return load_json(final / "_SUCCESS.json")
    log = make_logger(f"encode_{source}")
    if tmp.exists():
        shutil.rmtree(tmp)
    t0 = time.time()
    per_day, counts = [], {}
    rgs = int(PREP["parquet"]["row_group_size"])
    enc = encoded_columns(source, M)
    for d, lf in iter_raw(source, log):
        c = lf.select(R.change_counts_exprs(source)).collect(engine="streaming").row(0, named=True) \
            if R.change_counts_exprs(source) else {}
        df = lf.with_columns(R.clean_exprs(source)).select(enc).collect(engine="streaming")
        n = df.height
        dups = n - df.n_unique()
        out = tmp / f"day={d:02d}"
        out.mkdir(parents=True, exist_ok=True)
        df.write_parquet(out / "part.parquet", compression=PREP["parquet"]["compression"], row_group_size=rgs)
        sorted_ok = bool(df["time"].is_sorted())
        per_day.append({"day": d, "rows": n, "exact_duplicate_rows": dups, "time_sorted": sorted_ok})
        for k, v in c.items():
            counts[k] = counts.get(k, 0) + int(v)
        del df
    total = sum(r["rows"] for r in per_day)
    stats = {
        "source": source, "debug_days": DEBUG_DAYS, "rows": total, "days": len(per_day),
        "exact_duplicate_rows": sum(r["exact_duplicate_rows"] for r in per_day),
        "exact_duplicate_share": (sum(r["exact_duplicate_rows"] for r in per_day) / total) if total else 0.0,
        "all_days_time_sorted": all(r["time_sorted"] for r in per_day),
        "rule_change_counts": counts,
        "per_day": per_day,
        "schema": {k: str(v) for k, v in pl.read_parquet_schema(tmp / f"day={per_day[0]['day']:02d}" / "part.parquet").items()},
        "elapsed_sec": round(time.time() - t0, 1),
        "size_gb": round(dir_size(tmp) / GB, 4),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notes": ["exact duplicates are counted on the encoded row (the only many-to-one rule is the truncated "
                  "MICROSOFT_AUTH* -> canonical auth_type normalisation)"],
    }
    save_json(stats, tmp / "_SUCCESS.json")
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    log.info(f"DONE rows={total:,} dups={stats['exact_duplicate_rows']:,} size={stats['size_gb']:.3f} GB "
             f"elapsed={stats['elapsed_sec']:.0f}s sorted={stats['all_days_time_sorted']}")
    log.info(f"rule counts: {counts}")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sources", nargs="+", default=SOURCES, choices=SOURCES)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    M = Maps()
    failed = []
    for s in args.sources:
        try:
            encode_source(s, M, args.force)
        except Exception as e:
            print(f"[encode] {s} FAILED: {type(e).__name__}: {e}", file=sys.stderr)
            failed.append(s)
    timing = {s: load_json(CLEAN_DIR / s / "_SUCCESS.json")["elapsed_sec"] for s in SOURCES if (CLEAN_DIR / s / "_SUCCESS.json").exists()}
    save_json(timing, REPORT_DIR / "encode_timing.json")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
