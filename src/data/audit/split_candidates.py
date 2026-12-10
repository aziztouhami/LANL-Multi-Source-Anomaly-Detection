"""3.6 Data for choosing the chronological train/val/test split (does NOT pick one).

Each part is a half-open hour range [start_hour, end_hour), hour = time // 3600.
Candidate A uses the first red-team hour (from the red-team file) as the train boundary.

Output: reports/audit/split_candidates.csv (one row per candidate x part)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.data.audit_utils import (AUDIT_DIR, EVENT_SOURCES, N_DAYS, SPH, collect, hourly_counts,  # noqa: E402
                                  load_json, save_csv, scan, should_skip)

OUT = AUDIT_DIR / "split_candidates.csv"
END_RT = 30 * 24   # end of day 29


def candidates(first_rt_hour: int) -> list[tuple[str, str, int, int]]:
    d = 24
    a = first_rt_hour
    c = [("A", "train", 0, a), ("A", "val", a, a + 24), ("A", "test", a + 24, END_RT)]
    for name, tr, va in [("B", 8, 10), ("C", 10, 12), ("D", 14, 16), ("E", 18, 20)]:
        c += [(name, "train", 0, tr * d), (name, "val", tr * d, va * d), (name, "test", va * d, END_RT)]
    c.append(("quiet", "days_30_36", 30 * d, 37 * d))
    return c


def main(force: bool = False) -> None:
    if should_skip([OUT], force, "split_candidates"):
        return
    hourly = {}
    for s in EVENT_SOURCES:
        h = hourly_counts(s)
        arr = np.zeros(N_DAYS * 24, dtype=np.int64)
        arr[h["hour"].to_numpy()] = h["events"].to_numpy()
        hourly[s] = arr
    all4 = set(load_json(AUDIT_DIR / "coverage.json")["days_all4_sources"])
    rt = collect(scan("redteam")).with_columns((pl.col("time") // SPH).alias("hour"))
    first = int(rt["hour"].min())

    rows = []
    for cand, part, h0, h1 in candidates(first):
        r = rt.filter((pl.col("hour") >= h0) & (pl.col("hour") < h1))
        days = range(h0 // 24, (h1 - 1) // 24 + 1)
        row = {"candidate": cand, "part": part, "start_hour": h0, "end_hour": h1,
               "start_day": round(h0 / 24, 2), "end_day": round(h1 / 24, 2), "hours": h1 - h0}
        for s in EVENT_SOURCES:
            row[f"{s}_events"] = int(hourly[s][h0:h1].sum())
        for s in ("flows", "dns"):
            row[f"{s}_zero_hours"] = int((hourly[s][h0:h1] == 0).sum())
        row["days_touched"] = len(days)
        row["days_with_all4_sources"] = sum(1 for d in days if d in all4)
        row["redteam_events"] = r.height
        row["redteam_hours"] = r["hour"].n_unique()
        row["redteam_pairs"] = r.select("src_comp", "dst_comp").n_unique()
        row["redteam_users"] = r["user"].n_unique()
        row["redteam_dst_comps"] = r["dst_comp"].n_unique()
        rows.append(row)
    df = pl.DataFrame(rows)
    save_csv(df, OUT)
    with pl.Config(tbl_cols=-1, tbl_rows=-1, tbl_width_chars=250):
        print(df.select("candidate", "part", "start_day", "end_day", "hours", "auth_events", "days_with_all4_sources",
                        "redteam_events", "redteam_hours", "redteam_pairs"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
