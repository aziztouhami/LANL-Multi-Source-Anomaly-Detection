"""Step 4.5: verify data/clean against the lossless Parquet and the mapping tables.

Checks per source:
  rows        row count clean == raw, per day and in total
  nulls       no null in any column
  id_range    every ID column within [0, table size); enum codes are valid codes
  sorted      time is non-decreasing inside every day file
  roundtrip   10,000 random rows (fixed seed, spread over days by row count) decoded back to strings with the
              mapping tables == raw rows with the cleaning rules applied (100% identical)
Writes reports/prep/verify_clean.txt (PASS/FAIL table) and reports/prep/clean_stats.json.

    python src/data/verify_clean.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data import clean_rules as R  # noqa: E402
from src.data.prep_utils import (CLEAN_DIR, GB, MAP_DIR, PARQUET_DIR, REPORT_DIR, SOURCES, clean_file, dir_size,  # noqa: E402
                                 load_json, raw_days, raw_file, save_json)

N_SAMPLE = 10_000
SEED = 495
# encoded column -> (decoder kind, expected column after clean_exprs on the raw rows)
DECODE = {
    "auth": {"time": (None, "time"), "hour": (None, "hour"), "day": (None, "day"),
             "src_comp": ("comp", "src_comp"), "dst_comp": ("comp", "dst_comp"),
             "src_userdom": ("userdom", "src_user_full"), "dst_userdom": ("userdom", "dst_user_full"),
             "src_user_cat": ("enum:user_category", "src_user_cat"), "dst_user_cat": ("enum:user_category", "dst_user_cat"),
             "auth_type": ("enum:auth_type", "auth_type_c"), "logon_type": ("enum:logon_type", "logon_type_c"),
             "auth_orient": ("enum:auth_orient", "auth_orient_c"), "outcome": ("enum:outcome", "outcome_c"),
             "is_self_loop": (None, "is_self_loop")},
    "proc": {"time": (None, "time"), "hour": (None, "hour"), "day": (None, "day"), "comp": ("comp", "comp"),
             "userdom": ("userdom", "user_full"), "user_cat": ("enum:user_category", "user_cat"),
             "proc_id": ("proc", "proc_name_c"), "start_end": ("enum:start_end", "start_end_c")},
    "flows": {"time": (None, "time"), "hour": (None, "hour"), "day": (None, "day"), "duration": (None, "duration"),
              "src_comp": ("comp", "src_comp"), "src_port_id": ("port", "src_port_c"), "dst_comp": ("comp", "dst_comp"),
              "dst_port_id": ("port", "dst_port_c"), "protocol": ("enum:protocol", "protocol_c"),
              "packets": (None, "packets"), "bytes": (None, "bytes")},
    "dns": {"time": (None, "time"), "hour": (None, "hour"), "day": (None, "day"),
            "src_comp": ("comp", "src_comp"), "resolved_comp": ("comp", "resolved_comp")},
    "redteam": {"time": (None, "time"), "hour": (None, "hour"), "day": (None, "day"),
                "userdom": ("userdom", "user_full"), "user_cat": ("enum:user_category", "user_cat"),
                "src_comp": ("comp", "src_comp"), "dst_comp": ("comp", "dst_comp")},
}
TABLE = {"comp": ("computers", "comp_id", "comp_name"), "userdom": ("userdoms", "userdom_id", "userdom"),
         "proc": ("processes", "proc_id", "proc_name"), "port": ("ports", "port_id", "port")}


class Decoder:
    def __init__(self):
        self.t = {k: pl.read_parquet(MAP_DIR / f"{f}.parquet", columns=[i, n]) for k, (f, i, n) in TABLE.items()}
        self.enums = load_json(MAP_DIR / "enums.json")

    def size(self, kind: str) -> int:
        return self.t[kind].height if not kind.startswith("enum:") else len(self.enums[kind[5:]])

    def valid_codes(self, kind: str) -> list[int]:
        return list(self.enums[kind[5:]].values())

    def expr(self, col: str, kind: str | None) -> pl.Expr:
        if kind is None:
            return pl.col(col).cast(pl.String)
        if kind.startswith("enum:"):
            m = self.enums[kind[5:]]
            return pl.col(col).replace_strict(list(m.values()), list(m.keys()), return_dtype=pl.String)
        _, i, n = TABLE[kind]
        return pl.col(col).replace_strict(self.t[kind][i], self.t[kind][n], return_dtype=pl.String)


def verify_source(src: str, D: Decoder) -> tuple[list[tuple[str, str, str]], dict]:
    res = []
    days = raw_days(src)
    spec = DECODE[src]

    # ------------------------------------------------------------------ row counts
    raw_n = {d: pl.scan_parquet(str(raw_file(src, d))).select(pl.len()).collect().item() for d in days}
    clean_n = {d: (pl.scan_parquet(str(clean_file(src, d))).select(pl.len()).collect().item()
                   if clean_file(src, d).exists() else -1) for d in days}
    bad = [d for d in days if raw_n[d] != clean_n[d]]
    res.append(("rows", "PASS" if not bad else "FAIL",
                f"raw={sum(raw_n.values()):,} clean={sum(clean_n.values()):,} days={len(days)} mismatched_days={bad}"))

    lf = pl.scan_parquet([str(clean_file(src, d)) for d in days])
    schema = lf.collect_schema()
    # ------------------------------------------------------------------ nulls / ranges / sortedness (one scan)
    aggs = [pl.col(c).null_count().alias(f"null:{c}") for c in schema.names()]
    for c, (kind, _) in spec.items():
        if kind and not kind.startswith("enum:"):
            aggs += [pl.col(c).min().alias(f"min:{c}"), pl.col(c).max().alias(f"max:{c}")]
        elif kind:
            aggs.append((~pl.col(c).is_in(D.valid_codes(kind))).sum().alias(f"badenum:{c}"))
    r = lf.select(aggs).collect(engine="streaming").row(0, named=True)
    nulls = {k[5:]: v for k, v in r.items() if k.startswith("null:") and v}
    res.append(("nulls", "PASS" if not nulls else "FAIL", "no nulls in any column" if not nulls else str(nulls)))
    rng_bad = {c: (r[f"min:{c}"], r[f"max:{c}"], D.size(k)) for c, (k, _) in spec.items()
               if k and not k.startswith("enum:") and not (0 <= r[f"min:{c}"] and r[f"max:{c}"] < D.size(k))}
    enum_bad = {c: r[f"badenum:{c}"] for c, (k, _) in spec.items() if k and k.startswith("enum:") and r[f"badenum:{c}"]}
    res.append(("id_range", "PASS" if not (rng_bad or enum_bad) else "FAIL",
                "all IDs in [0, table size), all enum codes valid" if not (rng_bad or enum_bad) else f"{rng_bad} {enum_bad}"))
    unsorted = [d for d in days if not pl.scan_parquet(str(clean_file(src, d))).select(pl.col("time").is_sorted()
                                                                                     if hasattr(pl.Expr, "is_sorted") else
                                                                                     (pl.col("time").diff() >= 0).all()).collect().item()]
    res.append(("sorted", "PASS" if not unsorted else "FAIL", "time non-decreasing in every day file" if not unsorted else f"days {unsorted}"))

    # ------------------------------------------------------------------ round trip
    rng = np.random.default_rng(SEED)
    total = sum(raw_n.values())
    k = min(N_SAMPLE, total)
    glob = np.sort(rng.choice(total, size=k, replace=False))   # global row numbers, without replacement
    offsets = np.cumsum([0] + [raw_n[d] for d in days])
    mism, checked, first_bad = 0, 0, None
    exp_cols = [e for _, e in spec.values()]
    for j, d in enumerate(days):
        idx = glob[(glob >= offsets[j]) & (glob < offsets[j + 1])] - offsets[j]
        if idx.size == 0:
            continue
        raw = (pl.scan_parquet(str(raw_file(src, d))).with_row_index("_i").filter(pl.col("_i").is_in(idx))
               .with_columns(R.clean_exprs(src)).select([pl.col(c).cast(pl.String).alias(c) for c in exp_cols])
               .collect(engine="streaming"))
        clean = (pl.scan_parquet(str(clean_file(src, d))).with_row_index("_i").filter(pl.col("_i").is_in(idx))
                 .select([D.expr(c, kind).alias(e) for c, (kind, e) in spec.items()]).collect(engine="streaming"))
        checked += raw.height
        if raw.height != clean.height:
            mism += abs(raw.height - clean.height)
            continue
        neq = raw.with_row_index("_r").join(clean.with_row_index("_r"), on="_r", suffix="__c")
        bad_rows = neq.filter(pl.any_horizontal([pl.col(c).ne_missing(pl.col(f"{c}__c")) for c in exp_cols]))
        mism += bad_rows.height
        if bad_rows.height and first_bad is None:
            first_bad = bad_rows.head(1).to_dicts()[0]
    res.append(("roundtrip", "PASS" if mism == 0 and checked == k else "FAIL",
                f"{checked:,} sampled rows decoded == raw+rules, mismatches={mism}" + (f" e.g. {first_bad}" if first_bad else "")))

    succ = load_json(CLEAN_DIR / src / "_SUCCESS.json")
    info = {"rows_raw": sum(raw_n.values()), "rows_clean": sum(clean_n.values()),
            "schema": {k: str(v) for k, v in schema.items()},
            "exact_duplicate_rows": succ["exact_duplicate_rows"], "exact_duplicate_share": succ["exact_duplicate_share"],
            "rule_change_counts": succ["rule_change_counts"], "encode_elapsed_sec": succ["elapsed_sec"],
            "size_clean_gb": round(dir_size(CLEAN_DIR / src) / GB, 4), "size_raw_parquet_gb": round(dir_size(PARQUET_DIR / src) / GB, 4),
            "roundtrip_rows_checked": checked}
    return res, info


def main() -> int:
    t0 = time.time()
    D = Decoder()
    srcs = [s for s in SOURCES if (CLEAN_DIR / s / "_SUCCESS.json").exists()]
    from src.utils.paths import rel
    lines = [f"Clean-data verification  (clean={rel(CLEAN_DIR)}, mappings={rel(MAP_DIR)}, seed={SEED})", "",
             f"{'source':<8} {'check':<10} {'result':<6} detail", "-" * 110]
    stats, summary, ok_all = {}, [], True
    for s in srcs:
        try:
            res, info = verify_source(s, D)
        except Exception as e:
            res, info = [("error", "FAIL", f"{type(e).__name__}: {e}")], {}
        ok = all(r[1] == "PASS" for r in res)
        ok_all &= ok
        summary.append(f"{s}={'PASS' if ok else 'FAIL'}")
        lines += [f"{s:<8} {c:<10} {st:<6} {d}" for c, st, d in res] + [""]
        stats[s] = info
    size_clean, size_raw = dir_size(CLEAN_DIR), dir_size(PARQUET_DIR)
    lines += [f"Disk: data/clean {size_clean / GB:.3f} GB vs data/parquet {size_raw / GB:.3f} GB "
              f"(ratio {size_clean / size_raw:.2f})" if size_raw else "",
              "SUMMARY: " + "  ".join(summary) + f"   OVERALL={'PASS' if ok_all and srcs else 'FAIL'}"]
    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "verify_clean.txt").write_text(text + "\n", encoding="utf-8")
    mstats = load_json(MAP_DIR / "mapping_stats.json")
    save_json({"sources": stats, "disk_gb": {"clean": round(size_clean / GB, 4), "parquet": round(size_raw / GB, 4)},
               "mapping_sizes": mstats["sizes"], "enum_sizes": mstats["enum_sizes"],
               "verify_elapsed_sec": round(time.time() - t0, 1), "overall": "PASS" if ok_all and srcs else "FAIL"},
              REPORT_DIR / "clean_stats.json")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
