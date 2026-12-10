"""Step 2 verification: check the Parquet output of to_parquet.py against _SUCCESS.json and the raw .gz.

Checks per source:
  rows      Parquet row count == rows_written in _SUCCESS.json (and rows_read - malformed)
  time      min/max(time) == time_min/time_max in _SUCCESS.json
  schema    column names + dtypes as expected (config columns + hive 'day')
  day       every row's partition day == time // 86400
  head      first 5 Parquet rows == first 5 well-formed raw lines ("?" -> None)

Usage:
    python src/data/verify_parquet.py                                   # data/parquet
    python src/data/verify_parquet.py --parquet-dir data/parquet_test --out reports/audit/verify_parquet_test.txt
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.config import load_config  # noqa: E402

N_HEAD = 5


def raw_head(path: Path, columns: list[str], int_cols: set[str], n: int) -> list[tuple]:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="") as f:
        for line in f:
            parts = line.rstrip("\r\n").split(",")
            if len(parts) != len(columns):
                continue  # malformed lines are skipped by the converter too
            row = []
            for c, v in zip(columns, parts):
                if v == "?":
                    row.append(None)
                elif c in int_cols:
                    row.append(int(v))
                else:
                    row.append(v)
            rows.append(tuple(row))
            if len(rows) >= n:
                break
    return rows


def verify_source(source: str, cfg: dict, pq_dir: Path) -> list[tuple[str, str, str]]:
    """Return list of (check, PASS/FAIL, detail)."""
    res: list[tuple[str, str, str]] = []
    scfg = cfg["sources"][source]
    src_dir = pq_dir / source
    success = src_dir / "_SUCCESS.json"
    if not success.exists():
        return [("exists", "FAIL", f"no {success}")]
    stats = json.loads(success.read_text(encoding="utf-8"))
    columns = scfg["columns"]
    int_cols = set(scfg.get("int_columns", []))
    spd = cfg["time"]["seconds_per_day"]

    lf = pl.scan_parquet(str(src_dir / "**" / "*.parquet"), hive_partitioning=True)

    # schema
    schema = lf.collect_schema()
    exp = {c: (pl.Int64 if c in int_cols else pl.String) for c in columns}
    got_names = list(schema.names())
    ok = got_names[: len(columns)] == columns and "day" in got_names and all(
        schema[c] == exp[c] for c in columns)
    res.append(("schema", "PASS" if ok else "FAIL",
                ", ".join(f"{n}:{schema[n]}" for n in got_names)))

    agg = lf.select(
        pl.len().alias("n"),
        pl.col("time").min().alias("tmin"),
        pl.col("time").max().alias("tmax"),
        (pl.col("day").cast(pl.Int64) != (pl.col("time") // spd)).sum().alias("bad_day"),
    ).collect().row(0, named=True)

    n_ok = agg["n"] == stats["rows_written"] == stats["rows_read"] - stats["malformed_lines"]
    res.append(("rows", "PASS" if n_ok else "FAIL",
                f"parquet={agg['n']:,} rows_written={stats['rows_written']:,} "
                f"rows_read={stats['rows_read']:,} malformed={stats['malformed_lines']:,}"))

    t_ok = agg["tmin"] == stats["time_min"] and agg["tmax"] == stats["time_max"]
    res.append(("time", "PASS" if t_ok else "FAIL",
                f"parquet=[{agg['tmin']}, {agg['tmax']}] success=[{stats['time_min']}, "
                f"{stats['time_max']}]"))

    res.append(("day", "PASS" if agg["bad_day"] == 0 else "FAIL",
                f"rows with day != time//{spd}: {agg['bad_day']:,}"))

    # first rows: read the earliest day file directly (preserves file order)
    day_dirs = sorted(src_dir.glob("day=*"), key=lambda p: int(p.name.split("=")[1]))
    pq_rows = (pl.read_parquet(day_dirs[0] / "part-0000.parquet", columns=columns)
               .head(N_HEAD).rows())
    raw_rows = raw_head(Path(cfg["paths"]["raw_dir"]) / scfg["file"], columns, int_cols, N_HEAD)
    h_ok = pq_rows == raw_rows
    detail = f"{len(pq_rows)} rows identical" if h_ok else f"parquet={pq_rows} raw={raw_rows}"
    res.append(("head", "PASS" if h_ok else "FAIL", detail))
    return res


def main() -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Verify Parquet output of to_parquet.py")
    ap.add_argument("--parquet-dir", default=cfg["paths"]["parquet_dir"])
    ap.add_argument("--sources", nargs="+", default=None,
                    help="default: every source that has a _SUCCESS.json")
    ap.add_argument("--out", default=str(Path(cfg["paths"]["audit_dir"]) / "verify_parquet.txt"))
    args = ap.parse_args()

    pq_dir = Path(args.parquet_dir)
    sources = args.sources or [s for s in cfg["sources"]
                               if (pq_dir / s / "_SUCCESS.json").exists()]
    from src.utils.paths import rel
    lines = [f"Parquet verification  (parquet-dir={rel(pq_dir)})", ""]
    lines.append(f"{'source':<9} {'check':<7} {'result':<6} detail")
    lines.append("-" * 100)
    all_ok = True
    summary = []
    for s in sources:
        try:
            res = verify_source(s, cfg, pq_dir)
        except Exception as e:
            res = [("error", "FAIL", f"{type(e).__name__}: {e}")]
        src_ok = all(r[1] == "PASS" for r in res)
        all_ok &= src_ok
        summary.append((s, "PASS" if src_ok else "FAIL"))
        for check, status, detail in res:
            lines.append(f"{s:<9} {check:<7} {status:<6} {detail}")
        lines.append("")
    lines.append("SUMMARY: " + "  ".join(f"{s}={r}" for s, r in summary)
                 + f"   OVERALL={'PASS' if all_ok and summary else 'FAIL'}")
    text = "\n".join(lines)
    print(text)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved to {args.out}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
