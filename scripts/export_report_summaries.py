"""Export the small summaries that the notebooks need into reports/prep/, so they re-run WITHOUT data/.

Writes (all small, no absolute paths):
  parquet_success.json          the 5 data/parquet/<src>/_SUCCESS.json (raw_file made relative)
  mapping_stats.json            data/mappings/mapping_stats.json
  vocab_meta.json               data/vocab/vocab_meta.json
  labels_meta.json              data/labels/labels_meta.json
  windows_index_summary.csv     data/windows/index.parquet (one row per hour, without file hashes)
  host_availability_by_part.csv share of hosts with each source, per split part (from host_hour_index.parquet)

    python scripts/export_report_summaries.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import paths as P  # noqa: E402

PART_ORDER = {"train": 0, "val": 1, "test_T1": 2, "test_T2": 3, "quiet": 4}


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def dump(obj, name: str) -> None:
    (P.PREP_REPORTS / name).write_text(json.dumps(obj, indent=2), encoding="utf-8")
    print("wrote", P.rel(P.PREP_REPORTS / name))


def main() -> int:
    P.PREP_REPORTS.mkdir(parents=True, exist_ok=True)
    succ = {}
    for s in ("auth", "proc", "flows", "dns", "redteam"):
        d = load(P.PARQUET / s / "_SUCCESS.json")
        d["raw_file"] = f"data/raw/{Path(d['raw_file']).name}"
        succ[s] = d
    dump(succ, "parquet_success.json")
    dump(load(P.MAPPINGS / "mapping_stats.json"), "mapping_stats.json")
    dump(load(P.VOCAB / "vocab_meta.json"), "vocab_meta.json")
    dump(load(P.LABELS / "labels_meta.json"), "labels_meta.json")
    idx = pl.read_parquet(P.WINDOWS / "index.parquet").drop("sha256")
    idx.write_csv(P.PREP_REPORTS / "windows_index_summary.csv")
    print("wrote", P.rel(P.PREP_REPORTS / "windows_index_summary.csv"))
    hh = pl.read_parquet(P.WINDOWS / "host_hour_index.parquet").join(idx.select("hour", "part"), on="hour")
    av = (hh.group_by("part").agg([pl.col(f"host_has_{s}").mean().alias(f"share_hosts_with_{s}") for s in ("auth", "proc", "flows", "dns")]
                                  + [pl.len().alias("host_hours")])
          .with_columns(pl.col("part").replace_strict(PART_ORDER, default=9).alias("_o")).sort("_o").drop("_o"))
    av.write_csv(P.PREP_REPORTS / "host_availability_by_part.csv")
    print("wrote", P.rel(P.PREP_REPORTS / "host_availability_by_part.csv"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
