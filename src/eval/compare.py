"""Compare every evaluated method (baselines and trained runs) in one table -> reports/results/comparison.{csv,md}.

Reads reports/results/baselines.csv (written by evaluate.py for ALL methods, despite its name) and, for trained runs,
checkpoints/<method>/history.json (best self-supervised validation AP, epochs). Main metric: edge-hour PR-AUC on T1.

    python src/eval/compare.py                       # all methods in baselines.csv
    python src/eval/compare.py --reference causal_rarity --variant excl_C17693
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.utils import paths as P  # noqa: E402

COLUMNS = [("test_T1", "pr_auc"), ("test_T1", "roc_auc"), ("test_T1", "precision@100"), ("test_T1", "precision@1000"),
           ("test_T1", "recall@B200"), ("test_T2", "pr_auc"), ("test_T2", "roc_auc"), ("test_T2", "precision@1000")]


def comparison_table(results: pl.DataFrame, variant: str = "all", reference: str = "causal_rarity") -> pl.DataFrame:
    """One row per method, one column per (part, metric) of COLUMNS, sorted by T1 PR-AUC, plus the gain over `reference`."""
    r = results.filter((pl.col("unit") == "edge_hour") & (pl.col("variant") == variant))
    out = None
    for part, metric in COLUMNS:
        col = (r.filter((pl.col("part") == part) & (pl.col("metric") == metric))
               .select("method", pl.col("value").alias(f"{part.removeprefix('test_')} {metric}")))
        out = col if out is None else out.join(col, on="method", how="full", coalesce=True)
    if out is None or out.height == 0:
        return pl.DataFrame({"method": []})
    ref = out.filter(pl.col("method") == reference)["T1 pr_auc"]
    if ref.len():
        out = out.with_columns((pl.col("T1 pr_auc") / ref[0]).alias(f"T1 PR-AUC x {reference}"))
    return out.sort("T1 pr_auc", descending=True, nulls_last=True)


def training_summary(method: str) -> dict:
    hist_path = P.CHECKPOINTS / method / "history.json"
    if not hist_path.exists():
        return {}
    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    best = max(hist, key=lambda h: h["val_ap"])
    return {"epochs": len(hist), "best_epoch": best["epoch"], "val_link_ap": best["val_ap"]}


def to_markdown(df: pl.DataFrame) -> str:
    fmt = lambda v: "" if v is None else ((f"{v:.1e}" if 0 < abs(v) < 1e-3 else f"{v:.4f}") if isinstance(v, float) else str(v))  # noqa: E731
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.iter_rows()]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", default="all", choices=["all", "excl_C17693"])
    ap.add_argument("--reference", default="causal_rarity", help="best baseline so far (T1 PR-AUC 0.0018)")
    args = ap.parse_args()

    results = pl.read_csv(P.RESULTS / "baselines.csv")
    table = comparison_table(results, args.variant, args.reference)
    train = [{"method": m, **training_summary(m)} for m in table["method"].to_list()]
    train = pl.DataFrame([t for t in train if len(t) > 1]) if any(len(t) > 1 for t in train) else None
    if train is not None:
        table = table.join(train, on="method", how="left")

    suffix = "" if args.variant == "all" else f"_{args.variant}"
    table.write_csv(P.RESULTS / f"comparison{suffix}.csv")
    md = (f"Edge-hour results, variant `{args.variant}`. PR-AUC is the main metric; positives are rare "
          f"(random PR-AUC = positive rate). `val_link_ap` is the self-supervised edge-existence AP used for model "
          f"selection, not an anomaly metric.\n\n" + to_markdown(table))
    (P.RESULTS / f"comparison{suffix}.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
