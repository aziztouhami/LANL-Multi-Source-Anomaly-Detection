"""Could the PR-AUC gap between a model and a baseline be chance?

    python src/eval/bootstrap.py --methods pair_history multi_source --baseline causal_rarity

Whole hours are resampled with replacement, because connections of one hour are not independent. Both methods are scored on
the same resampled hours. This covers the choice of test hours only, not the randomness of training (one seed per run).
Also reports how many red-team connections each method catches with the same number of alerts per day.
Writes reports/results/bootstrap.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app import data as D  # noqa: E402
from src.utils import paths as P  # noqa: E402

ALERTS_PER_DAY = (200, 1000, 6000)


class WeightedAP:
    """Average precision (ties grouped) for any weight per hour.

    It only changes at scores held by a red-team connection, so the connections at or above each such score are counted
    once per hour; every resample is then a small matrix product.
    """

    def __init__(self, scores: np.ndarray, red: np.ndarray, hour: np.ndarray, n_hours: int):
        self.levels = np.unique(scores[red])[::-1]
        self.total = np.zeros((len(self.levels), n_hours), np.int64)
        self.found = np.zeros_like(self.total)
        starts = np.searchsorted(hour, np.arange(n_hours + 1))              # rows are ordered by hour
        for h in range(n_hours):
            part = slice(starts[h], starts[h + 1])
            for table, values in ((self.total, scores[part]), (self.found, scores[part][red[part]])):
                values = np.sort(values)
                table[:, h] = len(values) - np.searchsorted(values, self.levels, side="left")

    def __call__(self, hour_weight: np.ndarray) -> float:
        tp, total = self.found @ hour_weight, self.total @ hour_weight
        if tp[-1] == 0:
            return float("nan")
        return float((np.diff(tp, prepend=0) * tp / np.maximum(total, 1)).sum() / tp[-1])


def caught_at(scores: np.ndarray, red: np.ndarray, k: int) -> float:
    """Expected red-team connections among the k highest scores; ties at the cut are shared evenly."""
    cut = np.partition(scores, len(scores) - k)[len(scores) - k]
    above, tie = scores > cut, scores == cut
    return float(red[above].sum() + red[tie].sum() * (k - above.sum()) / tie.sum())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["pair_history", "multi_source"])
    ap.add_argument("--baseline", default="causal_rarity")
    ap.add_argument("--samples", type=int, default=1000)
    args = ap.parse_args()
    rows = []
    for period in D.PERIODS:
        edges = D.period_edges(period)
        red, hours = edges["redteam"], D.period_hours(period)
        hour = np.searchsorted(hours, edges["hour"])
        methods = [args.baseline, *args.methods]
        scores = {m: D.period_scores(m, period, len(red)) for m in methods}
        weighted = {m: WeightedAP(scores[m], red, hour, len(hours)) for m in methods}
        assert (np.diff(hour) >= 0).all()
        rng = np.random.default_rng(0)
        draws = [rng.multinomial(len(hours), np.full(len(hours), 1 / len(hours))) for _ in range(args.samples)]
        boot = {m: np.array([f(w) for w in draws]) for m, f in weighted.items()}
        for m in methods:
            ratio = boot[m] / boot[args.baseline]
            ratio = ratio[np.isfinite(ratio)]
            rows.append({"part": period, "method": m, "pr_auc": weighted[m](np.ones(len(hours), np.int64)),
                         "ratio_to_baseline_low": np.quantile(ratio, 0.025), "ratio_to_baseline_high": np.quantile(ratio, 0.975),
                         "share_of_samples_above_baseline": float((ratio > 1).mean()),
                         "redteam": int(red.sum()), "redteam_hours": len(np.unique(hour[red])),
                         **{f"caught_at_{a}_per_day": caught_at(scores[m], red, round(a * len(hours) / 24)) for a in ALERTS_PER_DAY}})
    df = pl.DataFrame(rows)
    df.write_csv(P.RESULTS / "bootstrap.csv", float_precision=8)
    with pl.Config(tbl_cols=-1, tbl_width_chars=240):
        print(df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
