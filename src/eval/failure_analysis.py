"""Which red-team connections does a method catch, which does it miss, and what fills its alerts?

Post-hoc analysis of finished scores (evaluation only: never use it to choose a model or a setting). Every edge-hour of
a test period falls in one group per question below; for each group we report how many edges and red-team edges it has,
how far down the ranking the red-team edges sit, and how the alerts of the validation threshold are spread.

    python src/eval/failure_analysis.py --methods causal_rarity multi_source

Output: reports/results/failure_analysis.{csv,md}
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.data.feature_spec import FeatureSpec  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval.evaluate import DOMINANT, Catalog, load_scores  # noqa: E402
from src.utils import paths as P  # noqa: E402

PARTS = ["test_T1", "test_T2"]
CONTEXT_HOURS = 24


def load_window(hour: int, column: int) -> tuple[np.ndarray, np.ndarray]:
    """(hosts of the hour, number of earlier hours in which each edge existed)"""
    with np.load(P.WINDOWS / "hours" / f"hour_{hour:04d}.npz") as z:
        return z["host_comp_ids"], z["edge_attr"][:, column]


def edge_context(cat: Catalog, part: str) -> dict[str, np.ndarray]:
    """Per edge-hour: earlier hours of the pair, and whether each endpoint appears in the 24 context hours."""
    c = cat.get(part)
    column = FeatureSpec().names("edge").index("edge_prior_hours")
    hours = cat.hours[part]
    n_comps = int(max(c["src"].max(), c["dst"].max())) + 1
    last_seen = np.full(n_comps, -10**6, np.int64)

    def mark(hosts, hour):
        last_seen[hosts[hosts < n_comps]] = hour

    for h in range(hours[0] - CONTEXT_HOURS, hours[0]):
        if h in cat.available:
            mark(load_window(h, column)[0], h)
    prior, src_known, dst_known = [], [], []
    for h in hours:
        hosts, p = load_window(h, column)
        a = c["offset"][h]
        src, dst = c["src"][a:a + len(p)], c["dst"][a:a + len(p)]
        prior.append(p)
        src_known.append(last_seen[src] >= h - CONTEXT_HOURS)      # before marking h: the model never sees hour h
        dst_known.append(last_seen[dst] >= h - CONTEXT_HOURS)
        mark(hosts, h)
    return {"prior": np.concatenate(prior), "src_known": np.concatenate(src_known), "dst_known": np.concatenate(dst_known)}


def groups(ctx: dict[str, np.ndarray], from_dominant: np.ndarray) -> list[tuple[str, str, np.ndarray]]:
    prior, known = ctx["prior"], ctx["src_known"] & ctx["dst_known"]
    return [("all", "all edges", np.ones(len(prior), bool)),
            ("source", DOMINANT, from_dominant),
            ("source", "other computers", ~from_dominant),
            ("pair history", "never seen before", prior == 0),
            ("pair history", "seen in 1-5 earlier hours", (prior >= 1) & (prior <= 5)),
            ("pair history", "seen in more than 5", prior > 5),
            ("24 h context", "both computers active", known),
            ("24 h context", "one or both absent", ~known)]


def group_rows(y: np.ndarray, scores: np.ndarray, threshold: tuple[float, float], days: float,
               named_groups: list[tuple[str, str, np.ndarray]]) -> list[dict]:
    """`alerts/day to reach half` = daily alerts needed so that half of the group's red-team edges would alert."""
    prob = M.alert_prob(scores, *threshold)
    order = np.sort(scores)
    positives = np.flatnonzero(y)
    at_or_above = np.zeros(len(y), np.int64)
    at_or_above[positives] = len(order) - np.searchsorted(order, scores[positives], side="left")
    rows = []
    for question, name, mask in named_groups:
        red = mask & (y > 0)
        n_red = int(red.sum())
        rows.append({"question": question, "group": name, "edges": int(mask.sum()), "redteam": n_red,
                     "redteam_detected": float(prob[red].sum()),
                     "alerts_per_day": float(prob[mask].sum() / days),
                     "alerts_per_day_to_reach_half": float(np.median(at_or_above[red]) / days) if n_red else None})
    return rows


def to_markdown(df: pl.DataFrame, budget: int) -> str:
    out = [f"# Failure analysis\n\nAlert threshold: {budget} alerts per day on the validation hours. "
           "\"Alerts/day to reach half\" is the daily alert volume at which half of the group's red-team edges would "
           "be caught: lower is better. Written by `src/eval/failure_analysis.py`.\n"]
    for (part, method), t in df.group_by(["part", "method"], maintain_order=True):
        out.append(f"\n## {method}, {part.removeprefix('test_')}\n\n| question | group | edges | red-team edges | caught | "
                   "alerts/day | alerts/day to reach half |\n|---|---|---:|---:|---:|---:|---:|")
        for r in t.iter_rows(named=True):
            half = "-" if r["alerts_per_day_to_reach_half"] is None else f"{r['alerts_per_day_to_reach_half']:,.0f}"
            out.append(f"| {r['question']} | {r['group']} | {r['edges']:,} | {r['redteam']:,} | {r['redteam_detected']:.1f} | "
                       f"{r['alerts_per_day']:,.1f} | {half} |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--methods", nargs="+", default=["causal_rarity", "multi_source"])
    ap.add_argument("--budget", type=int, default=200, help="alerts per day on validation")
    args = ap.parse_args()
    cat = Catalog(yaml.safe_load(P.config("eval.yaml").read_text(encoding="utf-8")))
    val_hours = cat.hours["val"]
    thresholds = {m: M.threshold_from_budget(load_scores(m, val_hours), len(val_hours) / 24, args.budget) for m in args.methods}
    rows = []
    for part in PARTS:
        c = cat.get(part)
        named = groups(edge_context(cat, part), c["src"] == cat.dominant)
        for m in args.methods:
            scores = load_scores(m, cat.hours[part])
            if len(scores) != len(c["y"]):
                raise ValueError(f"{m}: {len(scores)} scores for {len(c['y'])} edges in {part}")
            rows += [{"part": part, "method": m, **r}
                     for r in group_rows(c["y"], scores, thresholds[m], len(cat.hours[part]) / 24, named)]
        cat._cache.pop(part)                                         # one period in memory at a time
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_csv(P.RESULTS / "failure_analysis.csv")
    md = to_markdown(df, args.budget)
    (P.RESULTS / "failure_analysis.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
