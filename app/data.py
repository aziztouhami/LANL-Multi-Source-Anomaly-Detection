"""Data access for the Streamlit demo (no Streamlit code here, so that it can be tested on its own).

Reads the score files (data/scores/<method>/), the hourly windows, the computer names and, only to MARK known
red-team activity on screen, the evaluation labels through src.eval.labels.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.data.feature_spec import FeatureSpec  # noqa: E402
from src.eval import labels as L  # noqa: E402
from src.eval.metrics import alert_prob  # noqa: E402
from src.eval.report_figures import BASELINES, RUNS  # noqa: E402,F401  (names shown by the app)
from src.utils import paths as P  # noqa: E402

PERIODS = {"test_T1": "T1: days 10-14, all four sources", "test_T2": "T2: days 15-29, network flows reduced or missing"}
DETAILS = ["n_events", "n_fail", "edge_prior_hours"]


def scored_methods() -> list[str]:
    """Methods that have both complete scores and an evaluation (which holds the alert thresholds)."""
    if not P.SCORES.exists() or not (P.WINDOWS / "index.parquet").exists():
        return []
    return sorted(p.name for p in P.SCORES.iterdir() if (p / "meta.json").exists() and (P.RESULTS / f"{p.name}.json").exists())


def period_hours(period: str) -> list[int]:
    part = yaml.safe_load(P.config("splits.yaml").read_text(encoding="utf-8"))["parts"][period]
    available = set(pl.read_parquet(P.WINDOWS / "index.parquet", columns=["hour"])["hour"].to_list())
    return [h for h in range(part["start_hour"], part["end_hour"]) if h in available]


def computer_names() -> np.ndarray:
    """names[comp_id]"""
    comps = pl.read_parquet(P.MAPPINGS / "computers.parquet", columns=["comp_id", "comp_name"]).sort("comp_id")
    assert (comps["comp_id"].to_numpy() == np.arange(comps.height)).all()
    return comps["comp_name"].to_numpy()


def period_edges(period: str) -> dict[str, np.ndarray]:
    """Every edge-hour of a period, in score-file order: hour, position in the hour, src, dst, known red team."""
    cols = {k: [] for k in ("hour", "pos", "src", "dst", "redteam")}
    for h in period_hours(period):
        with np.load(P.WINDOWS / "hours" / f"hour_{h:04d}.npz") as z:
            hosts, ei = z["host_comp_ids"], z["edge_index"]
        n = ei.shape[1]
        edge_label, _ = L.hour_labels(h, n, len(hosts))
        cols["hour"].append(np.full(n, h, np.int16))
        cols["pos"].append(np.arange(n, dtype=np.int32))
        cols["src"].append(hosts[ei[0]].astype(np.int32))
        cols["dst"].append(hosts[ei[1]].astype(np.int32))
        cols["redteam"].append(edge_label > 0)
    return {k: np.concatenate(v) for k, v in cols.items()}


def period_scores(method: str, period: str, n_edges: int) -> np.ndarray:
    s = np.concatenate([np.load(P.SCORES / method / f"hour_{h:04d}.npy") for h in period_hours(period)])
    if len(s) != n_edges:
        raise ValueError(f"{method}: {len(s)} scores for {n_edges} edges in {period}")
    return s


def thresholds(method: str) -> dict[int, tuple[float, float]]:
    """{alerts per day allowed on validation: (score threshold, share of ties that alert)}, as fixed by evaluate.py"""
    res = json.loads((P.RESULTS / f"{method}.json").read_text(encoding="utf-8"))
    return {int(b): (t["threshold"], t["fraction_at_threshold"]) for b, t in res["thresholds"].items()}


def top_connections(edges: dict, scores: np.ndarray, names: np.ndarray, k: int, mask: np.ndarray | None = None) -> pl.DataFrame:
    """The k highest-scoring edge-hours (optionally among `mask`), with details of the connection in that hour."""
    idx = np.arange(len(scores)) if mask is None else np.flatnonzero(mask)
    if len(idx) > k:
        idx = idx[np.argpartition(-scores[idx], k - 1)[:k]]
    idx = idx[np.lexsort((idx, -scores[idx]))]                      # score first, then time: deterministic
    df = pl.DataFrame({"rank": np.arange(1, len(idx) + 1), "day": edges["hour"][idx] // 24, "hour": edges["hour"][idx],
                       "source": names[edges["src"][idx]].astype(str), "destination": names[edges["dst"][idx]].astype(str),
                       "score": scores[idx], "known_redteam": edges["redteam"][idx]})
    cols = [FeatureSpec().names("edge").index(c) for c in DETAILS]
    details = np.zeros((len(idx), len(DETAILS)), np.int64)
    for h in np.unique(edges["hour"][idx]):
        rows = np.flatnonzero(edges["hour"][idx] == h)
        with np.load(P.WINDOWS / "hours" / f"hour_{h:04d}.npz") as z:
            details[rows] = z["edge_attr"][edges["pos"][idx[rows]]][:, cols]
    return df.with_columns(pl.Series(name, details[:, i]) for i, name in enumerate(DETAILS))


def hourly_summary(edges: dict, scores: np.ndarray, threshold: tuple[float, float]) -> pl.DataFrame:
    """Per hour: expected alerts at the threshold, known red-team edges, and how many of those alert."""
    prob = alert_prob(scores, *threshold)
    start = int(edges["hour"].min())
    hour = edges["hour"].astype(np.int64) - start
    n = int(hour.max()) + 1
    red = edges["redteam"]
    return pl.DataFrame({"hour": np.arange(start, start + n), "alerts": np.bincount(hour, prob, n),
                         "redteam_edges": np.bincount(hour[red], minlength=n),
                         "redteam_detected": np.bincount(hour[red], prob[red], n)})


def results_table(variant: str = "all") -> pl.DataFrame:
    path = P.RESULTS / ("comparison.csv" if variant == "all" else f"comparison_{variant}.csv")
    return pl.read_csv(path) if path.exists() else pl.DataFrame()


def optional_csv(name: str) -> pl.DataFrame:
    path = P.RESULTS / name
    return pl.read_csv(path) if path.exists() else pl.DataFrame()


def training_history() -> pl.DataFrame:
    return optional_csv("training_history.csv")


def failure_table() -> pl.DataFrame:
    return optional_csv("failure_analysis.csv")
