"""The ONLY entry point to the red-team ground truth (data/labels/). EVALUATION ONLY.

Never import this module from src/data, src/train or src/models: tests/test_no_label_leakage.py enforces it.
A positive label means known red-team activity; label 0 means UNLABELED (not benign).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
from src.utils import paths as _P  # noqa: E402
LABEL_DIR = _P.LABELS


def _check():
    from src.data.prep_utils import check_split_hash
    check_split_hash(meta(), "data/labels")


@lru_cache(maxsize=1)
def meta() -> dict:
    return json.loads((LABEL_DIR / "labels_meta.json").read_text(encoding="utf-8"))


def events() -> pl.DataFrame:
    _check()
    return pl.read_parquet(LABEL_DIR / "redteam_events.parquet")


def edge_hour_labels() -> pl.DataFrame:
    _check()
    return pl.read_parquet(LABEL_DIR / "edge_hour_labels.parquet")


def host_hour_labels() -> pl.DataFrame:
    _check()
    return pl.read_parquet(LABEL_DIR / "host_hour_labels.parquet")


@lru_cache(maxsize=1)
def _manifest() -> dict[int, dict]:
    m = json.loads((LABEL_DIR / "manifest.json").read_text(encoding="utf-8"))
    return {r["hour"]: r for r in m["hours"]}


def labeled_hours() -> list[int]:
    return sorted(_manifest())


def hour_labels(hour: int, n_edges: int, n_hosts: int) -> tuple[np.ndarray, np.ndarray]:
    """(edge_label [n_edges], host_label [n_hosts]) aligned with data/windows/hours/hour_HHHH.npz; zeros if no red team."""
    man = _manifest()
    if hour not in man:
        return np.zeros(n_edges, np.int8), np.zeros(n_hosts, np.int8)
    r = man[hour]
    if (r["n_edges"], r["n_hosts"]) != (n_edges, n_hosts):
        raise ValueError(f"hour {hour}: label arrays ({r['n_edges']}, {r['n_hosts']}) do not match window ({n_edges}, {n_hosts})")
    with np.load(LABEL_DIR / "hours" / f"hour_{hour:04d}.npz") as z:
        return z["edge_label"], z["host_label"]
