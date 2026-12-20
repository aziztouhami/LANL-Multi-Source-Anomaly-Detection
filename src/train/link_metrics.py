"""Self-supervised validation metrics for edge existence (real edge of hour t = 1, sampled non-edge = 0).

These measure how well the model predicts NORMAL traffic; they are used for early stopping and model selection.
They are deliberately separate from the evaluation package: training code may not depend on it at all
(tests/test_no_label_leakage.py), so nothing here can reach the evaluation ground truth.
Both functions match scikit-learn (average_precision_score, roc_auc_score), ties included; see tests/test_train.py.
"""
from __future__ import annotations

import numpy as np


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """Area under the precision-recall curve, step-wise: sum over thresholds of (recall gain) x precision."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")          # highest score first
    s, y = s[order], y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(~y)
    last_of_tie = np.r_[np.diff(s) != 0, True]         # tied scores form ONE threshold
    tp, fp = tp[last_of_tie], fp[last_of_tie]
    precision = tp / (tp + fp)
    recall = tp / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Probability that a random positive scores higher than a random negative (ties count 1/2), via average ranks."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(counts) - (counts - 1) / 2.0  # 1-based average rank of each distinct score
    ranks = avg_rank[inverse]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
