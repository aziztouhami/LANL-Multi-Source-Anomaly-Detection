"""Metric functions for the evaluation protocol (configs/eval.yaml). Pure numpy, unit-tested against scikit-learn.

Conventions: higher score = more suspicious; y = 1 for known red-team activity, 0 = UNLABELED (not benign).

Ties. Heuristic scores are heavily tied (e.g. every edge unseen in train shares the top train-rarity score), so every
metric is the EXPECTED value under a uniformly random order within ties -- deterministic, and independent of the
arbitrary storage order:
  - PR-AUC / ROC-AUC: scikit-learn convention (one threshold per distinct score).
  - Precision@k / Recall@k: the tie group crossing position k is counted fractionally.
  - Alert rule from a budget: (threshold, fraction): items with score > threshold alert; items with score == threshold
    alert with probability `fraction`, chosen so the VALIDATION period produces exactly B alerts/day. Counts at the
    threshold (alerts, TP, FP, event detections, detection delays) are expectations under that rule.
"""
from __future__ import annotations

import numpy as np


def _distinct_thresholds(y: np.ndarray, s: np.ndarray):
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order].astype(np.float64)
    last = np.r_[np.nonzero(np.diff(s_sorted))[0], len(s_sorted) - 1]    # last index of each distinct score
    tp = np.cumsum(y_sorted)[last]
    fp = (last + 1) - tp
    return tp, fp


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """PR-AUC as average precision (identical to sklearn.metrics.average_precision_score)."""
    y, s = np.asarray(y), np.asarray(s, dtype=np.float64)
    P = y.sum()
    if P == 0:
        return float("nan")
    tp, fp = _distinct_thresholds(y, s)
    return float(np.sum(np.diff(np.r_[0.0, tp / P]) * (tp / (tp + fp))))


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC-AUC with ties handled like sklearn (trapezoid over distinct thresholds)."""
    y, s = np.asarray(y), np.asarray(s, dtype=np.float64)
    P, N = y.sum(), len(y) - y.sum()
    if P == 0 or N == 0:
        return float("nan")
    tp, fp = _distinct_thresholds(y, s)
    return float(np.trapezoid(np.r_[0.0, tp / P], np.r_[0.0, fp / N]))


def top_k(y: np.ndarray, s: np.ndarray, k: int) -> tuple[float, float]:
    """Expected (Precision@k, Recall@k) under a random order within ties."""
    y, s = np.asarray(y), np.asarray(s, dtype=np.float64)
    k = min(k, len(y))
    if k == 0:
        return float("nan"), float("nan")
    kth = np.partition(-s, k - 1)[k - 1] * -1            # score of the k-th item
    above, tie = s > kth, s == kth
    n_above = int(above.sum())
    hits = y[above].sum() + (k - n_above) * (y[tie].sum() / tie.sum())
    P = y.sum()
    return float(hits / k), (float(hits / P) if P else float("nan"))


def threshold_from_budget(val_scores: np.ndarray, n_val_days: float, alerts_per_day: float) -> tuple[float, float]:
    """Label-free alert rule from validation scores: (threshold, fraction at the threshold) giving exactly
    round(B * days) expected alerts on validation."""
    s = np.asarray(val_scores, dtype=np.float64)
    n = int(round(alerts_per_day * n_val_days))
    if n <= 0 or len(s) == 0:
        return float("inf"), 0.0
    if n >= len(s):
        return float(s.min()), 1.0
    thr = -np.partition(-s, n - 1)[n - 1]
    n_above, n_tie = int((s > thr).sum()), int((s == thr).sum())
    return float(thr), float((n - n_above) / n_tie)


def alert_prob(s: np.ndarray, thr: float, frac: float) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    return np.where(s > thr, 1.0, np.where(s == thr, frac, 0.0))


def at_threshold(y: np.ndarray, s: np.ndarray, thr: float, frac: float, n_days: float) -> dict:
    y = np.asarray(y)
    pa = alert_prob(s, thr, frac)
    tp, alerts = float(pa[y == 1].sum()), float(pa.sum())
    fp = alerts - tp
    P, N = int(y.sum()), int((y == 0).sum())
    prec = tp / alerts if alerts else float("nan")
    rec = tp / P if P else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (P and alerts and tp > 0) else (0.0 if P else float("nan"))
    return {"threshold": thr, "fraction_at_threshold": frac, "alerts": alerts, "alerts_per_day": alerts / n_days if n_days else float("nan"),
            "tp": tp, "fp": fp, "precision": prec, "recall": rec, "f1": f1, "fpr": fp / N if N else float("nan")}


def detection_delay(groups_first_hour: dict, group_alerts: dict) -> dict:
    """groups_first_hour: {group: hour of its first red-team event};
    group_alerts: {group: [(hour, alert probability), ...]} for the group's positive edge-hours (independent alerts).
    Returns the expected number of detected groups and the median/mean over groups of the expected delay given
    detection (delay = first alerting hour - first event hour, hours >= first event hour only)."""
    p_det, exp_delay = {}, {}
    for g, h0 in groups_first_hour.items():
        items = sorted((h, p) for h, p in group_alerts.get(g, []) if h >= h0 and p > 0)
        # combine edge-hours of the same hour: P(alert in hour) = 1 - prod(1 - p)
        by_h: dict[int, float] = {}
        for h, p in items:
            by_h[h] = 1 - (1 - by_h.get(h, 0.0)) * (1 - p)
        none, ed = 1.0, 0.0
        for h in sorted(by_h):
            ed += none * by_h[h] * (h - h0)
            none *= 1 - by_h[h]
        p_det[g] = 1 - none
        if p_det[g] > 0:
            exp_delay[g] = ed / p_det[g]
    v = np.array(list(exp_delay.values()), dtype=np.float64)
    det = float(sum(p_det.values()))
    return {"groups": len(groups_first_hour), "detected": det, "never_detected": len(groups_first_hour) - det,
            "median_delay_h": float(np.median(v)) if len(v) else float("nan"),
            "mean_delay_h": float(np.average(v, weights=[p_det[g] for g in exp_delay])) if len(v) else float("nan"),
            "delays": {str(g): float(d) for g, d in exp_delay.items()}, "p_detected": {str(g): float(p) for g, p in p_det.items()}}


def event_recall(event_p_detect: np.ndarray, never_in_auth: np.ndarray) -> dict:
    """Event unit (expected): unmatchable events (pair never in auth) are counted as MISSED; variant excluding them."""
    d, u = np.asarray(event_p_detect, dtype=np.float64), np.asarray(never_in_auth, bool)
    d = np.where(u, 0.0, d)
    n, n_ex = len(d), int((~u).sum())
    return {"events": n, "detected": float(d.sum()), "recall": float(d.sum() / n) if n else float("nan"),
            "events_excl_unmatchable": n_ex, "recall_excl_unmatchable": float(d.sum() / n_ex) if n_ex else float("nan")}
