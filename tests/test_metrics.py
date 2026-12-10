"""Metric functions vs scikit-learn and hand-computed values (incl. tie handling)."""
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval import metrics as M  # noqa: E402


@pytest.mark.parametrize("seed,ties", [(0, False), (1, True), (2, True), (3, False)])
def test_ap_and_roc_match_sklearn(seed, ties):
    rng = np.random.default_rng(seed)
    n = 5000
    y = (rng.random(n) < 0.02).astype(int)
    s = rng.normal(size=n) + 1.5 * y
    if ties:
        s = np.round(s, 1)
    assert M.average_precision(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-12)
    assert M.roc_auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_ap_hand_computed():
    y = np.array([1, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    assert M.average_precision(y, s) == pytest.approx((1 + 2 / 3) / 2)
    assert M.roc_auc(y, s) == pytest.approx(5 / 6)


def test_top_k_by_hand_no_ties():
    y = np.array([0, 1, 1, 0, 1, 0])
    s = np.array([0.5, 0.9, 0.4, 0.8, 0.1, 0.3])           # order: 1, 3, 0, 2, 5, 4
    assert M.top_k(y, s, 1) == (1.0, pytest.approx(1 / 3))
    assert M.top_k(y, s, 4) == (pytest.approx(2 / 4), pytest.approx(2 / 3))
    assert M.top_k(y, s, 100) == (pytest.approx(3 / 6), 1.0)


def test_top_k_ties_equal_expectation_over_orders():
    y = np.array([1, 0, 0, 1, 0])
    s = np.array([0.9, 0.5, 0.5, 0.5, 0.1])                # tie of 3 items (one positive) at 0.5
    for k in (1, 2, 3, 4):
        exp = np.mean([y[[0, *perm, 4]][:k].sum() / k for perm in permutations([1, 2, 3])])
        assert M.top_k(y, s, k)[0] == pytest.approx(exp)


def test_threshold_from_budget_with_ties():
    val = np.r_[np.full(10, 5.0), np.arange(90, dtype=float) / 100]     # 10 tied top scores over 2 days
    thr, frac = M.threshold_from_budget(val, n_val_days=2, alerts_per_day=2)   # 4 alerts wanted
    assert thr == 5.0 and frac == pytest.approx(0.4)
    assert M.alert_prob(val, thr, frac).sum() == pytest.approx(4)        # validation gets exactly the budget
    thr2, frac2 = M.threshold_from_budget(np.arange(100.0), 2, 5)        # no ties: 10 highest -> threshold 90, frac 1
    assert (thr2, frac2) == (90.0, 1.0)
    assert M.threshold_from_budget(val, 2, 0)[0] == float("inf")


def test_at_threshold_expected_counts():
    y = np.array([1, 1, 0, 0, 0, 1])
    s = np.array([9.0, 5.0, 5.0, 5.0, 1.0, 0.0])
    r = M.at_threshold(y, s, thr=5.0, frac=0.5, n_days=1)
    # alert prob: 1, .5, .5, .5, 0, 0 -> alerts 2.5, tp 1.5, fp 1.0
    assert r["alerts"] == pytest.approx(2.5) and r["tp"] == pytest.approx(1.5) and r["fp"] == pytest.approx(1.0)
    assert r["precision"] == pytest.approx(0.6) and r["recall"] == pytest.approx(0.5)
    assert r["f1"] == pytest.approx(2 * 0.6 * 0.5 / 1.1) and r["fpr"] == pytest.approx(1 / 3)


def test_detection_delay_timeline():
    first = {"A": 10, "B": 20, "C": 30}
    alerts = {"A": [(8, 1.0), (12, 1.0), (15, 1.0)], "B": [(20, 1.0)], "C": [(31, 0.0)]}
    r = M.detection_delay(first, alerts)
    assert r["delays"] == {"A": 2.0, "B": 0.0}                         # alert at hour 8 precedes the attack: ignored
    assert r["detected"] == 2 and r["never_detected"] == 1 and r["median_delay_h"] == 1.0
    r = M.detection_delay({"D": 0}, {"D": [(1, 0.5), (3, 1.0)]})        # P(first at 1) = .5, else at 3 -> E[delay] = 2
    assert r["p_detected"]["D"] == 1.0 and r["delays"]["D"] == pytest.approx(2.0)


def test_event_recall_with_unmatched_and_duplicates():
    # three events on the same edge-hour share its alert probability; the unmatchable one is MISSED even if "scored"
    p = np.array([1.0, 1.0, 1.0, 0.0, 0.5, 1.0])
    never = np.array([0, 0, 0, 0, 0, 1], bool)
    r = M.event_recall(p, never)
    assert r["detected"] == pytest.approx(3.5) and r["recall"] == pytest.approx(3.5 / 6)
    assert r["events_excl_unmatchable"] == 5 and r["recall_excl_unmatchable"] == pytest.approx(3.5 / 5)


def test_random_scores_ap_close_to_positive_rate():
    rng = np.random.default_rng(495)
    y = (rng.random(200_000) < 0.001).astype(int)
    ap = M.average_precision(y, rng.random(len(y)))
    assert abs(ap - y.mean()) < 3 * y.mean()
