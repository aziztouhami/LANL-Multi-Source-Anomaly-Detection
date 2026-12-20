"""Failure analysis: group counts, detections and the alert volume needed to reach half of the red-team edges."""
import numpy as np
import pytest

from src.eval.failure_analysis import group_rows


def test_group_rows_counts_and_ranks():
    scores = np.array([9, 8, 7, 6, 5, 4, 3, 2, 1, 0], np.float32)
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 1], np.int8)
    first = np.arange(10) < 5
    rows = group_rows(y, scores, (8.0, 1.0), days=2, named_groups=[("q", "first", first), ("q", "rest", ~first),
                                                                  ("q", "none", np.zeros(10, bool))])
    a, b, empty = rows
    assert (a["edges"], a["redteam"], b["edges"], b["redteam"]) == (5, 2, 5, 1)
    assert a["redteam_detected"] == pytest.approx(1) and b["redteam_detected"] == 0
    assert a["alerts_per_day"] == pytest.approx(1)                   # scores 9 and 8 alert, over two days
    assert a["alerts_per_day_to_reach_half"] == pytest.approx((1 + 4) / 2 / 2)
    assert b["alerts_per_day_to_reach_half"] == pytest.approx(5)     # the last edge needs all 10 alerts
    assert empty["edges"] == 0 and empty["alerts_per_day_to_reach_half"] is None
