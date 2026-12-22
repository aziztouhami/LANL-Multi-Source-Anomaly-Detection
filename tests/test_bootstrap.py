"""The fast average precision of the bootstrap must equal the reference on really resampled rows."""
import numpy as np
from sklearn.metrics import average_precision_score

from src.eval.bootstrap import WeightedAP, caught_at


def test_weighted_ap_matches_resampled_rows():
    rng = np.random.default_rng(0)
    hour = np.sort(rng.integers(0, 6, 400))
    scores = rng.integers(0, 40, 400).astype(float)          # many ties
    red = rng.random(400) < 0.05
    ap = WeightedAP(scores, red, hour, 6)
    for _ in range(20):
        w = rng.multinomial(6, np.full(6, 1 / 6))
        rows = np.repeat(np.arange(400), w[hour])
        assert abs(ap(w) - average_precision_score(red[rows], scores[rows])) < 1e-12


def test_caught_at_shares_ties():
    scores, red = np.array([3.0, 2, 2, 1]), np.array([False, True, False, True])
    assert caught_at(scores, red, 2) == 0.5
    assert caught_at(scores, red, 3) == 1.0
