"""Pair history: counts of EARLIER hours only, for existing and never-seen pairs, and its way into the edge scorer."""
import copy

import numpy as np
import pytest
import torch

from src.data.dataset import PairHistory, TemporalEdgeDataset
from src.models.multi_source_model import MultiSourceModel
from src.utils import paths as P
from tests.conftest import requires_data
from tests.synthetic import SMALL_CONFIG, fake_sample


def write_hours(root, edges_per_hour):
    (root / "hours").mkdir(parents=True)
    hosts = np.array([3, 5, 9], np.int32)
    for h, edges in edges_per_hour.items():
        np.savez(root / "hours" / f"hour_{h:04d}.npz", host_comp_ids=hosts, edge_index=np.array(edges, np.int32).T)
    return root


def test_counts_only_earlier_hours(tmp_path):
    # local edges: (0, 1) is 3->5, (1, 0) is 5->3, (0, 2) is 3->9
    ph = PairHistory(write_hours(tmp_path, {0: [(0, 1)], 2: [(0, 1), (1, 0)], 4: [(0, 1), (0, 2)]}))
    src, dst = np.array([3, 5, 3, 9]), np.array([5, 3, 9, 5])
    count, since = ph.counts(4, src, dst)                            # hour 4 itself must not count
    assert count.tolist() == [2, 1, 0, 0] and since.tolist() == [2, 2, 5, 5]
    count, since = ph.counts(5, src, dst)
    assert count.tolist() == [3, 1, 1, 0] and since.tolist() == [1, 3, 1, 6]
    f = ph.features(4, src, dst)
    assert f.shape == (4, PairHistory.DIM) and f[:, 0].tolist() == [0, 0, 1, 1] and f.min() >= 0 and f.max() <= 1


def test_future_hours_do_not_change_features(tmp_path):
    past = {0: [(0, 1)], 2: [(0, 1), (1, 0)]}
    a = PairHistory(write_hours(tmp_path / "a", past))
    b = PairHistory(write_hours(tmp_path / "b", {**past, 3: [(0, 2), (1, 0)], 7: [(0, 1)]}))
    src, dst = np.array([3, 5, 3]), np.array([5, 3, 9])
    np.testing.assert_array_equal(a.features(3, src, dst), b.features(3, src, dst))


def test_scorer_uses_pair_features():
    cfg = copy.deepcopy(SMALL_CONFIG)
    cfg["edge_scorer"]["pair_dim"] = PairHistory.DIM
    torch.manual_seed(0)
    model = MultiSourceModel(cfg).eval()
    sample = fake_sample(t=5)
    with pytest.raises(ValueError, match="pair features"):
        model(sample)
    n = len(sample["target"]["src_union"])
    sample["target"]["pair_features"] = torch.zeros(n, PairHistory.DIM)
    a = model(sample)["logits"]
    sample["target"]["pair_features"] = torch.ones(n, PairHistory.DIM)
    assert not torch.allclose(a, model(sample)["logits"])


@requires_data
def test_matches_the_pipeline_counter_and_the_dataset_order():
    ph = PairHistory()
    for split, t in (("train", 24), ("val", 200), ("test_T1", 301), ("test_T2", 700)):
        ds = TemporalEdgeDataset(split, mode="score", window=1, pair_history=ph)
        target = ds[ds.targets.index(t)]["target"]
        src, dst = target["src_comp"].numpy(), target["dst_comp"].numpy()
        count, _ = ph.counts(t, src, dst)
        from src.data.feature_spec import FeatureSpec
        with np.load(P.WINDOWS / "hours" / f"hour_{t:04d}.npz") as z:
            expected = z["edge_attr"][:, FeatureSpec().names("edge").index("edge_prior_hours")]
        np.testing.assert_array_equal(count, expected)
        np.testing.assert_allclose(target["pair_features"].numpy(), ph.features(t, src, dst))
