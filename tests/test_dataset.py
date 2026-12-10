"""Tests for src/data/dataset.py: causality, reindexing, negative sampling, score-mode alignment, picklability."""
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import (KEY_MULT, EdgeHistory, HourLoader, NegativeSampler, TemporalEdgeDataset,  # noqa: E402
                              collate_list, collate_single)
from src.data.window_core import load_npz, save_npz  # noqa: E402
from tests.conftest import requires_data  # noqa: E402

pytestmark = requires_data

WIN = ROOT / "data" / "windows"
T = 30            # target hour used in the mutation tests (train split: index T - 24)
W = 2


def make_copy(tmp: Path, hours) -> Path:
    (tmp / "hours").mkdir(parents=True)
    for h in hours:
        shutil.copy(WIN / "hours" / f"hour_{h:04d}.npz", tmp / "hours" / f"hour_{h:04d}.npz")
    shutil.copy(WIN / "edge_first_seen.parquet", tmp / "edge_first_seen.parquet")
    return tmp


def inputs(sample):
    return [h.tensors() for h in sample["context"]]


def same_inputs(a, b):
    return all(set(x) == set(y) and all(torch.equal(x[k], y[k]) for k in x) for x, y in zip(inputs(a), inputs(b)))


def get(ds, t):
    return ds[ds.targets.index(t)]


# ----------------------------------------------------------------------- causality
def test_context_strictly_before_target():
    ds = TemporalEdgeDataset("train", mode="score", window=24)
    for t in ds.targets:
        ch = ds.context_hours(t)
        assert ch == list(range(max(0, t - 24), t)) and all(h < t for h in ch)
    s = TemporalEdgeDataset("train", mode="score", window=3)[0]
    assert s["context_hours"] == [21, 22, 23] and s["t"] == 24 and s["context_len"] == 3
    assert all(h.hour < s["t"] for h in s["context"])


def test_mutating_target_hour_features_does_not_change_inputs(tmp_path):
    a_dir = make_copy(tmp_path / "a", range(T - W, T + 1))
    b_dir = make_copy(tmp_path / "b", range(T - W, T + 1))
    z = load_npz(b_dir / "hours" / f"hour_{T:04d}.npz")
    for k in ("edge_attr", "node_x", "proc_scalars", "flow_minute_x", "dns_scalars", "flow_scalars"):
        z[k] = z[k] * 0 + 12345.0
    z["proc_tokens"] = z["proc_tokens"] * 0 + 7
    save_npz(b_dir / "hours" / f"hour_{T:04d}.npz", z)
    for mode in ("train", "score"):
        sa = get(TemporalEdgeDataset("train", mode=mode, window=W, windows_dir=a_dir), T)
        sb = get(TemporalEdgeDataset("train", mode=mode, window=W, windows_dir=b_dir), T)
        assert same_inputs(sa, sb)
        assert all(torch.equal(sa["target"][k], sb["target"][k]) for k in sa["target"] if isinstance(sa["target"][k], torch.Tensor))


def test_mutating_target_edges_changes_only_targets(tmp_path):
    a_dir = make_copy(tmp_path / "a", range(T - W, T + 1))
    b_dir = make_copy(tmp_path / "b", range(T - W, T + 1))
    z = load_npz(b_dir / "hours" / f"hour_{T:04d}.npz")
    z["edge_index"], z["edge_attr"] = z["edge_index"][:, :100], z["edge_attr"][:100]
    save_npz(b_dir / "hours" / f"hour_{T:04d}.npz", z)
    sa = get(TemporalEdgeDataset("train", mode="score", window=W, windows_dir=a_dir), T)
    sb = get(TemporalEdgeDataset("train", mode="score", window=W, windows_dir=b_dir), T)
    assert same_inputs(sa, sb)
    assert sb["target"]["n_edges"] == 100 < sa["target"]["n_edges"]


# ----------------------------------------------------------------------- reindexing
@pytest.mark.parametrize("h", [0, 200, 400])
def test_reindexing_maps_back_to_raw(h):
    L = HourLoader(cache_size=0)
    hd, raw = L.load_hour(h), load_npz(WIN / "hours" / f"hour_{h:04d}.npz")
    rh, hh = raw["host_comp_ids"], hd.host_comp_ids.numpy()
    assert np.array_equal(hh[hd.edge_index.numpy()], rh[raw["edge_index"]])
    for blk, raw_key in (("proc_host_idx", "proc_host"), ("dns_host_idx", "dns_host"), ("flow_host_idx", "flow_host")):
        assert np.array_equal(hh[getattr(hd, blk).numpy()], rh[raw[raw_key]])
    assert hd.host_masks.any(dim=1).all()                     # hosts without any source are dropped
    assert hd.proc_tokens.shape[1] == 129 and (hd.proc_tokens[:, 0] == 2).all()
    assert (hd.proc_pad_mask == (hd.proc_tokens == 0)).all()


# ----------------------------------------------------------------------- negatives
def test_negative_sampler_properties():
    L, hist = HourLoader(cache_size=0), EdgeHistory()
    t = 100
    src, dst, _ = L.target_edges(t)
    pool = np.unique(np.concatenate([L.load_hour(t - 1).host_comp_ids.numpy(), src, dst]))
    s = NegativeSampler(hist, 5, 5, seed=7)
    a, b, c = s.sample(t, src, dst, pool, epoch=0), s.sample(t, src, dst, pool, epoch=0), s.sample(t, src, dst, pool, epoch=1)
    assert np.array_equal(a["src"], b["src"]) and np.array_equal(a["dst"], b["dst"])                 # deterministic
    assert not np.array_equal(a["dst"], c["dst"])                                                     # varies by epoch
    assert (a["src"] != a["dst"]).all()                                                               # no self-loops
    pos = set((src * KEY_MULT + dst).tolist())
    assert not (set((a["src"] * KEY_MULT + a["dst"]).tolist()) & pos)                                 # no collisions
    hk = a["src"][a["kind"] == 1] * KEY_MULT + a["dst"][a["kind"] == 1]
    first = dict(zip(hist.keys.tolist(), hist.first_hour.tolist()))
    assert all(first[k] < t for k in hk.tolist())                                                     # seen before t
    assert len(a["src"]) == 10 * len(src) - a["n_dropped"]


def test_dataset_is_picklable_without_cache():
    ds = TemporalEdgeDataset("train", mode="train", window=2)
    ds[0]
    assert len(ds.loader._cache) > 0
    blob = pickle.dumps(ds)
    assert len(pickle.loads(blob).loader._cache) == 0 and len(blob) < 20 * 2**20


def test_score_mode_order_and_collate():
    ds = TemporalEdgeDataset("test_T1", mode="score", window=1)
    s = ds[0]
    raw = load_npz(WIN / "hours" / f"hour_{s['t']:04d}.npz")
    h = raw["host_comp_ids"]
    assert np.array_equal(s["target"]["src_comp"].numpy(), h[raw["edge_index"][0]])
    assert np.array_equal(s["target"]["dst_comp"].numpy(), h[raw["edge_index"][1]])
    u = s["comp_union"]
    assert torch.equal(u[s["target"]["src_union"]], s["target"]["src_comp"])
    assert collate_single([s]) is s and collate_list([s, s]) == [s, s]


def test_max_target_positives_subsample():
    a = TemporalEdgeDataset("train", mode="train", window=1, max_target_positives=500)
    b = TemporalEdgeDataset("train", mode="train", window=1, max_target_positives=500)
    sa, sb = a[3], b[3]
    tg = sa["target"]
    assert tg["n_pos"] == 500 < tg["n_pos_total"]
    assert torch.equal(tg["src_comp"], sb["target"]["src_comp"]) and torch.equal(tg["dst_comp"], sb["target"]["dst_comp"])
    a.set_epoch(1)
    assert not torch.equal(a[3]["target"]["src_comp"][:500], tg["src_comp"][:500])        # varies by epoch
    src, dst, _ = a.loader.target_edges(sa["t"])
    every = set((src * KEY_MULT + dst).tolist())
    neg = tg["label"] == 0
    nk = (tg["src_comp"][neg] * KEY_MULT + tg["dst_comp"][neg]).tolist()
    assert not (set(nk) & every)                                    # negatives avoid ALL edges of hour t
    assert (tg["src_comp"][neg] != tg["dst_comp"][neg]).all()
    pk = set((tg["src_comp"][~neg] * KEY_MULT + tg["dst_comp"][~neg]).tolist())
    assert pk <= every and len(nk) == 10 * 500 - tg["n_dropped"]
