"""Unit tests for the step-6 window builder (src/data/window_core.py)."""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tests.conftest import HAVE_DATA, requires_data  # noqa: E402
from src.data.window_core import (Ctx, apply_delta, build_hour, empty_state, prepare_day, save_npz,  # noqa: E402
                                  stride_indices, stride_keep, load_npz)


@pytest.fixture(scope="module")
def ctx():
    if not HAVE_DATA:
        pytest.skip("requires data/ (build it with scripts/run_pipeline.py)")
    return Ctx.load(ROOT, ROOT / "data" / "vocab", ROOT / "data" / "mappings")


def frames(hour, auth_rows=(), proc_rows=(), flow_rows=(), dns_rows=()):
    a = pl.DataFrame([{"time": hour * 3600 + r[0], "hour": hour, "src_comp": r[1], "dst_comp": r[2], "src_userdom": 10,
                       "dst_userdom": 11, "src_user_cat": 1, "auth_type": 3, "logon_type": 4, "auth_orient": 3,
                       "outcome": 2, "is_self_loop": r[1] == r[2]} for r in auth_rows],
                     schema={"time": pl.Int32, "hour": pl.Int32, "src_comp": pl.Int32, "dst_comp": pl.Int32,
                             "src_userdom": pl.Int32, "dst_userdom": pl.Int32, "src_user_cat": pl.Int8, "auth_type": pl.Int8,
                             "logon_type": pl.Int8, "auth_orient": pl.Int8, "outcome": pl.Int8, "is_self_loop": pl.Boolean})
    p = pl.DataFrame([{"time": hour * 3600 + r[0], "hour": hour, "comp": r[1], "userdom": 10, "user_cat": 1,
                       "proc_id": r[2], "start_end": 2} for r in proc_rows],
                     schema={"time": pl.Int32, "hour": pl.Int32, "comp": pl.Int32, "userdom": pl.Int32, "user_cat": pl.Int8,
                             "proc_id": pl.Int32, "start_end": pl.Int8})
    f = pl.DataFrame([{"time": hour * 3600 + r[0], "hour": hour, "duration": 1, "src_comp": r[1], "dst_comp": r[2],
                       "dst_port_id": 0, "protocol": 4, "packets": 3, "bytes": 100} for r in flow_rows],
                     schema={"time": pl.Int32, "hour": pl.Int32, "duration": pl.Int32, "src_comp": pl.Int32, "dst_comp": pl.Int32,
                             "dst_port_id": pl.Int32, "protocol": pl.Int8, "packets": pl.Int64, "bytes": pl.Int64})
    d = pl.DataFrame([{"time": hour * 3600 + r[0], "hour": hour, "src_comp": r[1], "resolved_comp": r[2]} for r in dns_rows],
                     schema={"time": pl.Int32, "hour": pl.Int32, "src_comp": pl.Int32, "resolved_comp": pl.Int32})
    return {"auth": a, "proc": p, "flows": f, "dns": d}


def col(ctx, block, name):
    return ctx.spec.names(block).index(name)


def run_hours(ctx, hour_frames):
    state = empty_state(ctx.n_comps)
    out = []
    for h, fr in hour_frames:
        while state["next_hour"] < h:                      # empty hours in between
            _, dl = build_hour(prepare_day(frames(state["next_hour"]), ctx), state["next_hour"], state, ctx)
            state = apply_delta(state, dl)
        arr, dl = build_hour(prepare_day(fr, ctx), h, state, ctx)
        state = apply_delta(state, dl)
        out.append(arr)
    return out


def test_edge_prior_hours_causal(ctx):
    # edge 1->2 first appears at hour 5 (twice), again at hour 7; hour 6 has another edge only
    a5, a6, a7 = run_hours(ctx, [(5, frames(5, [(10, 1, 2), (20, 1, 2)])), (6, frames(6, [(1, 3, 4)])),
                                 (7, frames(7, [(5, 1, 2), (6, 3, 4)]))])
    ep = col(ctx, "edge", "edge_prior_hours")
    assert a5["edge_attr"][0, ep] == 0                       # first appearance: 0
    assert a5["edge_attr"][0, col(ctx, "edge", "n_events")] == 2
    assert a7["edge_attr"][:, ep].tolist() == [1, 1]         # 1->2 seen once before (h5); 3->4 once (h6)
    npri = col(ctx, "node", "node_prior_hours")
    hosts7 = a7["host_comp_ids"].tolist()
    assert a7["node_x"][hosts7.index(1), npri] == 1 and a7["node_x"][hosts7.index(3), npri] == 1


def test_state_refuses_out_of_order(ctx):
    state = empty_state(ctx.n_comps)
    with pytest.raises(RuntimeError):
        build_hour(prepare_day(frames(3), ctx), 3, state, ctx)


def test_self_loops_are_node_features_not_edges(ctx):
    (a,) = run_hours(ctx, [(0, frames(0, [(1, 5, 5), (2, 5, 5), (3, 5, 6)]))])
    assert a["edge_index"].shape[1] == 1
    i5 = a["host_comp_ids"].tolist().index(5)
    assert a["node_x"][i5, col(ctx, "node", "n_selfloop")] == 2
    assert a["edge_attr"][:, 0].sum() + a["node_x"][:, col(ctx, "node", "n_selfloop")].sum() == 3


@pytest.mark.parametrize("n,L", [(1, 128), (128, 128), (129, 128), (1000, 128), (33, 32), (5000, 32)])
def test_stride(n, L):
    idx = stride_indices(n, L)
    assert len(idx) == min(n, L) and idx[0] == 0 and idx[-1] == n - 1
    assert np.all(np.diff(idx) > 0)
    keep = pl.DataFrame({"r": np.arange(n, dtype=np.int64)}).select(
        stride_keep(pl.col("r"), pl.lit(n, pl.Int64), L).alias("k"))["k"].to_numpy()
    assert np.array_equal(np.nonzero(keep)[0], idx)


def test_proc_truncation_and_conservation(ctx):
    rows = [(i % 3600, 7, 1000 + (i % 3)) for i in range(300)]
    (a,) = run_hours(ctx, [(0, frames(0, proc_rows=rows, flow_rows=[(61, 7, 8), (62, 7, 8)], dns_rows=[(5, 7, 9)]))])
    assert a["proc_offsets"].tolist() == [0, 128]
    assert a["proc_scalars"][0, col(ctx, "proc_scalars", "n_events")] == 300
    assert a["proc_scalars"][0, col(ctx, "proc_scalars", "was_truncated")] == 1
    fx = a["flow_minute_x"]
    assert fx[:, col(ctx, "flows_bin", "out_n_flows")].sum() == 2 == fx[:, col(ctx, "flows_bin", "in_n_flows")].sum()
    assert a["flow_minute"].tolist() == [1, 1]                # minute 1 for host 7 (out) and host 8 (in)
    assert a["host_masks"].sum(axis=0).tolist() == [0, 1, 2, 1]


def test_save_npz_deterministic(tmp_path, ctx):
    (a,) = run_hours(ctx, [(0, frames(0, [(1, 1, 2)]))])
    h1 = save_npz(tmp_path / "a.npz", a)
    h2 = save_npz(tmp_path / "b.npz", a)
    assert h1 == h2
    back = load_npz(tmp_path / "a.npz")
    assert set(back) == set(a) and all(np.array_equal(back[k], a[k]) for k in a)


# ----------------------------------------------------------------------- normalisation
@requires_data
def test_apply_norm_on_train_gives_zero_mean_unit_std():
    """fit_norm.py re-applies apply_norm to all train windows (flows densified) and records the achieved stats."""
    import json
    st = json.loads((ROOT / "data" / "vocab" / "norm_stats.json").read_text())
    for b, v in st["achieved_on_train_after_apply_norm"].items():
        assert v["max_abs_mean_nonconst"] < 1e-3, b
        assert v["max_abs_std_minus_1_nonconst"] < 1e-3, b


def test_apply_norm_math(tmp_path):
    from src.data.normalize import Normalizer, densify_flows
    st = {"split_hash": "x", "blocks": {"edge_attr": {"log1p": [True, False], "mean": [1.0, 2.0], "std": [2.0, 0.5]}}}
    p = tmp_path / "n.json"
    p.write_text(json.dumps(st))
    n = Normalizer(p, check_hash=False)
    x = np.array([[np.e - 1, 3.0]], np.float32)
    assert np.allclose(n("edge_attr", x), [[0.0, 2.0]])
    d = densify_flows(np.array([0, 1]), np.array([5, 59], np.int8), np.ones((2, 3), np.float32), 2)
    assert d.shape == (2, 60, 3) and d.sum() == 6 and d[1, 59, 0] == 1


def test_leakage_guard_on_window_selection():
    from src.data.fit_norm import train_files
    from src.data.prep_utils import LeakageError
    idx = pl.DataFrame({"hour": list(range(193)), "part": ["train"] * 193})   # hour 192 mislabelled as train
    with pytest.raises(LeakageError):
        train_files(idx)
