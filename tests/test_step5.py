"""Tests for step 5: leakage guard, vocabulary/bucket logic, feature spec dimensions."""
import json
import sys
from pathlib import Path

import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import fit_vocab as FV  # noqa: E402
from src.data.feature_spec import FeatureSpec  # noqa: E402
from tests.conftest import requires_data  # noqa: E402
from src.data.prep_utils import TRAIN_END, LeakageError, assert_train, check_split_hash, split_hash  # noqa: E402


# ----------------------------------------------------------------------- leakage
def test_assert_train_accepts_train_rows():
    df = pl.DataFrame({"hour": [0, 100, TRAIN_END - 1], "proc_id": [1, 2, 3]})
    assert assert_train(df) is df


@pytest.mark.parametrize("fn,cols", [
    (lambda d: FV.count_values(d, "proc_id"), {"proc_id": [1, 2]}),
    (FV.auth_activity, {"src_comp": [1, 2], "dst_comp": [2, 2], "is_self_loop": [False, True]}),
    (lambda d: FV.role_activity(d, "comp", "proc"), {"comp": [1, 2]}),
    (FV.edge_counts, {"src_comp": [1, 2], "dst_comp": [2, 3], "is_self_loop": [False, False]}),
])
def test_val_row_raises(fn, cols):
    ok = pl.DataFrame({"hour": [0, 1], **cols})
    fn(ok)                                                     # train rows: fine
    bad = pl.DataFrame({"hour": [0, TRAIN_END], **cols})        # first val hour (192) sneaks in
    with pytest.raises(LeakageError):
        fn(bad)


def test_missing_hour_column_raises():
    with pytest.raises(LeakageError):
        assert_train(pl.DataFrame({"proc_id": [1]}))


def test_split_hash_check():
    check_split_hash({"split_hash": split_hash()})
    with pytest.raises(LeakageError):
        check_split_hash({"split_hash": "deadbeef"})


def test_split_hash_ignores_line_endings_but_not_content(tmp_path, monkeypatch):
    from src.data import prep_utils as PU
    lf = PU.SPLITS_PATH.read_bytes().replace(b"\r\n", b"\n")
    hashes = []
    for content in (lf, lf.replace(b"\n", b"\r\n"), lf.replace(b"192", b"193", 1)):
        path = tmp_path / "splits.yaml"
        path.write_bytes(content)
        monkeypatch.setattr(PU, "SPLITS_PATH", path)
        hashes.append(PU.split_hash())
    assert hashes[0] == hashes[1] != hashes[2]


# ----------------------------------------------------------------------- vocab choice
def test_choose_vocab_coverage_mincount_ties():
    # ids 10,11 tie (count 50): tie broken by smaller id first
    c = pl.DataFrame({"pid": [11, 10, 12, 13, 14], "n": [50, 50, 4, 3, 893]})
    v, info = FV.choose_vocab(c, "pid", coverage=0.999, min_count=5, max_size=10)  # 993/1000 max reachable
    assert v["pid"].to_list() == [14, 10, 11]                  # 12/13 below min count
    assert v["token_idx"].to_list() == [4, 5, 6]               # real tokens start at 4
    assert info["K"] == 3 and info["below_min_count"] == 2 and not info["coverage_target_reached"]


def test_choose_vocab_smallest_k_and_cap():
    c = pl.DataFrame({"pid": [1, 2, 3, 4], "n": [900, 60, 30, 10]})
    v, info = FV.choose_vocab(c, "pid", coverage=0.95, min_count=1, max_size=10)
    assert info["K"] == 2                                      # 900+60 = 96% >= 95%
    v, info = FV.choose_vocab(c, "pid", coverage=0.999, min_count=1, max_size=2)
    assert info["K"] == 2 and info["capped"]


# ----------------------------------------------------------------------- port buckets
def test_port_buckets():
    ports = pl.DataFrame({"port_id": [0, 1, 2, 3, 4, 5], "port": ["445", "80", "N1", "1500", "60000", "21"],
                          "port_is_anon": [False, False, True, False, False, False], "port_num": [445, 80, -1, 1500, 60000, 21]})
    counts = pl.DataFrame({"dst_port_id": [0, 1, 2, 3, 5], "n": [500, 300, 196, 2, 2]})
    buckets, m = FV.fit_port_buckets(counts, ports)
    names = [b["bucket"] for b in buckets]
    assert names[:2] == ["PORT_445", "PORT_80"] and names[-4:] == ["WELLKNOWN_OTHER", "REGISTERED_OTHER", "DYNAMIC_OTHER", "ANON"]
    got = dict(zip(m["port"], m["bucket"]))
    assert got == {"445": "PORT_445", "80": "PORT_80", "N1": "ANON", "1500": "REGISTERED_OTHER",
                   "60000": "DYNAMIC_OTHER", "21": "WELLKNOWN_OTHER"}
    assert m.height == ports.height
    assert abs(sum(b["train_share_dst"] for b in buckets) - 1.0) < 1e-9


# ----------------------------------------------------------------------- feature spec
@requires_data
def test_feature_spec_dims_match_yaml_and_enums():
    fs = FeatureSpec(ROOT / "configs" / "features.yaml")
    enums = json.loads((ROOT / "data" / "mappings" / "enums.json").read_text())
    nb = json.loads((ROOT / "data" / "vocab" / "port_buckets.json").read_text())["n_buckets"]
    assert fs.dim("edge") == 5 + len(enums["auth_type"]) + len(enums["logon_type"]) + len(enums["auth_orient"]) \
        + len(enums["user_category"]) + 3
    assert fs.dim("node") == 1 + len(enums["auth_orient"]) + len(enums["logon_type"]) + 8
    assert fs.dim("flows_bin") == 14 + nb
    assert fs.dims()["proc_seq_positions"] == 129 and fs.dims()["dns_seq_positions"] == 33
    assert fs.dim("masks") == 8 and fs.dim("time") == 3
    assert fs.split_hash == split_hash()
