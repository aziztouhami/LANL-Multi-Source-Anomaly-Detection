"""Step 7: verify data/labels against the raw red-team data and the windows; write label statistics per part.

Outputs: reports/prep/verify_labels.txt (PASS/FAIL), reports/prep/label_stats.csv

    python src/eval/verify_labels.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.prep_utils import CLEAN_READ_DIR, MAP_READ_DIR, REPORT_DIR, ROOT, SPLITS, check_split_hash, save_json  # noqa: E402
from src.data.window_core import load_npz  # noqa: E402
from src.eval import labels as L  # noqa: E402

from src.utils import paths as _P  # noqa: E402
WIN = _P.WINDOWS
STAT_PARTS = {"train": ["train"], "val": ["val"], "test": ["test_T1", "test_T2"], "test_T1": ["test_T1"],
              "test_T2": ["test_T2"], "quiet": ["quiet"]}


def checks() -> list[tuple[str, str, str]]:
    res = []
    meta = L.meta()
    check_split_hash(meta, "data/labels")
    ev, eh, hh = L.events(), L.edge_hour_labels(), L.host_hour_labels()
    raw = pl.read_parquet(sorted((CLEAN_READ_DIR / "redteam").rglob("part.parquet")))

    n_parquet = pl.scan_parquet(sorted((_P.PARQUET / "redteam").rglob("*.parquet"))).select(pl.len()).collect().item()
    n_distinct = raw.select("time", "userdom", "src_comp", "dst_comp").n_unique()
    ok = raw.height == n_parquet and ev.height == n_distinct and int(ev["n_raw_rows"].sum()) == raw.height \
        and ev.select("time", "userdom", "src_comp", "dst_comp").n_unique() == ev.height
    res.append(("dedup", "PASS" if ok else "FAIL",
                f"raw rows {raw.height} -> {ev.height} distinct events; sum(n_raw_rows) = {int(ev['n_raw_rows'].sum())}"))

    # in-graph events really sit on that edge, and the edge carries at least the matched auth events
    bad, n = [], 0
    feat = yaml.safe_load(_P.config("features.yaml").read_text(encoding="utf-8"))
    ne_col = [f["name"] for f in feat["auth_graph"]["edge_features"]["features"]].index("n_events")
    ig = ev.filter(pl.col("in_window_graph"))
    per_edge = ig.group_by("hour", "edge_idx", "src_comp", "dst_comp").agg(pl.col("n_matched_auth_events").sum())
    for h in per_edge["hour"].unique().sort().to_list():
        a = load_npz(WIN / "hours" / f"hour_{h:04d}.npz")
        hosts = a["host_comp_ids"]
        for r in per_edge.filter(pl.col("hour") == h).iter_rows(named=True):
            n += 1
            i = r["edge_idx"]
            s, t = int(hosts[a["edge_index"][0, i]]), int(hosts[a["edge_index"][1, i]])
            if (s, t) != (r["src_comp"], r["dst_comp"]) or a["edge_attr"][i, ne_col] < r["n_matched_auth_events"]:
                bad.append((h, i))
    consistent = (ev["in_window_graph"] == (ev["n_matched_auth_events"] > 0)).all()
    res.append(("edge_location", "PASS" if not bad and consistent else "FAIL",
                f"{ig.height} in-graph events on {n} edge-hours: edge_idx points to the event's (src,dst) and edge n_events >= "
                f"matched auth events; in_window_graph <=> exact auth match: {consistent}" + (f" | bad {bad[:5]}" if bad else "")))

    # unmatchable pairs: exactly the audit's 6 pairs / 14 raw rows, none in the graph
    comps = pl.read_parquet(MAP_READ_DIR / "computers.parquet").select("comp_id", "comp_name")
    nv = ev.filter(pl.col("pair_never_in_auth"))
    names = (nv.select("src_comp", "dst_comp").unique().join(comps.rename({"comp_id": "src_comp", "comp_name": "s"}), on="src_comp")
             .join(comps.rename({"comp_id": "dst_comp", "comp_name": "t"}), on="dst_comp"))
    audit = pl.read_csv(_P.AUDIT_REPORTS / "redteam_rows.csv").filter(pl.col("n_either_user_tol3600") == 0)
    rt_raw = pl.read_parquet(sorted((_P.PARQUET / "redteam").rglob("*.parquet"))).with_row_index("rt_idx")
    audit_pairs = set(map(tuple, rt_raw.join(audit.select("rt_idx"), on="rt_idx").select("src_comp", "dst_comp").unique().rows()))
    ok = set(map(tuple, names.select("s", "t").rows())) == audit_pairs \
        and int(nv["n_raw_rows"].sum()) == audit.height and not nv["in_window_graph"].any()
    res.append(("unmatchable", "PASS" if ok else "FAIL",
                f"{nv.height} events / {int(nv['n_raw_rows'].sum())} raw rows on {len(audit_pairs)} pairs never in auth "
                f"(same pairs as the Step-3 audit), none in the window graph"))

    # per-hour arrays
    idx = pl.read_parquet(WIN / "index.parquet")
    nmap = dict(zip(idx["hour"].to_list(), zip(idx["n_edges"].to_list(), idx["n_hosts"].to_list())))
    bad = []
    for h in L.labeled_hours():
        ne, nh = nmap[h]
        el, hl = L.hour_labels(h, ne, nh)
        exp_e = eh.filter((pl.col("hour") == h) & (pl.col("edge_idx") >= 0)).height
        exp_h = hh.filter((pl.col("hour") == h) & (pl.col("local_idx") >= 0)).height
        if len(el) != ne or len(hl) != nh or int(el.sum()) != exp_e or int((hl > 0).sum()) != exp_h:
            bad.append(h)
    res.append(("hour_arrays", "PASS" if not bad else "FAIL",
                f"{len(L.labeled_hours())} labeled hours: sum(edge_label) == positive edge-hours in graph, positive hosts match, "
                f"lengths == n_edges / n_hosts" + (f" | bad {bad}" if bad else "")))

    lo, hi = int(eh["hour"].min()), int(eh["hour"].max())
    lab_hours = set(L.labeled_hours())
    cov = json.loads((_P.AUDIT_REPORTS / "coverage.json").read_text(encoding="utf-8"))
    a_lo, a_hi = cov["redteam_first_hour"], cov["redteam_last_hour"]
    ok = lo >= a_lo and hi <= a_hi and all(a_lo <= h <= a_hi for h in lab_hours) and int(ev["hour"].min()) == a_lo \
        and int(ev["hour"].max()) == a_hi
    res.append(("hour_range", "PASS" if ok else "FAIL",
                f"positive labels only in hours {lo}-{hi} (audit red-team hours {a_lo}-{a_hi})"))

    ev_cfg = yaml.safe_load(_P.config("eval.yaml").read_text(encoding="utf-8"))
    ok = all(ev_cfg["periods"][k]["hours"] == [SPLITS["parts"][p]["start_hour"], SPLITS["parts"][p]["end_hour"]]
             for k, p in (("primary", "test_T1"), ("secondary", "test_T2"), ("quiet", "quiet")))
    res.append(("eval_config", "PASS" if ok else "FAIL", "configs/eval.yaml periods match configs/splits.yaml"))
    return res


def label_stats() -> pl.DataFrame:
    ev, eh, hh = L.events(), L.edge_hour_labels(), L.host_hour_labels()
    idx = pl.read_parquet(WIN / "index.parquet")
    rows = []
    for name, ps in STAT_PARTS.items():
        e, x, h = ev.filter(pl.col("part").is_in(ps)), eh.filter(pl.col("part").is_in(ps)), hh.filter(pl.col("part").is_in(ps))
        xg = x.filter(pl.col("edge_idx") >= 0)
        total_edges = int(idx.filter(pl.col("part").is_in(ps))["n_edges"].sum())
        pos = xg.height
        rows.append({"part": name, "hours": idx.filter(pl.col("part").is_in(ps)).height,
                     "distinct_events": e.height, "raw_rows": int(e["n_raw_rows"].sum()) if e.height else 0,
                     "events_in_window_graph": int(e["in_window_graph"].sum()) if e.height else 0,
                     "positive_edge_hours": x.height, "positive_edge_hours_in_graph": pos,
                     "positive_host_hours_src": int(h["is_rt_src"].sum()) if h.height else 0,
                     "positive_host_hours_dst": int(h["is_rt_dst"].sum()) if h.height else 0,
                     "hours_with_positive": x["hour"].n_unique(), "total_edges": total_edges,
                     "positive_rate": pos / total_edges if total_edges else 0.0,
                     "imbalance_1_per_N": round(total_edges / pos, 1) if pos else None,
                     "share_pos_edge_hours_pair_unseen_in_train": float((~x["pair_seen_in_train"]).mean()) if x.height else None,
                     "distinct_rt_src_hosts": e["src_comp"].n_unique(), "distinct_rt_dst_hosts": e["dst_comp"].n_unique()})
    return pl.DataFrame(rows)


def main() -> int:
    res = checks()
    st = label_stats()
    st.write_csv(REPORT_DIR / "label_stats.csv")
    lines = ["Label verification  (data/labels, EVALUATION ONLY)", "", f"{'check':<14} {'result':<6} detail", "-" * 120]
    lines += [f"{c:<14} {s:<6} {d}" for c, s, d in res]
    ok = all(s == "PASS" for _, s, _ in res)
    lines += ["", f"OVERALL={'PASS' if ok else 'FAIL'}"]
    text = "\n".join(lines)
    print(text)
    with pl.Config(tbl_cols=-1, tbl_width_chars=250):
        print(st)
    (REPORT_DIR / "verify_labels.txt").write_text(text + "\n", encoding="utf-8")
    save_json({"results": res}, REPORT_DIR / "verify_labels.json")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
