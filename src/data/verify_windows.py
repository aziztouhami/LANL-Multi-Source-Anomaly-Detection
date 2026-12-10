"""Step 6 verification of data/windows (PASS/FAIL table -> reports/prep/verify_windows.txt).

 a) conservation (every hour): edge n_events + node n_selfloop == auth events; proc n_events == proc events;
    dns n_lookups == dns events; flows out n_flows == flows events == in n_flows (event counts from data/clean)
 b) structure (every hour): shapes/dtypes vs FeatureSpec, monotonic offsets, local indices < n_hosts, no NaN/inf,
    host_masks consistent with the blocks, hosts sorted, edges sorted by (src, dst), no self-loop edges
 c) independent reference: src/data/reference_window.py (pandas) recomputes 12 sampled hours; every array must match
 d) causality: days 0..D rebuilt from scratch into a separate folder -> prior-hour features identical to the full build
 e) determinism: one day rebuilt (from the saved state of the previous day) -> identical file hashes

    python src/data/verify_windows.py [--skip-reference] [--causal-days 2] [--det-day 10]
"""
from __future__ import annotations

import argparse
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.prep_utils import CLEAN_READ_DIR, MAP_READ_DIR, REPORT_DIR, ROOT, VOCAB_READ_DIR, save_json  # noqa: E402
from src.data.window_core import Ctx, load_npz  # noqa: E402

from src.utils import paths as _P  # noqa: E402
WIN = _P.WINDOWS
SEED = 495
DTYPES = {"meta": np.int64, "time_features": np.float32, "source_available": np.bool_, "host_comp_ids": np.int32,
          "node_x": np.float32, "host_masks": np.bool_, "edge_index": np.int32, "edge_attr": np.float32,
          "proc_host": np.int32, "proc_offsets": np.int64, "proc_tokens": np.int16, "proc_start_end": np.int16,
          "proc_user_cat": np.int16, "proc_scalars": np.float32, "dns_host": np.int32, "dns_offsets": np.int64,
          "dns_tokens": np.int16, "dns_scalars": np.float32, "flow_host": np.int32, "flow_minute_host": np.int32,
          "flow_minute": np.int8, "flow_minute_x": np.float32, "flow_scalars": np.float32}


def clean_hourly_counts(days: list[int]) -> dict[str, np.ndarray]:
    out = {}
    for s in ("auth", "proc", "flows", "dns"):
        arr = np.zeros((max(days) + 1) * 24, np.int64)
        for d in days:
            p = CLEAN_READ_DIR / s / f"day={d:02d}" / "part.parquet"
            if p.exists():
                c = pl.scan_parquet(str(p)).group_by("hour").agg(pl.len()).collect()
                arr[c["hour"].to_numpy()] = c["len"].to_numpy()
        out[s] = arr
    return out


def check_structure(a: dict, ctx: Ctx) -> list[str]:
    S, err = ctx.spec, []
    for k, dt in DTYPES.items():
        if k not in a:
            err.append(f"missing {k}")
        elif a[k].dtype != dt:
            err.append(f"{k} dtype {a[k].dtype} != {np.dtype(dt)}")
    if err:
        return err
    nh = len(a["host_comp_ids"])
    shp = {"node_x": (nh, S.dim("node")), "host_masks": (nh, 4), "time_features": (S.dim("time"),), "source_available": (4,)}
    for k, s in shp.items():
        if a[k].shape != s:
            err.append(f"{k} shape {a[k].shape} != {s}")
    ne = a["edge_index"].shape[1]
    if a["edge_index"].shape[0] != 2 or a["edge_attr"].shape != (ne, S.dim("edge")):
        err.append("edge shapes")
    for kind, dim in (("proc", S.dim("proc_scalars")), ("dns", S.dim("dns_scalars"))):
        n, off = len(a[f"{kind}_host"]), a[f"{kind}_offsets"]
        if a[f"{kind}_scalars"].shape != (n, dim) or len(off) != n + 1 or off[0] != 0 or np.any(np.diff(off) <= 0) \
                or off[-1] != len(a[f"{kind}_tokens"]):
            err.append(f"{kind} ragged structure")
        L = S.raw[kind]["sequence"]["length"]
        if n and np.diff(off).max() > L:
            err.append(f"{kind} sequence longer than {L}")
    if not (len(a["proc_start_end"]) == len(a["proc_user_cat"]) == len(a["proc_tokens"])):
        err.append("proc channel lengths differ")
    nf, m = len(a["flow_host"]), len(a["flow_minute"])
    if a["flow_minute_x"].shape != (m, S.dim("flows_bin")) or a["flow_scalars"].shape != (nf, S.dim("flows_scalars")) \
            or len(a["flow_minute_host"]) != m:
        err.append("flow shapes")
    if m and (a["flow_minute"].min() < 0 or a["flow_minute"].max() > 59 or a["flow_minute_host"].max() >= nf):
        err.append("flow minute/index range")
    for k in ("edge_index", "proc_host", "dns_host", "flow_host"):
        if a[k].size and (a[k].min() < 0 or a[k].max() >= nh):
            err.append(f"{k} local index out of range")
    for k in ("proc_host", "dns_host", "flow_host"):
        if np.any(np.diff(a[k]) <= 0):
            err.append(f"{k} not strictly increasing")
    if np.any(np.diff(a["host_comp_ids"]) <= 0):
        err.append("hosts not sorted/unique")
    if ne:
        key = a["host_comp_ids"][a["edge_index"][0]].astype(np.int64) * (1 << 20) + a["host_comp_ids"][a["edge_index"][1]]
        if np.any(np.diff(key) <= 0):
            err.append("edges not sorted by (src, dst)")
        if np.any(a["edge_index"][0] == a["edge_index"][1]):
            err.append("self-loop edge present")
    for k in ("node_x", "edge_attr", "proc_scalars", "dns_scalars", "flow_minute_x", "flow_scalars"):
        if a[k].size and not np.all(np.isfinite(a[k])):
            err.append(f"{k} has NaN/inf")
    hm = a["host_masks"]
    for j, k in ((1, "proc_host"), (2, "flow_host"), (3, "dns_host")):
        if set(np.nonzero(hm[:, j])[0]) != set(a[k].tolist()):
            err.append(f"host_masks[{j}] inconsistent with {k}")
    auth_hosts = set(a["edge_index"].ravel().tolist()) | set(np.nonzero(a["node_x"][:, S.names("node").index("n_selfloop")])[0].tolist())
    if set(np.nonzero(hm[:, 0])[0]) != auth_hosts:
        err.append("host_has_auth inconsistent with auth blocks")
    return err


def conservation(a: dict, ctx: Ctx, ev: dict[str, int]) -> list[str]:
    S, err = ctx.spec, []
    e = a["edge_attr"][:, S.names("edge").index("n_events")].sum() + a["node_x"][:, S.names("node").index("n_selfloop")].sum()
    if int(e) != ev["auth"]:
        err.append(f"auth {int(e)} != {ev['auth']}")
    pe = a["proc_scalars"][:, S.names("proc_scalars").index("n_events")].sum()
    if int(pe) != ev["proc"]:
        err.append(f"proc {int(pe)} != {ev['proc']}")
    de = a["dns_scalars"][:, S.names("dns_scalars").index("n_lookups")].sum()
    if int(de) != ev["dns"]:
        err.append(f"dns {int(de)} != {ev['dns']}")
    fb = S.names("flows_bin")
    fo, fi = a["flow_minute_x"][:, fb.index("out_n_flows")].sum(), a["flow_minute_x"][:, fb.index("in_n_flows")].sum()
    if not (int(fo) == ev["flows"] == int(fi)):
        err.append(f"flows out {int(fo)} / in {int(fi)} != {ev['flows']}")
    return err


def compare(a: dict, b: dict, tol: float = 1e-6) -> list[str]:
    err = []
    if set(a) != set(b):
        err.append(f"keys differ: {set(a) ^ set(b)}")
    for k in sorted(set(a) & set(b)):
        x, y = a[k], b[k]
        if x.shape != y.shape:
            err.append(f"{k}: shape {x.shape} vs {y.shape}")
        elif x.dtype.kind == "f":
            if x.size and not np.allclose(x, y.astype(x.dtype), rtol=tol, atol=tol):
                i = np.argwhere(~np.isclose(x, y, rtol=tol, atol=tol))[0]
                err.append(f"{k}: differs at {tuple(i)}: {x[tuple(i)]} vs {y[tuple(i)]}")
        elif not np.array_equal(x, y.astype(x.dtype)):
            err.append(f"{k}: values differ")
    return err


def sample_hours(index: pl.DataFrame) -> list[int]:
    rng = np.random.default_rng(SEED)
    avail = set(index["hour"].to_list())
    hours = {h for h in (0, 23, 24, 192) if h in avail}       # hour 0, last hour of day 0, day boundary, first val hour
    for part in ("train", "val", "test_T1", "test_T2", "quiet"):
        hs = index.filter(pl.col("part") == part)["hour"].to_numpy()
        if len(hs):
            hours.add(int(rng.choice(hs)))
    allh = index["hour"].to_numpy()
    while len(hours) < min(12, len(allh)):
        hours.add(int(rng.choice(allh)))
    return sorted(hours)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-reference", action="store_true")
    ap.add_argument("--causal-days", type=int, default=2, help="rebuild days 0..D from scratch")
    ap.add_argument("--det-day", type=int, default=10)
    args = ap.parse_args()
    t0 = time.time()
    ctx = Ctx.load(ROOT, VOCAB_READ_DIR, MAP_READ_DIR)
    index = pl.read_parquet(WIN / "index.parquet")
    days = sorted(index["day"].unique().to_list())
    res, details = [], {}

    # a) + b)
    ev = clean_hourly_counts(days)
    cons_bad, struct_bad = {}, {}
    for h in index["hour"].to_list():
        a = load_npz(WIN / "hours" / f"hour_{h:04d}.npz")
        e = conservation(a, ctx, {s: int(ev[s][h]) for s in ev})
        if e:
            cons_bad[h] = e
        e = check_structure(a, ctx)
        if e:
            struct_bad[h] = e
    nh = index.height
    res.append(("a_conservation", "PASS" if not cons_bad else "FAIL",
                f"{nh} hours: edge n_events + node n_selfloop == auth; proc n_events; dns n_lookups; flows out == events == in"
                + (f" | bad hours {list(cons_bad)[:5]}: {list(cons_bad.values())[:2]}" if cons_bad else "")))
    res.append(("b_structure", "PASS" if not struct_bad else "FAIL",
                f"{nh} hours: dtypes/shapes vs spec, offsets, local idx < n_hosts, sorted, finite, masks consistent"
                + (f" | bad hours {list(struct_bad)[:5]}: {list(struct_bad.values())[:2]}" if struct_bad else "")))
    print(res[-2:], f"{time.time() - t0:.0f}s", flush=True)

    # c) reference
    if not args.skip_reference:
        from src.data.reference_window import Reference
        ref = Reference(ROOT, CLEAN_READ_DIR, VOCAB_READ_DIR, MAP_READ_DIR)
        hrs = sample_hours(index)
        bad = {}
        for h in hrs:
            t1 = time.time()
            e = compare(load_npz(WIN / "hours" / f"hour_{h:04d}.npz"), ref.build(h))
            print(f"  reference hour {h}: {'OK' if not e else e[:3]} ({time.time() - t1:.0f}s)", flush=True)
            if e:
                bad[h] = e
        parts = index.filter(pl.col("hour").is_in(hrs))["part"].unique().sort().to_list()
        res.append(("c_reference", "PASS" if not bad else "FAIL",
                    f"{len(hrs)} hours {hrs} (parts {parts}) recomputed by pandas reference: all arrays identical (floats 1e-6)"
                    + (f" | {bad}" if bad else "")))
        details["reference_hours"] = hrs

    # d) causality
    from src.data import build_windows as BW
    D = min(args.causal_days, days[-1])
    cdir = _P.DATA / f"windows_causality_check{_P.S}"
    shutil.rmtree(cdir, ignore_errors=True)
    (cdir / "days").mkdir(parents=True)
    log = BW.make_logger("verify_windows_rebuild")
    state = BW.empty_state(ctx.n_comps)
    for d in range(0, D + 1):
        state, _, _ = BW.build_day(d, state, ctx, cdir, log)
    ep, npri = ctx.spec.names("edge").index("edge_prior_hours"), ctx.spec.names("node").index("node_prior_hours")
    diff, same_hash = [], 0
    for h in range(0, (D + 1) * 24):
        a, b = load_npz(WIN / "hours" / f"hour_{h:04d}.npz"), load_npz(cdir / "hours" / f"hour_{h:04d}.npz")
        if not (np.array_equal(a["edge_attr"][:, ep], b["edge_attr"][:, ep]) and np.array_equal(a["node_x"][:, npri], b["node_x"][:, npri])):
            diff.append(h)
        same_hash += (WIN / "hours" / f"hour_{h:04d}.npz").read_bytes() == (cdir / "hours" / f"hour_{h:04d}.npz").read_bytes()
    with open(WIN / "state" / f"after_day_{D:02d}.pkl", "rb") as fh:
        s_full = pickle.load(fh)
    state_ok = s_full["edges"].equals(state["edges"].sort("key")) and np.array_equal(s_full["nodes"], state["nodes"])
    res.append(("d_causality", "PASS" if not diff and state_ok else "FAIL",
                f"days 0-{D} rebuilt from scratch: edge/node prior hours identical in {(D + 1) * 24 - len(diff)}/{(D + 1) * 24} hours, "
                f"{same_hash} files byte-identical, saved state after day {D} identical={state_ok}"))
    shutil.rmtree(cdir, ignore_errors=True)

    # e) determinism (resume from saved state)
    dd = args.det_day if args.det_day in days else days[-1]
    if dd in days:
        ddir = _P.DATA / f"windows_determinism_check{_P.S}"
        shutil.rmtree(ddir, ignore_errors=True)
        (ddir / "days").mkdir(parents=True)
        st = BW.load_state(WIN, dd, ctx.n_comps) if dd > 0 else BW.empty_state(ctx.n_comps)
        _, rows, _ = BW.build_day(dd, st, ctx, ddir, log)
        ref_hash = dict(zip(index["hour"].to_list(), index["sha256"].to_list()))
        same = sum(r["sha256"] == ref_hash[r["hour"]] for r in rows)
        disk = sum(hashlib_file(ddir / "hours" / f"hour_{r['hour']:04d}.npz") == ref_hash[r["hour"]] for r in rows)
        res.append(("e_determinism", "PASS" if same == len(rows) == disk else "FAIL",
                    f"day {dd} rebuilt from saved state after day {dd - 1}: {same}/{len(rows)} file hashes identical"))
        shutil.rmtree(ddir, ignore_errors=True)

    lines = [f"Window verification  (windows={_P.rel(WIN)}, {nh} hours, days {days[0]}-{days[-1]}, seed={SEED})", "",
             f"{'check':<16} {'result':<6} detail", "-" * 120]
    lines += [f"{c:<16} {s:<6} {d}" for c, s, d in res]
    ok = all(s == "PASS" for _, s, _ in res)
    lines += ["", f"OVERALL={'PASS' if ok else 'FAIL'}   (elapsed {time.time() - t0:.0f}s)"]
    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "verify_windows.txt").write_text(text + "\n", encoding="utf-8")
    save_json({"results": res, **details, "elapsed_sec": round(time.time() - t0, 1)}, REPORT_DIR / "verify_windows.json")
    return 0 if ok else 1


def hashlib_file(p: Path) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


if __name__ == "__main__":
    sys.exit(main())
