"""Step 6: build one self-contained window file per hour -> data/windows/hours/hour_HHHH.npz (RAW features).

Day by day: load that day's clean auth/proc/flows/dns once, then build its 24 hours in strict order with the
causal running state (edge/node prior hours), which is updated only AFTER each hour is written and saved at the end
of every day (data/windows/state/after_day_DD.pkl) so the build can resume. Per-day outputs are written to a temp
folder and moved into place on success; a day marker (data/windows/days/day_DD.json) records the stats.

    python src/data/build_windows.py                  # days 0-36, resumes from the last finished day
    python src/data/build_windows.py --force          # rebuild everything from day 0
    python src/data/build_windows.py --days 0 2 --out data/windows_check   # rebuild a range into another folder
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
from src.data.prep_utils import (CLEAN_READ_DIR, DEBUG_DAYS, MAP_READ_DIR, ROOT, VOCAB_READ_DIR as VOCAB_DIR, check_split_hash,  # noqa: E402
                                 load_json, make_logger, save_json)
from src.data.window_core import SOURCES, Ctx, apply_delta, build_hour, empty_state, prepare_day, save_npz  # noqa: E402

LAST_DAY = 36
WIN_DIR = ROOT / ("data/windows" + ("_debug" if DEBUG_DAYS else ""))   # == paths.WINDOWS in an end-to-end debug run
COLS = {"auth": ["time", "hour", "src_comp", "dst_comp", "src_userdom", "dst_userdom", "src_user_cat", "auth_type",
                 "logon_type", "auth_orient", "outcome", "is_self_loop"],
        "proc": ["time", "hour", "comp", "userdom", "user_cat", "proc_id", "start_end"],
        "flows": ["time", "hour", "duration", "src_comp", "dst_comp", "dst_port_id", "protocol", "packets", "bytes"],
        "dns": ["time", "hour", "src_comp", "resolved_comp"]}


def load_day(day: int) -> dict[str, pl.DataFrame]:
    out = {}
    for s in SOURCES:
        p = CLEAN_READ_DIR / s / f"day={day:02d}" / "part.parquet"
        if p.exists():
            out[s] = pl.read_parquet(p, columns=COLS[s])
        else:
            schema = pl.read_parquet_schema(next((CLEAN_READ_DIR / s).rglob("part.parquet")))
            out[s] = pl.DataFrame(schema={c: schema[c] for c in COLS[s]})
    return out


def split_hours(df: pl.DataFrame, day: int) -> dict[int, pl.DataFrame]:
    parts = df.partition_by("hour", as_dict=True, maintain_order=True) if df.height else {}
    parts = {k[0] if isinstance(k, tuple) else k: v for k, v in parts.items()}
    return {h: parts.get(h, df.clear()) for h in range(day * 24, day * 24 + 24)}


def build_day(day: int, state: dict, ctx: Ctx, out_dir: Path, log) -> tuple[dict, list[dict], pl.DataFrame]:
    t0 = time.time()
    frames = prepare_day(load_day(day), ctx)
    by_hour = {s: split_hours(frames[s], day) for s in SOURCES}
    tmp = out_dir / "hours.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    rows, hh = [], []
    for h in range(day * 24, day * 24 + 24):
        fr = {s: by_hour[s][h] for s in SOURCES}
        arrays, delta = build_hour(fr, h, state, ctx)
        path = tmp / f"hour_{h:04d}.npz"
        sha = save_npz(path, arrays)
        state = apply_delta(state, delta)            # only AFTER the hour is written
        m = arrays["host_masks"]
        rows.append({"hour": h, "day": day, "part": ctx.part_of_hour(h), "n_hosts": len(arrays["host_comp_ids"]),
                     "n_edges": arrays["edge_index"].shape[1], "n_p": len(arrays["proc_host"]), "n_d": len(arrays["dns_host"]),
                     "n_f": len(arrays["flow_host"]), "active_minutes": len(arrays["flow_minute"]),
                     **{f"events_{s}": fr[s].height for s in SOURCES},
                     **{f"source_available_{s}": bool(v) for s, v in zip(SOURCES, arrays["source_available"])},
                     "file_bytes": path.stat().st_size, "sha256": sha})
        hh.append(pl.DataFrame({"hour": np.full(len(arrays["host_comp_ids"]), h, np.int32), "comp_id": arrays["host_comp_ids"],
                                "local_idx": np.arange(len(arrays["host_comp_ids"]), dtype=np.int32),
                                **{f"host_has_{s}": m[:, j] for j, s in enumerate(SOURCES)}}))
    (out_dir / "hours").mkdir(parents=True, exist_ok=True)
    for p in sorted(tmp.iterdir()):
        p.replace(out_dir / "hours" / p.name)
    tmp.rmdir()
    hhdf = pl.concat(hh)
    (out_dir / "host_hours").mkdir(exist_ok=True)
    hhdf.write_parquet(out_dir / "host_hours" / f"day_{day:02d}.parquet")
    (out_dir / "state").mkdir(exist_ok=True)
    with open(out_dir / "state" / f"after_day_{day:02d}.pkl", "wb") as fh:
        pickle.dump({"edges": state["edges"].sort("key"), "nodes": state["nodes"], "next_hour": state["next_hour"]}, fh, protocol=4)
    el = time.time() - t0
    save_json({"day": day, "elapsed_sec": round(el, 1), "hours": rows}, out_dir / "days" / f"day_{day:02d}.json")
    log.info(f"day {day:02d}: {el:.0f}s  hosts/h {np.mean([r['n_hosts'] for r in rows]):,.0f}  "
             f"edges/h {np.mean([r['n_edges'] for r in rows]):,.0f}  MB {sum(r['file_bytes'] for r in rows) / 2**20:,.0f}")
    return state, rows, hhdf


def load_state(out_dir: Path, day: int, n_comps: int) -> dict:
    if day == 0:
        return empty_state(n_comps)
    with open(out_dir / "state" / f"after_day_{day - 1:02d}.pkl", "rb") as fh:
        return pickle.load(fh)


def write_indexes(out_dir: Path) -> None:
    rows = []
    for p in sorted((out_dir / "days").glob("day_*.json")):
        rows += load_json(p)["hours"]
    pl.DataFrame(rows).sort("hour").write_parquet(out_dir / "index.parquet")
    pl.concat([pl.read_parquet(p) for p in sorted((out_dir / "host_hours").glob("day_*.parquet"))]).write_parquet(
        out_dir / "host_hour_index.parquet")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--days", nargs=2, type=int, metavar=("FIRST", "LAST"))
    ap.add_argument("--out", default=None, help="output folder (default data/windows)")
    args = ap.parse_args()
    out_dir = Path(args.out) if args.out else WIN_DIR
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    (out_dir / "days").mkdir(parents=True, exist_ok=True)
    log = make_logger("build_windows" + ("_" + out_dir.name if args.out else ""))

    vmeta = load_json(VOCAB_DIR / "vocab_meta.json")
    check_split_hash(vmeta, "data/vocab")
    ctx = Ctx.load(ROOT, VOCAB_DIR, MAP_READ_DIR)
    check_split_hash({"split_hash": ctx.spec.split_hash}, "configs/features.yaml")

    first, last = args.days if args.days else (0, LAST_DAY)
    if DEBUG_DAYS:
        last = min(last, first + DEBUG_DAYS - 1)
    if args.force and not args.days:
        for sub in ("hours", "state", "days", "host_hours"):
            shutil.rmtree(out_dir / sub, ignore_errors=True)
        (out_dir / "days").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    state = None
    for day in range(first, last + 1):
        if (out_dir / "days" / f"day_{day:02d}.json").exists() and not (args.force or args.days):
            state = None
            continue
        if state is None:
            state = load_state(out_dir, day, ctx.n_comps)
        state, _, _ = build_day(day, state, ctx, out_dir, log)
    write_indexes(out_dir)
    save_json({"split_hash": vmeta["split_hash"], "features_split_hash": ctx.spec.split_hash, "days": [first, last],
               "elapsed_sec_this_run": round(time.time() - t0, 1), "debug_days": DEBUG_DAYS}, out_dir / "windows_meta.json")
    log.info(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
