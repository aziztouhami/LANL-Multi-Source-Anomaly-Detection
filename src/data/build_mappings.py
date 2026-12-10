"""Step 4.3: build deterministic ID tables (name -> int) from ALL data (identifiers only, no statistics).

Outputs (data/mappings/):
  computers.parquet  comp_id, comp_name, seen_in_<source> (5 flags)
  users.parquet      user_id, user_name, user_category
  domains.parquet    domain_id, domain
  userdoms.parquet   userdom_id, userdom (original full string), user_id, domain_id, user_category
  processes.parquet  proc_id, proc_name
  ports.parquet      port_id, port, port_is_anon, port_num
  enums.json         {enum: {value: code}}  -- code 0 = "NULL", then sorted values (user_category: config order)
  mapping_stats.json sizes, hashes, determinism check, computer-count reconciliation
IDs are assigned by sorting names, so the same input always gives the same IDs.

    python src/data/build_mappings.py [--force]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data import clean_rules as R  # noqa: E402
from src.data.prep_utils import (DEBUG_DAYS, MAP_DIR, PREP, iter_raw, load_json, make_logger,  # noqa: E402
                                 frame_hash, save_json)

COMP_COLS = {"auth": ["src_comp", "dst_comp"], "proc": ["comp"], "flows": ["src_comp", "dst_comp"],
             "dns": ["src_comp", "resolved_comp"], "redteam": ["src_comp", "dst_comp"]}
ENUM_SRC = {"auth": {"auth_type": R.auth_type_clean(), "logon_type": R.null_to_category("logon_type"),
                     "auth_orient": R.null_to_category("auth_orient"), "outcome": R.null_to_category("outcome")},
            "proc": {"start_end": R.null_to_category("start_end")},
            "flows": {"protocol": R.null_to_category("protocol")}}
TABLES = ["computers", "users", "domains", "userdoms", "processes", "ports"]
EXPECTED_COMPUTERS = 17_684   # Step-3 audit (entities.json unique_counts.computers.overall)


def collect_uniques(log) -> dict:
    comps = {s: set() for s in COMP_COLS}
    users, procs, ports = set(), set(), set()
    enums = {k: set() for d in ENUM_SRC.values() for k in d}
    for src in ["redteam", "dns", "flows", "proc", "auth"]:
        for d, lf in iter_raw(src, log):
            q, kinds = [], []
            for c in COMP_COLS[src]:
                q.append(lf.select(pl.col(c).alias("v")).unique()); kinds.append(("comp", src))
            for c in R.USER_COLS.get(src, []):
                q.append(lf.select(R.userdom(c).alias("v")).unique()); kinds.append(("user", None))
            if src == "proc":
                q.append(lf.select(R.null_to_category("proc_name").alias("v")).unique()); kinds.append(("proc", None))
            if src == "flows":
                for c in ("src_port", "dst_port"):
                    q.append(lf.select(R.port_str(c).alias("v")).unique()); kinds.append(("port", None))
            for name, ex in ENUM_SRC.get(src, {}).items():
                q.append(lf.select(ex.alias("v")).unique()); kinds.append(("enum", name))
            for (kind, arg), df in zip(kinds, pl.collect_all(q, engine="streaming")):
                vals = df["v"].to_list()
                if kind == "comp":
                    comps[arg].update(vals)
                elif kind == "user":
                    users.update(vals)
                elif kind == "proc":
                    procs.update(vals)
                elif kind == "port":
                    ports.update(vals)
                else:
                    enums[arg].update(vals)
        log.info(f"{src}: done (comps so far {len(set().union(*comps.values())):,})")
    return {"comps": comps, "users": users, "procs": procs, "ports": ports, "enums": enums}


def build_tables(u: dict) -> tuple[dict[str, pl.DataFrame], dict]:
    for s, vals in u["comps"].items():
        if None in vals:
            raise ValueError(f"null computer name in {s}")
    all_comps = sorted(set().union(*u["comps"].values()))
    computers = pl.DataFrame({"comp_id": pl.Series(range(len(all_comps)), dtype=pl.Int32), "comp_name": all_comps})
    computers = computers.with_columns([pl.col("comp_name").is_in(sorted(u["comps"][s])).alias(f"seen_in_{s}")
                                        for s in ["auth", "proc", "flows", "dns", "redteam"]])

    ud = pl.DataFrame({"userdom": sorted(u["users"])}).with_columns(
        pl.int_range(pl.len(), dtype=pl.Int32).alias("userdom_id"),
        R.user_name("userdom").alias("user_name"), R.domain("userdom").alias("domain"))
    ud = ud.with_columns(R.user_category(pl.col("user_name")).alias("user_category"))
    users = (ud.select("user_name", "user_category").unique().sort("user_name")
             .with_columns(pl.int_range(pl.len(), dtype=pl.Int32).alias("user_id")).select("user_id", "user_name", "user_category"))
    if users["user_name"].n_unique() != users.height:
        raise ValueError("a user_name maps to two categories")
    domains = (ud.select("domain").unique().sort("domain")
               .with_columns(pl.int_range(pl.len(), dtype=pl.Int32).alias("domain_id")).select("domain_id", "domain"))
    userdoms = (ud.join(users.select("user_name", "user_id"), on="user_name", how="left")
                .join(domains, on="domain", how="left")
                .select("userdom_id", "userdom", "user_id", "domain_id", "user_category").sort("userdom_id"))
    processes = pl.DataFrame({"proc_name": sorted(u["procs"])}).with_columns(
        pl.int_range(pl.len(), dtype=pl.Int32).alias("proc_id")).select("proc_id", "proc_name")
    ports = pl.DataFrame({"port": sorted(u["ports"])}).with_columns(
        pl.int_range(pl.len(), dtype=pl.Int32).alias("port_id"), R.port_is_anon("port").alias("port_is_anon"),
        R.port_num("port").alias("port_num")).select("port_id", "port", "port_is_anon", "port_num")

    enums = {}
    for name, vals in u["enums"].items():
        rest = sorted(v for v in vals if v != R.NULL)
        enums[name] = {R.NULL: 0, **{v: i + 1 for i, v in enumerate(rest)}}
    enums["user_category"] = {R.NULL: 0, **{v: i + 1 for i, v in enumerate(PREP["user_categories"])}}
    for name, m in enums.items():
        if len(m) > 127:
            raise ValueError(f"enum {name} has {len(m)} values (> int8)")
    tables = {"computers": computers, "users": users, "domains": domains, "userdoms": userdoms,
              "processes": processes, "ports": ports}
    return tables, enums


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    stats_path = MAP_DIR / "mapping_stats.json"
    if stats_path.exists() and not args.force:
        print(f"[build_mappings] {stats_path} exists -> skipping (use --force)")
        return 0
    log = make_logger("build_mappings")
    prev = load_json(stats_path)["hashes"] if stats_path.exists() else None
    t0 = time.time()
    u = collect_uniques(log)
    tables, enums = build_tables(u)

    tmp = MAP_DIR.parent / (MAP_DIR.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.write_parquet(tmp / f"{name}.parquet")
    save_json(enums, tmp / "enums.json")
    hashes = {name: frame_hash(df) for name, df in tables.items()}
    hashes["enums"] = frame_hash(pl.DataFrame([{"enum": k, "value": v, "code": c} for k, m in enums.items() for v, c in m.items()]))

    comp = tables["computers"]
    n_comp = comp.height
    recon = {"expected_from_audit": EXPECTED_COMPUTERS, "found": n_comp, "difference": n_comp - EXPECTED_COMPUTERS,
             "explanation": ("matches the Step-3 audit (union of all computer columns of all 5 sources)" if n_comp == EXPECTED_COMPUTERS
                             else "smoke-test mode (subset of days)" if DEBUG_DAYS else "MISMATCH - investigate"),
             "seen_in": {s: int(comp[f"seen_in_{s}"].sum()) for s in COMP_COLS},
             "only_in_one_source": {s: int(comp.filter(pl.col(f"seen_in_{s}") & (pl.sum_horizontal(
                 [pl.col(f"seen_in_{o}").cast(pl.Int8) for o in COMP_COLS]) == 1)).height) for s in COMP_COLS}}
    stats = {
        "debug_days": DEBUG_DAYS,
        "sizes": {name: df.height for name, df in tables.items()},
        "enum_sizes": {k: len(v) for k, v in enums.items()},
        "user_category_counts": {r["user_category"]: r["n"] for r in tables["users"].group_by("user_category")
                                 .agg(pl.len().alias("n")).sort("user_category").iter_rows(named=True)},
        "userdom_category_counts": {r["user_category"]: r["n"] for r in tables["userdoms"].group_by("user_category")
                                    .agg(pl.len().alias("n")).sort("user_category").iter_rows(named=True)},
        "ports": {"anonymised": int(tables["ports"]["port_is_anon"].sum()),
                  "numeric": int((~tables["ports"]["port_is_anon"]).sum())},
        "computers_reconciliation": recon,
        "hashes": hashes,
        "deterministic_vs_previous_run": (None if prev is None else {k: prev.get(k) == v for k, v in hashes.items()}),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    save_json(stats, tmp / "mapping_stats.json")
    for f in tmp.iterdir():   # move files into place (mappings dir also holds .gitkeep)
        f.replace(MAP_DIR / f.name)
    tmp.rmdir()
    log.info(f"sizes: {stats['sizes']}")
    log.info(f"enums: {stats['enum_sizes']}")
    log.info(f"computers: {recon}")
    log.info(f"deterministic vs previous run: {stats['deterministic_vs_previous_run']}")
    log.info(f"elapsed {stats['elapsed_sec']}s")
    if not DEBUG_DAYS and n_comp != EXPECTED_COMPUTERS:
        log.error("computer count differs from the audit")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
