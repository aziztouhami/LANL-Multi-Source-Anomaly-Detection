"""3.5 Red-team ground truth analysis (EVALUATION ONLY -- never used for training).

Outputs
  reports/audit/redteam.json
  reports/audit/redteam_per_day.csv, redteam_per_hour.csv, redteam_match_rates.csv,
  reports/audit/redteam_rows.csv          per red-team row: match counts, novelty, cross-source flags
  reports/audit/redteam_matches.parquet   auth events matched to red-team rows (|dt| <= 3600 s)
  reports/figures/audit/redteam_*.png
Requires data/audit_cache/computer_events.parquet (from entities.py) and categorical.json (for comparison).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.data.audit_utils import (AUDIT_DIR, CACHE_DIR, SPD, SPH, collect, iter_days, load_json,  # noqa: E402
                                  plt_setup, save_csv, save_json, savefig, scan, should_skip)

OUT_JSON = AUDIT_DIR / "redteam.json"
OUT_MATCH = AUDIT_DIR / "redteam_matches.parquet"
TOLS = [0, 1, 60, 3600]
AUTH_CATS = ["auth_type", "logon_type", "auth_orient", "outcome"]


def main(force: bool = False) -> None:
    if should_skip([OUT_JSON, OUT_MATCH], force, "redteam"):
        return
    rt = (collect(scan("redteam")).with_row_index("rt_idx")
          .with_columns((pl.col("time") // SPH).alias("hour"), (pl.col("time") // SPD).alias("day")))
    rt_days = sorted(rt["day"].unique().to_list())
    pairs = rt.select("src_comp", "dst_comp").unique()
    rt_comps = sorted(set(rt["src_comp"]) | set(rt["dst_comp"]))

    # ------------------------------------------------------------------ descriptive
    per_day = rt.group_by("day").agg(pl.len().alias("events"), pl.col("user").n_unique().alias("users"),
                                     pl.col("src_comp").n_unique().alias("src_comps"),
                                     pl.col("dst_comp").n_unique().alias("dst_comps")).sort("day")
    per_hour = rt.group_by("hour").agg(pl.len().alias("events")).sort("hour").with_columns((pl.col("hour") // 24).alias("day"))
    save_csv(per_day, AUDIT_DIR / "redteam_per_day.csv")
    save_csv(per_hour, AUDIT_DIR / "redteam_per_hour.csv")

    # ------------------------------------------------------------------ auth events on red-team pairs
    # all auth events (days 0..last red-team day+1) whose (src_comp, dst_comp) is a red-team pair
    last = max(rt_days) + 1
    chunks = []
    for d, lf in iter_days("auth", days=range(0, last + 1), desc="redteam"):
        chunks.append(lf.join(pairs.lazy(), on=["src_comp", "dst_comp"], how="semi").collect(engine="streaming"))
    pair_auth = pl.concat(chunks)
    print(f"[redteam] auth events on red-team pairs (days 0-{last}): {pair_auth.height:,}")

    j = (rt.select("rt_idx", pl.col("time").alias("rt_time"), pl.col("user").alias("rt_user"), "src_comp", "dst_comp")
         .join(pair_auth, on=["src_comp", "dst_comp"], how="inner")
         .with_columns((pl.col("time") - pl.col("rt_time")).alias("dt"))
         .with_columns(pl.col("dt").abs().alias("adt"),
                       (pl.col("src_user") == pl.col("rt_user")).alias("m_src_user"),
                       (pl.col("dst_user") == pl.col("rt_user")).alias("m_dst_user")))

    rate_rows = []
    per_row = rt.select("rt_idx")
    for tol in TOLS:
        w = j.filter(pl.col("adt") <= tol)
        for name, cond in [("src_user", pl.col("m_src_user")), ("dst_user", pl.col("m_dst_user")),
                           ("either_user", pl.col("m_src_user") | pl.col("m_dst_user")), ("any_user(pair only)", pl.lit(True))]:
            cnt = w.filter(cond).group_by("rt_idx").agg(pl.len().alias("n"))
            full = rt.select("rt_idx").join(cnt, on="rt_idx", how="left").fill_null(0)
            n = full["n"].to_numpy()
            rate_rows.append({"tolerance_s": tol, "user_field": name, "matched_rows": int((n > 0).sum()),
                              "match_rate": float((n > 0).mean()), "mean_matches_per_row": float(n.mean()),
                              "median_matches_if_matched": float(np.median(n[n > 0])) if (n > 0).any() else None,
                              "max_matches": int(n.max())})
            if name in ("src_user", "dst_user", "either_user"):
                per_row = per_row.join(full.rename({"n": f"n_{name}_tol{tol}"}), on="rt_idx")
    rates = pl.DataFrame(rate_rows)
    save_csv(rates, AUDIT_DIR / "redteam_match_rates.csv")

    matches = (j.filter((pl.col("adt") <= 3600) & (pl.col("m_src_user") | pl.col("m_dst_user")))
               .drop("adt").sort("rt_idx", "time"))
    matches.write_parquet(OUT_MATCH)

    # attributes of exactly matched auth events (tol 0, src_user) vs overall auth
    exact = j.filter((pl.col("adt") == 0) & pl.col("m_src_user"))
    cat = load_json(AUDIT_DIR / "categorical.json") if (AUDIT_DIR / "categorical.json").exists() else None
    attrs = {}
    for c in AUTH_CATS:
        vc = exact.group_by(c).agg(pl.len().alias("n")).sort("n", descending=True)
        tot = vc["n"].sum()
        overall = {r["value"]: r["share"] for r in cat["auth"]["value_counts"][c]} if cat else {}
        attrs[c] = [{"value": r[c] if r[c] is not None else "<null>", "n": r["n"], "share_matched": r["n"] / tot,
                     "share_overall": overall.get(r[c] if r[c] is not None else "<null>")}
                    for r in vc.iter_rows(named=True)]

    # ------------------------------------------------------------------ novelty
    # was the (src,dst) pair seen in auth (any user) strictly before the red-team time?
    nov = (rt.select("rt_idx", pl.col("time").alias("rt_time"), "src_comp", "dst_comp")
           .join(pair_auth.select("src_comp", "dst_comp", "time"), on=["src_comp", "dst_comp"], how="left")
           .group_by("rt_idx", "rt_time").agg(
               (pl.col("time") < pl.col("rt_time")).sum().alias("seen_before_n"),
               ((pl.col("time") < pl.col("rt_time")) & (pl.col("time") >= pl.col("rt_time") - SPD)).sum().alias("seen_24h_n"),
               ((pl.col("time") < pl.col("rt_time")) & (pl.col("time") >= pl.col("rt_time") - 7 * SPD)).sum().alias("seen_7d_n"),
               pl.col("time").filter(pl.col("time") < pl.col("rt_time")).max().alias("last_seen_before"))
           .with_columns((pl.col("seen_before_n") > 0).alias("seen_before"), (pl.col("seen_24h_n") > 0).alias("seen_24h"),
                         (pl.col("seen_7d_n") > 0).alias("seen_7d")).drop("rt_time"))
    per_row = per_row.join(nov, on="rt_idx")
    # unique-pair novelty, judged at the pair's first red-team event
    first_rt = rt.group_by("src_comp", "dst_comp").agg(pl.col("rt_idx").sort_by("time").first(), pl.col("time").min())
    pair_nov = first_rt.join(nov, on="rt_idx")
    edges = pl.read_parquet(CACHE_DIR / "auth_edges.parquet") if (CACHE_DIR / "auth_edges.parquet").exists() else None
    pair_in_auth_ever = (pairs.join(edges, on=["src_comp", "dst_comp"], how="semi").height if edges is not None else None)

    # ------------------------------------------------------------------ cross-source context (same hour)
    pres = {}
    hours_by_day = sorted(set(rt["day"].to_list()))
    for s, cols in [("proc", ["comp"]), ("flows", ["src_comp", "dst_comp"]), ("dns", ["src_comp", "resolved_comp"])]:
        fr = []
        for d, lf in iter_days(s, days=hours_by_day):
            fr.append(pl.concat([lf.select(pl.col(c).alias("comp"), (pl.col("time") // SPH).alias("hour")) for c in cols])
                      .filter(pl.col("comp").is_in(rt_comps)).unique().collect(engine="streaming"))
        pres[s] = pl.concat(fr).unique().with_columns(pl.lit(True).alias(s)) if fr else \
            pl.DataFrame(schema={"comp": pl.String, "hour": pl.Int64, s: pl.Boolean})
    ctx = rt.select("rt_idx", "hour", "src_comp", "dst_comp")
    for s in ("proc", "flows", "dns"):
        for role in ("src_comp", "dst_comp"):
            ctx = ctx.join(pres[s].rename({"comp": role, s: f"{role.split('_')[0]}_{s}"}), on=[role, "hour"], how="left")
    ctx = ctx.fill_null(False)
    per_row = per_row.join(ctx.drop("hour", "src_comp", "dst_comp"), on="rt_idx")
    ctx_share = {c: float(ctx[c].mean()) for c in ctx.columns if c.startswith(("src_", "dst_")) and ctx[c].dtype == pl.Boolean}
    from src.utils import paths as _P
    flow_days = set(int(p.name.split("=")[1]) for p in (_P.PARQUET / "flows").glob("day=*"))
    ctx_flows_cov = ctx.join(rt.select("rt_idx", "day"), on="rt_idx").filter(pl.col("day").is_in(list(flow_days)))
    ctx_share["src_flows_on_days_with_flows"] = float(ctx_flows_cov["src_flows"].mean()) if ctx_flows_cov.height else None
    ctx_share["dst_flows_on_days_with_flows"] = float(ctx_flows_cov["dst_flows"].mean()) if ctx_flows_cov.height else None

    # ------------------------------------------------------------------ activity level of red-team computers
    ce = pl.read_parquet(CACHE_DIR / "computer_events.parquet").filter(pl.col("source") == "auth")
    ranks = ce.with_columns((pl.col("n").rank("average") / pl.len() * 100).alias("pct"))
    act = {}
    for role in ("src_comp", "dst_comp"):
        comps = rt[role].unique().to_list()
        r = ranks.filter(pl.col("comp").is_in(comps))
        act[role] = {"n_computers": len(comps), "found_in_auth": r.height,
                     "percentile_min": float(r["pct"].min()), "percentile_median": float(r["pct"].median()),
                     "percentile_max": float(r["pct"].max()),
                     "events_median": float(r["n"].median()),
                     "share_above_p90": float((r["pct"] > 90).mean()), "share_below_p50": float((r["pct"] < 50).mean())}
    act["all_auth_computers_events_median"] = float(ce["n"].median())
    src_list = (ranks.filter(pl.col("comp").is_in(rt["src_comp"].unique().to_list()))
                .join(rt.group_by(pl.col("src_comp").alias("comp")).agg(pl.len().alias("rt_events")), on="comp")
                .sort("rt_events", descending=True).select("comp", "rt_events", "n", "pct"))
    act["src_computers"] = src_list.to_dicts()

    save_csv(per_row.sort("rt_idx"), AUDIT_DIR / "redteam_rows.csv")

    res = {
        "n_events": rt.height, "days": rt_days, "n_days": len(rt_days), "n_hours": per_hour.height,
        "first_time": int(rt["time"].min()), "last_time": int(rt["time"].max()),
        "first_hour": int(rt["hour"].min()), "last_hour": int(rt["hour"].max()),
        "unique": {"users": rt["user"].n_unique(), "src_comps": rt["src_comp"].n_unique(),
                   "dst_comps": rt["dst_comp"].n_unique(), "pairs": pairs.height, "computers_any_role": len(rt_comps)},
        "self_loops": int((rt["src_comp"] == rt["dst_comp"]).sum()),
        "top_src_comps": rt.group_by("src_comp").agg(pl.len().alias("n")).sort("n", descending=True).head(10).to_dicts(),
        "top_users": rt.group_by("user").agg(pl.len().alias("n")).sort("n", descending=True).head(10).to_dicts(),
        "auth_events_on_redteam_pairs_days_0_%d" % last: pair_auth.height,
        "match_rates": rate_rows,
        "matched_attributes_tol0_src_user": attrs,
        "novelty_per_row": {"share_never_seen_before": float(1 - per_row["seen_before"].mean()),
                            "share_not_seen_24h": float(1 - per_row["seen_24h"].mean()),
                            "share_not_seen_7d": float(1 - per_row["seen_7d"].mean())},
        "novelty_per_unique_pair_at_first_rt_event": {
            "n_pairs": pair_nov.height,
            "share_never_seen_before": float(1 - pair_nov["seen_before"].mean()),
            "share_not_seen_24h": float(1 - pair_nov["seen_24h"].mean()),
            "share_not_seen_7d": float(1 - pair_nov["seen_7d"].mean())},
        "pairs_present_in_auth_ever": pair_in_auth_ever,
        "cross_source_same_hour_share": ctx_share,
        "activity_level_auth_percentile": act,
    }
    save_json(res, OUT_JSON)

    # ------------------------------------------------------------------ figures
    plt = plt_setup()
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    axes[0].bar(per_day["day"], per_day["events"])
    axes[0].set_xlabel("day"); axes[0].set_ylabel("red-team events"); axes[0].set_title("Red-team events per day")
    axes[1].bar(per_hour["hour"] / 24, per_hour["events"], width=1 / 24)
    axes[1].set_xlabel("time (days, 1-hour bars)"); axes[1].set_ylabel("red-team events")
    axes[1].set_title("Red-team events per hour")
    savefig(fig, "redteam_timeline.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in ("src_user", "dst_user", "either_user", "any_user(pair only)"):
        r = rates.filter(pl.col("user_field") == name)
        ax.plot([str(t) for t in r["tolerance_s"]], 100 * r["match_rate"], marker="o", label=name)
    ax.set_xlabel("time tolerance |dt| (s)")
    ax.set_ylabel("red-team rows matched (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Red-team -> auth matching rate (same src_comp, dst_comp)")
    ax.legend()
    savefig(fig, "redteam_match_rates.png")
    print("[redteam] done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
