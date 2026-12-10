"""3.4 Window statistics per hour / per host-hour (to choose model hyperparameters).

hour = time // 3600. Processed day by day. Distributions are kept as exact value counts
and combined across days, so quantiles are exact.

Periods: "days_0_36" (flows period, all sources) and "all_days" (auth, proc, dns).

Outputs
  reports/audit/window_stats.json
  reports/audit/window_auth_hourly.csv     per hour: events, unique edges, nodes, self-loops, ratio
  reports/audit/window_hosts_hourly.csv    per hour: active hosts per source
  reports/audit/window_availability.csv    share of the 8 proc/flows/dns combinations for auth host-hours
  reports/figures/audit/window_*.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.data.audit_utils import (AUDIT_DIR, FLOW_DAYS, SPH, dist_summary, iter_days,  # noqa: E402
                                  plt_setup, save_csv, save_json, savefig, should_skip)

OUT_JSON = AUDIT_DIR / "window_stats.json"
H = (pl.col("time") // SPH).alias("hour")
EARLY = set(FLOW_DAYS)


def vcounts(df: pl.DataFrame, col: str, day: int) -> pl.DataFrame:
    return df.group_by(pl.col(col).alias("value")).agg(pl.len().cast(pl.Int64).alias("n")).with_columns(pl.lit(day).alias("day"))


def summarize(frames: list[pl.DataFrame], thresholds=(64, 128, 256, 512)) -> dict:
    df = pl.concat(frames)
    out = {"all_days": dist_summary(df, thresholds=thresholds)}
    early = df.filter(pl.col("day").is_in(list(EARLY)))
    out["days_0_36"] = dist_summary(early, thresholds=thresholds)
    return out


def main(force: bool = False) -> None:
    if should_skip([OUT_JSON], force, "window_stats"):
        return
    dist = {k: [] for k in ["auth_outdeg", "auth_indeg", "auth_events_per_node", "proc", "dns", "flows",
                            "flows_active_minutes", "flows_any_role"]}
    auth_hourly, host_rows, auth_hosts = [], [], []
    presence: dict[str, dict[int, pl.DataFrame]] = {"auth": {}, "proc": {}, "flows": {}, "dns": {}}

    # ------------------------------------------------------------------ auth
    for d, lf in iter_days("auth", desc="window"):
        e = lf.group_by(H, "src_comp", "dst_comp").agg(pl.len().cast(pl.Int64).alias("n")).collect(engine="streaming")
        nodes = pl.concat([e.select("hour", pl.col("src_comp").alias("comp"), "n"),
                           e.select("hour", pl.col("dst_comp").alias("comp"), "n")])
        node_h = nodes.group_by("hour", "comp").agg(pl.col("n").sum())   # events touching node (self-loops x2)
        per_h = (e.group_by("hour").agg(
            pl.col("n").sum().alias("events"), pl.len().alias("unique_edges"),
            pl.col("n").filter(pl.col("src_comp") == pl.col("dst_comp")).sum().alias("self_loop_events"),
            (pl.col("src_comp") == pl.col("dst_comp")).sum().alias("self_loop_edges"))
            .join(node_h.group_by("hour").agg(pl.len().alias("nodes")), on="hour"))
        auth_hourly.append(per_h)
        outdeg = e.group_by("hour", "src_comp").agg(pl.len().cast(pl.Int64).alias("deg"))
        indeg = e.group_by("hour", "dst_comp").agg(pl.len().cast(pl.Int64).alias("deg"))
        dist["auth_outdeg"].append(vcounts(outdeg, "deg", d))
        dist["auth_indeg"].append(vcounts(indeg, "deg", d))
        dist["auth_events_per_node"].append(vcounts(node_h, "n", d))
        if d in EARLY:
            presence["auth"][d] = node_h.select("hour", "comp")
        auth_hosts.append(node_h.group_by("hour").agg(pl.len().alias("auth_nodes")))

    host_rows.append(pl.concat(auth_hosts))
    # ------------------------------------------------------------------ proc / dns
    for src, comp_col in [("proc", "comp"), ("dns", "src_comp")]:
        hrs = []
        for d, lf in iter_days(src, desc="window"):
            g = lf.group_by(pl.col(comp_col).alias("comp"), H).agg(pl.len().cast(pl.Int64).alias("n")).collect(engine="streaming")
            dist[src].append(vcounts(g, "n", d))
            if d in EARLY:
                presence[src][d] = g.select("hour", "comp")
            hrs.append(g.group_by("hour").agg(pl.len().alias(f"{src}_hosts")))
        host_rows.append(pl.concat(hrs))

    # ------------------------------------------------------------------ flows
    hrs = []
    for d, lf in iter_days("flows", desc="window"):
        g, anyr = pl.collect_all([
            lf.group_by(pl.col("src_comp").alias("comp"), H).agg(
                pl.len().cast(pl.Int64).alias("n"), (pl.col("time") // 60).n_unique().alias("active_minutes")),
            pl.concat([lf.select(H, pl.col("src_comp").alias("comp")), lf.select(H, pl.col("dst_comp").alias("comp"))])
            .group_by("hour", "comp").agg(pl.len().cast(pl.Int64).alias("n"))], engine="streaming")
        dist["flows"].append(vcounts(g, "n", d))
        dist["flows_active_minutes"].append(vcounts(g, "active_minutes", d))
        dist["flows_any_role"].append(vcounts(anyr, "n", d))
        presence["flows"][d] = anyr.select("hour", "comp")
        hrs.append(g.group_by("hour").agg(pl.len().alias("flows_src_hosts")))
    host_rows.append(pl.concat(hrs))

    # ------------------------------------------------------------------ per-hour csvs
    ah = (pl.concat(auth_hourly).sort("hour")
          .with_columns((pl.col("events") / pl.col("unique_edges")).alias("events_per_edge"),
                        (pl.col("hour") // 24).alias("day")))
    save_csv(ah, AUDIT_DIR / "window_auth_hourly.csv")
    hh = pl.DataFrame({"hour": np.arange(ah["hour"].max() + 1)})
    for f in host_rows:
        hh = hh.join(f, on="hour", how="left")
    hh = hh.fill_null(0).with_columns((pl.col("hour") // 24).alias("day"))
    save_csv(hh, AUDIT_DIR / "window_hosts_hourly.csv")

    # ------------------------------------------------------------------ availability (days 0-36)
    combos = []
    for d in sorted(presence["auth"]):
        base = presence["auth"][d]
        for s in ("proc", "flows", "dns"):
            p = presence[s].get(d)
            flag = (p.unique().with_columns(pl.lit(True).alias(s)) if p is not None
                    else pl.DataFrame(schema={"hour": pl.Int64, "comp": pl.String, s: pl.Boolean}))
            base = base.join(flag, on=["hour", "comp"], how="left")
        combos.append(base.fill_null(False).group_by("proc", "flows", "dns").agg(pl.len().cast(pl.Int64).alias("n")))
    av = (pl.concat(combos).group_by("proc", "flows", "dns").agg(pl.col("n").sum())
          .with_columns((pl.col("n") / pl.col("n").sum()).alias("share")).sort("n", descending=True))
    save_csv(av, AUDIT_DIR / "window_availability.csv")
    tot_av = av["n"].sum()

    def marg(col):
        return float(av.filter(pl.col(col))["n"].sum() / tot_av)

    # ------------------------------------------------------------------ summary
    def ah_q(col, df):
        v = df[col].to_numpy()
        return {"min": float(v.min()), "q50": float(np.percentile(v, 50)), "q90": float(np.percentile(v, 90)),
                "q99": float(np.percentile(v, 99)), "max": float(v.max()), "mean": float(v.mean())}
    ah_e = ah.filter(pl.col("day") <= max(EARLY))
    out = {
        "definitions": {"hour": "time // 3600",
                        "proc": "events per (comp, hour)", "dns": "lookups per (src_comp, hour)",
                        "flows": "flows per (src_comp, hour)", "flows_any_role": "flows per (comp as src or dst, hour)",
                        "flows_active_minutes": "distinct minutes (time//60) with >=1 flow, per (src_comp, hour)",
                        "auth_outdeg": "distinct dst per (src_comp, hour)", "auth_indeg": "distinct src per (dst_comp, hour)",
                        "auth_events_per_node": "auth events touching a computer per hour (self-loops counted twice)",
                        "availability": "auth host-hours (comp is src or dst) in days 0-36; flows presence = src or dst; dns presence = src_comp"},
        "auth_hourly_graph": {p: {c: ah_q(c, df) for c in ["events", "unique_edges", "nodes", "self_loop_events",
                                                             "self_loop_edges", "events_per_edge"]}
                              for p, df in [("all_days", ah), ("days_0_36", ah_e)]},
        "auth_self_loop_event_share": float(ah["self_loop_events"].sum() / ah["events"].sum()),
        "auth_compression_events_per_edge_overall": float(ah["events"].sum() / ah["unique_edges"].sum()),
        "per_host_hour": {k: summarize(v, thresholds=(8, 16, 32, 64) if k.startswith("auth_") or k == "flows_active_minutes"
                                       else (64, 128, 256, 512)) for k, v in dist.items()},
        "availability_days_0_36": {"auth_host_hours": int(tot_av),
                                   "combinations": av.to_dicts(),
                                   "share_with_proc": marg("proc"), "share_with_flows": marg("flows"),
                                   "share_with_dns": marg("dns")},
    }
    for k in ("flows", "flows_any_role", "flows_active_minutes"):  # flows only exist in days 0-36
        out["per_host_hour"][k] = {"days_0_36": out["per_host_hour"][k]["days_0_36"]}
    save_json(out, OUT_JSON)

    # ------------------------------------------------------------------ figures
    plt = plt_setup()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, k, lab in zip(axes, ["proc", "dns", "flows"], ["process events", "DNS lookups", "flows (as src)"]):
        df = pl.concat(dist[k]).filter(pl.col("day").is_in(list(EARLY))).group_by("value").agg(pl.col("n").sum()).sort("value")
        ax.loglog(df["value"], df["n"], ".", ms=3)
        q = out["per_host_hour"][k]["days_0_36"]
        for qq, ls in [("q50", "-"), ("q99", "--")]:
            ax.axvline(q[qq], color="red", ls=ls, lw=0.8, label=f"{qq}={q[qq]:g}")
        ax.set_xlabel(f"{lab} per host-hour (log)")
        ax.set_ylabel("host-hours (log)")
        ax.set_title(f"{k}: events per host-hour (days 0-36)")
        ax.legend()
    savefig(fig, "window_host_hour_hist.png")

    fig, ax1 = plt.subplots(figsize=(14, 4.5))
    x = ah["hour"] / 24
    ax1.plot(x, ah["events"], lw=0.6, label="events")
    ax1.plot(x, ah["unique_edges"], lw=0.6, label="unique (src,dst) edges")
    ax1.plot(x, ah["nodes"], lw=0.6, label="active nodes")
    ax1.set_yscale("log")
    ax1.set_xlabel("time (days)")
    ax1.set_ylabel("count per hour (log)")
    ax1.set_title("auth hourly graph size")
    ax1.legend()
    savefig(fig, "window_auth_hourly_graph.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    for k in ("auth_outdeg", "auth_indeg"):
        df = pl.concat(dist[k]).group_by("value").agg(pl.col("n").sum()).sort("value")
        ax.loglog(df["value"], df["n"], ".", ms=3, label=k)
    ax.set_xlabel("degree per node-hour (distinct neighbours, log)")
    ax.set_ylabel("node-hours (log)")
    ax.set_title("auth hourly degree distribution (all days)")
    ax.legend()
    savefig(fig, "window_auth_degree.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    lab = [f"P{'+' if r['proc'] else '-'} F{'+' if r['flows'] else '-'} D{'+' if r['dns'] else '-'}" for r in av.iter_rows(named=True)]
    ax.bar(lab, 100 * av["share"])
    ax.set_ylabel("auth host-hours (%)")
    ax.set_xlabel("presence of proc (P) / flows (F) / dns (D) in the same host-hour")
    ax.set_title("Source availability for auth host-hours (days 0-36)")
    savefig(fig, "window_availability.png")
    print("[window_stats] done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
