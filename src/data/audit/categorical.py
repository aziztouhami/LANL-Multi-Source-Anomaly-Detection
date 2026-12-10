"""3.3 Categorical / numeric field distributions per source (incl. missing values).

Outputs
  reports/audit/categorical.json
  reports/audit/auth_failure_per_day.csv, proc_topk_coverage.csv, dns_topk_coverage.csv,
  reports/audit/flows_top_ports.csv
  reports/figures/audit/cat_*.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.data.audit_utils import (AUDIT_DIR, combine_counts, iter_days, plt_setup,  # noqa: E402
                                  quantiles_from_counts, save_csv, save_json, savefig, should_skip,
                                  topk_coverage)

OUT_JSON = AUDIT_DIR / "categorical.json"
AUTH_CATS = ["auth_type", "logon_type", "auth_orient", "outcome"]
QS = [1, 5, 25, 50, 75, 95, 99, 99.9]
PROC_KS = [100, 500, 1000, 5000]
DNS_KS = [100, 1000, 5000]


def vc_table(df: pl.DataFrame, key: str) -> list[dict]:
    tot = df["n"].sum()
    return [{"value": r[key] if r[key] is not None else "<null>", "n": r["n"], "share": r["n"] / tot}
            for r in df.sort("n", descending=True).iter_rows(named=True)]


def coverage_curve(counts: pl.DataFrame) -> pl.DataFrame:
    c = np.sort(counts["n"].to_numpy())[::-1]
    cum = np.cumsum(c) / c.sum()
    return pl.DataFrame({"k": np.arange(1, len(c) + 1), "coverage": cum})


def numeric_summary(vc: pl.DataFrame) -> dict:
    tot = int(vc["n"].sum())
    vals = vc["value"].to_numpy()
    cnt = vc["n"].to_numpy()
    out = {"n": tot, "min": int(vals.min()), "max": int(vals.max()),
           "mean": float((vals.astype(np.float64) * cnt).sum() / tot),
           "share_zero": float(cnt[vals == 0].sum() / tot),
           "n_negative": int(cnt[vals < 0].sum()), "n_distinct": vc.height}
    out.update(quantiles_from_counts(vc, QS))
    return out


def main(force: bool = False) -> None:
    if should_skip([OUT_JSON], force, "categorical"):
        return
    res: dict = {}

    # ------------------------------------------------------------------ auth
    acc = {c: [] for c in AUTH_CATS}
    xt_at, xt_lt, xt_both, per_day = [], [], [], []
    for d, lf in iter_days("auth", desc="categorical"):
        q = [lf.group_by(c).agg(pl.len().cast(pl.Int64).alias("n")) for c in AUTH_CATS]
        q += [lf.group_by(pl.col("auth_type").is_null().alias("auth_type_null"), "auth_orient").agg(pl.len().cast(pl.Int64).alias("n")),
              lf.group_by(pl.col("logon_type").is_null().alias("logon_type_null"), "auth_orient").agg(pl.len().cast(pl.Int64).alias("n")),
              lf.group_by(pl.col("auth_type").is_null().alias("auth_type_null"),
                          pl.col("logon_type").is_null().alias("logon_type_null")).agg(pl.len().cast(pl.Int64).alias("n")),
              lf.select(pl.len().alias("events"), (pl.col("outcome") == "Fail").sum().alias("fail"),
                        (pl.col("src_comp") == pl.col("dst_comp")).sum().alias("self_loops"),
                        pl.col("auth_type").is_null().sum().alias("auth_type_null"),
                        pl.col("logon_type").is_null().sum().alias("logon_type_null"))
              .with_columns(pl.lit(d).alias("day"))]
        r = pl.collect_all(q, engine="streaming")
        for c, df in zip(AUTH_CATS, r[:4]):
            acc[c].append(df)
        xt_at.append(r[4]); xt_lt.append(r[5]); xt_both.append(r[6]); per_day.append(r[7])

    auth_vc = {c: combine_counts(acc[c], c) for c in AUTH_CATS}
    pdays = pl.concat(per_day).with_columns((pl.col("fail") / pl.col("events")).alias("fail_rate"),
                                            (pl.col("self_loops") / pl.col("events")).alias("self_loop_share"))
    save_csv(pdays.select("day", "events", "fail", "fail_rate", "self_loops", "self_loop_share",
                          "auth_type_null", "logon_type_null"), AUDIT_DIR / "auth_failure_per_day.csv")
    tot = int(pdays["events"].sum())

    def xtab(frames, a, b):
        df = combine_counts(frames, [a, b]).sort(a, b)
        return [{a: r[a], b: r[b] if r[b] is not None else "<null>", "n": r["n"], "share_of_all": r["n"] / tot}
                for r in df.iter_rows(named=True)]

    res["auth"] = {
        "events": tot,
        "value_counts": {c: vc_table(auth_vc[c], c) for c in AUTH_CATS},
        "n_distinct": {c: auth_vc[c].height for c in AUTH_CATS},
        "crosstab_auth_type_null_vs_auth_orient": xtab(xt_at, "auth_type_null", "auth_orient"),
        "crosstab_logon_type_null_vs_auth_orient": xtab(xt_lt, "logon_type_null", "auth_orient"),
        "crosstab_auth_type_null_vs_logon_type_null": xtab(xt_both, "auth_type_null", "logon_type_null"),
        "failure_rate_overall": float(pdays["fail"].sum() / tot),
        "failure_rate_per_day": {"min": float(pdays["fail_rate"].min()), "median": float(pdays["fail_rate"].median()),
                                 "max": float(pdays["fail_rate"].max()),
                                 "argmax_day": int(pdays.sort("fail_rate")["day"][-1])},
        "self_loop_share": float(pdays["self_loops"].sum() / tot),
    }

    # ------------------------------------------------------------------ proc
    se, pn = [], []
    for d, lf in iter_days("proc", desc="categorical"):
        r = pl.collect_all([lf.group_by("start_end").agg(pl.len().cast(pl.Int64).alias("n")),
                            lf.group_by("proc_name").agg(pl.len().cast(pl.Int64).alias("n"))], engine="streaming")
        se.append(r[0]); pn.append(r[1])
    se_vc, pn_vc = combine_counts(se, "start_end"), combine_counts(pn, "proc_name")
    curve = coverage_curve(pn_vc)
    save_csv(curve.filter(pl.col("k").is_in(list(range(1, 101)) + list(range(100, curve.height + 1, 50)) + [curve.height])),
             AUDIT_DIR / "proc_topk_coverage.csv")
    res["proc"] = {
        "events": int(pn_vc["n"].sum()),
        "start_end": vc_table(se_vc, "start_end"),
        "n_distinct_proc_names": pn_vc.height,
        "topk_coverage": topk_coverage(pn_vc, PROC_KS),
        "k_for_coverage": {f"{p}%": int(np.searchsorted(curve["coverage"].to_numpy(), p / 100) + 1)
                           for p in (90, 95, 99, 99.9)},
        "proc_names_seen_once": int((pn_vc["n"] == 1).sum()),
    }

    # ------------------------------------------------------------------ flows
    acc_f = {k: [] for k in ["protocol", "src_port", "dst_port", "duration", "packets", "bytes"]}
    for d, lf in iter_days("flows", desc="categorical"):
        r = pl.collect_all([lf.group_by(pl.col(c).alias("value")).agg(pl.len().cast(pl.Int64).alias("n")) for c in acc_f],
                           engine="streaming")
        for c, df in zip(acc_f, r):
            acc_f[c].append(df)
    f = {c: combine_counts(v, "value") for c, v in acc_f.items()}

    def port_stats(df: pl.DataFrame) -> dict:
        tot_ = df["n"].sum()
        isn = df["value"].str.starts_with("N")
        num = df.filter(~isn)
        return {"distinct": df.height, "distinct_N_ports": int(isn.sum()), "distinct_numeric_ports": num.height,
                "event_share_N": float(df.filter(isn)["n"].sum() / tot_),
                "event_share_numeric": float(num["n"].sum() / tot_)}
    top_ports = pl.concat([
        f[c].filter(~pl.col("value").str.starts_with("N")).sort("n", descending=True).head(50)
        .with_columns(pl.lit(c).alias("column"), pl.int_range(1, 51).alias("rank"),
                      (pl.col("n") / f[c]["n"].sum()).alias("share_of_flows"))
        .rename({"value": "port"}) for c in ("dst_port", "src_port")])
    save_csv(top_ports.select("column", "rank", "port", "n", "share_of_flows"), AUDIT_DIR / "flows_top_ports.csv")
    res["flows"] = {
        "events": int(f["protocol"]["n"].sum()),
        "protocol": vc_table(f["protocol"], "value"),
        "src_port": port_stats(f["src_port"]), "dst_port": port_stats(f["dst_port"]),
        "top_numeric_dst_ports": top_ports.filter(pl.col("column") == "dst_port").select("port", "n", "share_of_flows").to_dicts(),
        "numeric": {c: numeric_summary(f[c]) for c in ("duration", "packets", "bytes")},
    }

    # ------------------------------------------------------------------ dns
    rc, sc = [], []
    for d, lf in iter_days("dns", desc="categorical"):
        r = pl.collect_all([lf.group_by("resolved_comp").agg(pl.len().cast(pl.Int64).alias("n")),
                            lf.group_by("src_comp").agg(pl.len().cast(pl.Int64).alias("n"))], engine="streaming")
        rc.append(r[0]); sc.append(r[1])
    rc_vc, sc_vc = combine_counts(rc, "resolved_comp"), combine_counts(sc, "src_comp")
    dcurve = coverage_curve(rc_vc)
    save_csv(dcurve.filter(pl.col("k").is_in(list(range(1, 101)) + list(range(100, dcurve.height + 1, 50)) + [dcurve.height])),
             AUDIT_DIR / "dns_topk_coverage.csv")
    res["dns"] = {
        "events": int(rc_vc["n"].sum()),
        "n_distinct_resolved": rc_vc.height, "n_distinct_src": sc_vc.height,
        "topk_coverage_resolved": topk_coverage(rc_vc, DNS_KS),
        "k_for_coverage": {f"{p}%": int(np.searchsorted(dcurve["coverage"].to_numpy(), p / 100) + 1)
                           for p in (90, 95, 99, 99.9)},
        "top10_resolved": rc_vc.head(10).to_dicts(),
    }
    save_json(res, OUT_JSON)

    # ------------------------------------------------------------------ figures
    plt = plt_setup()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, c in zip(axes.flat, AUTH_CATS):
        df = auth_vc[c].with_columns(pl.col(c).fill_null("<null>")).head(15)
        ax.barh(df[c].to_list()[::-1], df["n"].to_list()[::-1])
        ax.set_xscale("log")
        ax.set_xlabel("events (log)")
        ax.set_title(f"auth.{c}  ({auth_vc[c].height} distinct, top 15)")
    savefig(fig, "cat_auth_fields.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(pdays["day"], 100 * pdays["fail_rate"], marker="o", ms=3)
    ax.set_xlabel("day")
    ax.set_ylabel("failed auth events (%)")
    ax.set_title("auth failure rate per day")
    savefig(fig, "cat_auth_failure_per_day.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, cv in [("proc_name (events)", curve), ("dns resolved_comp (lookups)", dcurve)]:
        ax.semilogx(cv["k"], 100 * cv["coverage"], label=name)
    for k in PROC_KS:
        ax.axvline(k, color="grey", ls=":", lw=0.8)
    ax.set_xlabel("vocabulary size k (top-k most frequent, log)")
    ax.set_ylabel("events covered (%)")
    ax.set_title("Top-k vocabulary coverage")
    ax.legend()
    savefig(fig, "cat_topk_coverage.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, c, unit in zip(axes, ("duration", "packets", "bytes"), ("s", "packets", "bytes")):
        v = f[c]["value"].to_numpy().astype(np.float64)
        w = f[c]["n"].to_numpy()
        pos = v > 0
        bins = np.logspace(0, np.log10(max(v.max(), 10)), 60)
        ax.hist(v[pos], bins=bins, weights=w[pos])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(f"{c} ({unit}, log; zeros excluded: {100 * w[~pos].sum() / w.sum():.1f}%)")
        ax.set_ylabel("flows (log)")
        ax.set_title(f"flows.{c}")
    savefig(fig, "cat_flows_numeric_hist.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    tp = top_ports.filter(pl.col("column") == "dst_port").head(25)
    ax.bar(tp["port"].to_list(), tp["n"].to_list())
    ax.set_yscale("log")
    ax.set_xlabel("destination port (numeric only)")
    ax.set_ylabel("flows (log)")
    ax.set_title("Top 25 numeric destination ports")
    plt.setp(ax.get_xticklabels(), rotation=60)
    savefig(fig, "cat_flows_top_ports.png")
    print("[categorical] done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
