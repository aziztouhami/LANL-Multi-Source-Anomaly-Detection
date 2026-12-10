"""Step 5.3: drift of the train-fitted artifacts across days 0-36 (documents the regime changes).

Per day: proc / dns OOV rate, auth cold-start rate (computer never seen in train) as src / dst, new-edge rate
(non-self-loop auth edges never seen in train), flows dst-port-bucket shares, and truncation rates (proc host-hours
> 128 events, dns host-hours > 32 lookups). This step only APPLIES train-fitted artifacts (no fitting), so it may
read every day. Red-team data is not read.

Outputs: reports/prep/drift_daily.csv, drift_parts.csv, drift_ports_daily.csv; reports/figures/prep/drift_*.png

    python src/data/drift_report.py [--force]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.prep_utils import (DEBUG_DAYS, REPORT_DIR, ROOT, SPLITS, VOCAB_DIR, check_split_hash, clean_day,  # noqa: E402
                                 load_json, make_logger, save_json)

DAYS = list(range(0, 37))
PARTS = ["train", "val", "test_T1", "test_T2", "quiet"]
COLORS = {"train": "#4C9F70", "val": "#E1A33B", "test_T1": "#4C78A8", "test_T2": "#9E7BC4", "quiet": "#B0B0B0"}
FIG = ROOT / "reports" / "figures" / ("prep_debug" if DEBUG_DAYS else "prep")   # == paths.FIG_PREP in a debug run
L_PROC, L_DNS = 128, 32
RATES = {  # rate name -> (numerator, denominator)
    "proc_oov_rate": ("proc_oov", "proc_events"), "dns_oov_rate": ("dns_oov", "dns_events"),
    "auth_cold_src_rate": ("auth_cold_src", "auth_events"), "auth_cold_dst_rate": ("auth_cold_dst", "auth_events"),
    "auth_cold_src_rate_authonly": ("auth_cold_src_a", "auth_events"), "auth_cold_dst_rate_authonly": ("auth_cold_dst_a", "auth_events"),
    "new_edge_event_rate": ("new_edge_events", "nonself_events"), "new_edge_distinct_rate": ("new_edges", "distinct_edges"),
    "proc_trunc_rate": ("proc_hh_gt", "proc_host_hours"), "dns_trunc_rate": ("dns_hh_gt", "dns_host_hours"),
}


def part_of_day(d: int) -> str | None:
    for p in PARTS:
        v = SPLITS["parts"][p]
        if v["start_hour"] <= d * 24 < v["end_hour"]:
            return p
    return None


def scan(src: str, d: int) -> pl.LazyFrame | None:
    p = clean_day(src, d)
    return pl.scan_parquet(str(p)) if p.exists() else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = REPORT_DIR / "drift_daily.csv"
    if out.exists() and not args.force:
        print(f"[drift_report] {out} exists -> skipping (use --force)")
        return 0
    log = make_logger("drift_report")
    meta = load_json(VOCAB_DIR / "vocab_meta.json")
    check_split_hash(meta, "data/vocab")
    t0 = time.time()
    proc_ids = pl.read_parquet(VOCAB_DIR / "proc_vocab.parquet")["proc_id"].to_list()
    dns_ids = pl.read_parquet(VOCAB_DIR / "dns_vocab.parquet")["resolved_comp"].to_list()
    act = pl.read_parquet(VOCAB_DIR / "train_activity.parquet")
    seen = act.filter(pl.col("seen_in_train"))["comp_id"].to_list()
    seen_a = act.filter(pl.col("seen_in_train_auth"))["comp_id"].to_list()
    tedges = pl.read_parquet(VOCAB_DIR / "train_edges.parquet").select("src_comp", "dst_comp").with_columns(pl.lit(True).alias("in_train"))
    bmap = pl.read_parquet(VOCAB_DIR / "port_bucket_map.parquet").select(pl.col("port_id").alias("dst_port_id"), "bucket")
    buckets = load_json(VOCAB_DIR / "port_buckets.json")["buckets"]

    days = DAYS[:DEBUG_DAYS] if DEBUG_DAYS else DAYS
    rows, port_rows = [], []
    for d in days:
        r = {"day": d, "part": part_of_day(d)}
        lf = scan("proc", d)
        if lf is not None:
            x = lf.select(pl.len().alias("proc_events"), (~pl.col("proc_id").is_in(proc_ids)).sum().alias("proc_oov")).collect()
            hh = lf.group_by("comp", "hour").agg(pl.len().alias("n")).select(
                pl.len().alias("proc_host_hours"), (pl.col("n") > L_PROC).sum().alias("proc_hh_gt")).collect()
            r |= x.row(0, named=True) | hh.row(0, named=True)
        lf = scan("dns", d)
        if lf is not None:
            x = lf.select(pl.len().alias("dns_events"), (~pl.col("resolved_comp").is_in(dns_ids)).sum().alias("dns_oov")).collect()
            hh = lf.group_by("src_comp", "hour").agg(pl.len().alias("n")).select(
                pl.len().alias("dns_host_hours"), (pl.col("n") > L_DNS).sum().alias("dns_hh_gt")).collect()
            r |= x.row(0, named=True) | hh.row(0, named=True)
        lf = scan("auth", d)
        if lf is not None:
            x = lf.select(pl.len().alias("auth_events"),
                          (~pl.col("src_comp").is_in(seen)).sum().alias("auth_cold_src"),
                          (~pl.col("dst_comp").is_in(seen)).sum().alias("auth_cold_dst"),
                          (~pl.col("src_comp").is_in(seen_a)).sum().alias("auth_cold_src_a"),
                          (~pl.col("dst_comp").is_in(seen_a)).sum().alias("auth_cold_dst_a")).collect(engine="streaming")
            e = (lf.filter(~pl.col("is_self_loop")).group_by("src_comp", "dst_comp").agg(pl.len().alias("n"))
                 .join(tedges.lazy(), on=["src_comp", "dst_comp"], how="left").collect(engine="streaming"))
            new = e.filter(pl.col("in_train").is_null())
            r |= x.row(0, named=True) | {"nonself_events": int(e["n"].sum()), "new_edge_events": int(new["n"].sum()),
                                         "distinct_edges": e.height, "new_edges": new.height}
        lf = scan("flows", d)
        if lf is not None:
            pc = (lf.group_by("dst_port_id").agg(pl.len().alias("n")).collect()
                  .join(bmap, on="dst_port_id").group_by("bucket").agg(pl.col("n").sum()))
            tot = pc["n"].sum()
            for b in buckets:
                v = pc.filter(pl.col("bucket") == b["bucket"])["n"].sum()
                port_rows.append({"day": d, "part": r["part"], "bucket": b["bucket"], "flows": int(v), "share": v / tot if tot else 0.0})
            r["flows_events"] = int(tot)
        rows.append(r)
        log.info(f"day {d:02d} done ({time.time() - t0:.0f}s)")

    daily = pl.DataFrame(rows, infer_schema_length=None)
    for name, (num, den) in RATES.items():
        if num in daily.columns:
            daily = daily.with_columns((pl.col(num) / pl.col(den)).alias(name))
    daily.write_csv(out)
    agg_cols = sorted({c for nd in RATES.values() for c in nd if c in daily.columns})
    parts = daily.group_by("part").agg([pl.col(c).sum() for c in agg_cols] + [pl.len().alias("days")])
    for name, (num, den) in RATES.items():
        if num in parts.columns:
            parts = parts.with_columns((pl.col(num) / pl.col(den)).alias(name))
    parts = parts.with_columns(pl.col("part").replace_strict({p: i for i, p in enumerate(PARTS)}, default=99).alias("_o")).sort("_o").drop("_o")
    parts.write_csv(REPORT_DIR / "drift_parts.csv")
    ports = pl.DataFrame(port_rows)
    ports.write_csv(REPORT_DIR / "drift_ports_daily.csv")
    port_parts = (ports.group_by("part", "bucket").agg(pl.col("flows").sum())
                  .with_columns((pl.col("flows") / pl.col("flows").sum().over("part")).alias("share")))
    port_parts.write_csv(REPORT_DIR / "drift_ports_parts.csv")
    save_json({"split_hash": meta["split_hash"], "days": days, "elapsed_sec": round(time.time() - t0, 1)},
              REPORT_DIR / "drift_meta.json")

    # ------------------------------------------------------------------ figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)

    def shade(ax):
        for p, c in COLORS.items():
            v = SPLITS["parts"][p]
            ax.axvspan(v["start_hour"] / 24, v["end_hour"] / 24, color=c, alpha=0.18, label=p)
        ax.set_xlim(0, 37)
        ax.grid(alpha=0.3)

    x = daily["day"].to_numpy() + 0.5
    for fname, title, series, ylabel in [
        ("drift_oov.png", "Out-of-vocabulary rate per day (train-fitted vocabularies)",
         ["proc_oov_rate", "dns_oov_rate"], "share of events mapped to UNK (%)"),
        ("drift_coldstart.png", "Cold-start and new-edge rates per day (auth)",
         ["auth_cold_src_rate", "auth_cold_dst_rate", "new_edge_event_rate", "new_edge_distinct_rate"], "share (%)"),
        ("drift_truncation.png", "Truncation rate per day (host-hours longer than the sequence length)",
         ["proc_trunc_rate", "dns_trunc_rate"], "share of host-hours truncated (%)"),
    ]:
        fig, ax = plt.subplots(figsize=(12, 4.2))
        shade(ax)
        for s in series:
            if s in daily.columns:
                ax.plot(x, 100 * daily[s].to_numpy(), marker="o", ms=3, label=s)
        ax.set_xlabel("day (centre of day)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8, ncol=3)
        fig.tight_layout()
        fig.savefig(FIG / fname, dpi=150)
        plt.close(fig)

    if ports.height:
        fig, ax = plt.subplots(figsize=(12, 4.8))
        shade(ax)
        piv = ports.pivot(on="bucket", index="day", values="share").sort("day").fill_null(0)
        bottom = np.zeros(piv.height)
        cmap = plt.get_cmap("tab20")
        for i, b in enumerate(bk["bucket"] for bk in buckets):
            if b in piv.columns:
                v = piv[b].to_numpy()
                ax.bar(piv["day"].to_numpy() + 0.5, 100 * v, bottom=100 * bottom, width=0.9, color=cmap(i % 20), label=b)
                bottom += v
        ax.set_xlabel("day"); ax.set_ylabel("share of flows (%)"); ax.set_ylim(0, 100)
        ax.set_title("Flows dst-port bucket distribution per day (days without flows are empty)")
        ax.legend(fontsize=7, ncol=7, loc="lower left")
        fig.tight_layout()
        fig.savefig(FIG / "drift_port_buckets.png", dpi=150)
        plt.close(fig)
    log.info(f"done in {time.time() - t0:.0f}s")
    with pl.Config(tbl_cols=-1, tbl_width_chars=250):
        print(parts.select("part", "days", *[c for c in RATES if c in parts.columns]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
