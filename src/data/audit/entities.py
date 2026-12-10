"""3.2 Entities: users, domains, computers, processes; special accounts; cross-source overlap.

All auth aggregation is done day by day; per-day count frames are combined afterwards.

Outputs
  reports/audit/entities.json
  reports/audit/entity_overlap.csv          |A ∩ B| and % of A, all days and days 0-36
  reports/audit/top_computers.csv, top_users.csv, top_processes.csv, top_nonU_users.csv
  reports/figures/audit/rank_freq_*.png
  data/audit_cache/auth_edges.parquet        (src_comp, dst_comp, n, n_0_36, tmin) -- reused by 3.5
  data/audit_cache/computer_events.parquet   (source, comp, n, n_0_36)              -- reused by 3.5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.data.audit_utils import (ALL_SOURCES, AUDIT_DIR, CACHE_DIR, EVENT_SOURCES, collect,  # noqa: E402
                                  combine_counts, iter_days, plt_setup, save_csv, save_json,
                                  savefig, scan, should_skip, user_part, domain_part)

OUT_JSON = AUDIT_DIR / "entities.json"
OUT_OVERLAP = AUDIT_DIR / "entity_overlap.csv"
EDGES_CACHE = CACHE_DIR / "auth_edges.parquet"
COMP_CACHE = CACHE_DIR / "computer_events.parquet"
SPECIAL = ["ANONYMOUS LOGON", "SYSTEM", "LOCAL SERVICE", "NETWORK SERVICE"]
LATE = 37  # first day without flows coverage window (days 0-36 = flows period)


def vc(lf: pl.LazyFrame, col: str, day: int, alias: str = "value") -> pl.LazyFrame:
    return (lf.group_by(pl.col(col).alias(alias)).agg(pl.len().cast(pl.Int64).alias("n"))
            .with_columns(pl.lit(day).alias("day")))


def by_day_counts(frames: list[pl.DataFrame], key: str = "value") -> tuple[pl.DataFrame, pl.DataFrame]:
    """(all days, days 0-36) combined counts from per-day frames with a 'day' column."""
    df = pl.concat(frames, how="vertical_relaxed")
    all_ = df.group_by(key).agg(pl.col("n").sum()).sort("n", descending=True)
    early = df.filter(pl.col("day") < LATE).group_by(key).agg(pl.col("n").sum()).sort("n", descending=True)
    return all_, early


def user_category() -> pl.Expr:
    u = pl.col("user")
    return (pl.when(u.str.ends_with("$")).then(pl.lit("machine_account($)"))
            .when(u.is_in(SPECIAL)).then(u)
            .when(u.str.contains(r"^U\d+$")).then(pl.lit("U<number>"))
            .otherwise(pl.lit("other")))


def user_table(counts: pl.DataFrame, field: str) -> pl.DataFrame:
    """counts: (value=user@domain, n) -> adds user, domain, category."""
    return (counts.rename({"value": "user_domain"})
            .with_columns(user_part("user_domain").alias("user"), domain_part("user_domain").alias("domain"))
            .with_columns(pl.col("user").fill_null(pl.col("user_domain")))
            .with_columns(user_category().alias("category"), pl.lit(field).alias("field")))


def main(force: bool = False) -> None:
    outs = [OUT_JSON, OUT_OVERLAP, EDGES_CACHE, COMP_CACHE]
    if should_skip(outs, force, "entities"):
        return

    # ------------------------------------------------------------------ auth (day by day)
    acc: dict[str, list[pl.DataFrame]] = {k: [] for k in
                                          ["src_user", "dst_user", "src_comp", "dst_comp", "self"]}
    edges = None
    for d, lf in iter_days("auth", desc="entities"):
        q = [vc(lf, "src_user", d), vc(lf, "dst_user", d), vc(lf, "src_comp", d), vc(lf, "dst_comp", d),
             vc(lf.filter(pl.col("src_comp") == pl.col("dst_comp")), "src_comp", d),
             lf.group_by("src_comp", "dst_comp").agg(pl.len().cast(pl.Int64).alias("n"), pl.col("time").min().alias("tmin"))]
        res = pl.collect_all(q, engine="streaming")
        for k, r in zip(["src_user", "dst_user", "src_comp", "dst_comp", "self"], res[:5]):
            acc[k].append(r)
        e = (res[5].with_columns(pl.when(pl.lit(d < LATE)).then(pl.col("n")).otherwise(0).alias("n_0_36"))
             .select("src_comp", "dst_comp", "n", "n_0_36", "tmin"))
        if edges is None:
            edges = e
        else:
            edges = (pl.concat([edges, e], how="vertical_relaxed")
                     .group_by("src_comp", "dst_comp")
                     .agg(pl.col("n").sum(), pl.col("n_0_36").sum(), pl.col("tmin").min()))
    edges = edges.sort("n", descending=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    edges.write_parquet(EDGES_CACHE)

    auth_c = {k: by_day_counts(v) for k, v in acc.items()}   # k -> (all, early)

    def auth_comp_events(i: int) -> pl.DataFrame:
        s, t, sl = auth_c["src_comp"][i], auth_c["dst_comp"][i], auth_c["self"][i]
        return (pl.concat([s, t, sl.with_columns(-pl.col("n"))])
                .group_by("value").agg(pl.col("n").sum()).sort("n", descending=True))
    auth_comp = [auth_comp_events(0), auth_comp_events(1)]   # events involving comp (src or dst)

    # ------------------------------------------------------------------ other sources
    other: dict[str, dict[str, tuple[pl.DataFrame, pl.DataFrame]]] = {}
    spec = {"proc": ["user", "comp", "proc_name"], "flows": ["src_comp", "dst_comp"],
            "dns": ["src_comp", "resolved_comp"]}
    for s, cols in spec.items():
        frames = {c: [] for c in cols}
        for d, lf in iter_days(s, desc="entities"):
            res = pl.collect_all([vc(lf, c, d) for c in cols], engine="streaming")
            for c, r in zip(cols, res):
                frames[c].append(r)
        other[s] = {c: by_day_counts(f) for c, f in frames.items()}
    rt = collect(scan("redteam"))

    # events per computer (any role) per source, all days and 0-36
    def merge_roles(parts: list[pl.DataFrame]) -> pl.DataFrame:
        return pl.concat(parts).group_by("value").agg(pl.col("n").sum()).sort("n", descending=True)

    comp_events = {"auth": auth_comp}
    comp_events["proc"] = [other["proc"]["comp"][i] for i in (0, 1)]
    # flows/dns: count each event once per role (a host can be both src and dst of a flow)
    comp_events["flows"] = [merge_roles([other["flows"]["src_comp"][i], other["flows"]["dst_comp"][i]]) for i in (0, 1)]
    comp_events["dns"] = [merge_roles([other["dns"]["src_comp"][i], other["dns"]["resolved_comp"][i]]) for i in (0, 1)]
    rt_comp = merge_roles([rt.group_by(pl.col(c).alias("value")).agg(pl.len().cast(pl.Int64).alias("n")) for c in ("src_comp", "dst_comp")])
    rt_comp_early = merge_roles([rt.filter(pl.col("time") < LATE * 86400).group_by(pl.col(c).alias("value")).agg(pl.len().cast(pl.Int64).alias("n")) for c in ("src_comp", "dst_comp")])
    comp_events["redteam"] = [rt_comp, rt_comp_early]

    cache = pl.concat([
        comp_events[s][0].rename({"value": "comp"})
        .join(comp_events[s][1].rename({"value": "comp", "n": "n_0_36"}), on="comp", how="left")
        .with_columns(pl.col("n_0_36").fill_null(0), pl.lit(s).alias("source"))
        .select("source", "comp", "n", "n_0_36")
        for s in ALL_SOURCES])
    cache.write_parquet(COMP_CACHE)

    # ------------------------------------------------------------------ unique counts
    comp_sets = {p: {s: set(comp_events[s][i]["value"].to_list()) for s in ALL_SOURCES}
                 for i, p in enumerate(["all_days", "days_0_36"])}

    users = {
        "auth_src_user": user_table(auth_c["src_user"][0], "auth.src_user"),
        "auth_dst_user": user_table(auth_c["dst_user"][0], "auth.dst_user"),
        "proc_user": user_table(other["proc"]["user"][0], "proc.user"),
        "redteam_user": user_table(rt.group_by(pl.col("user").alias("value")).agg(pl.len().cast(pl.Int64).alias("n")), "redteam.user"),
    }
    all_users = pl.concat([u.select("user_domain", "user", "domain") for u in users.values()]).unique()

    uniq = {
        "users_full(user@domain)": {k: users[k].height for k in users} | {"overall": all_users["user_domain"].n_unique()},
        "user_names(no domain)": {k: users[k]["user"].n_unique() for k in users} | {"overall": all_users["user"].n_unique()},
        "domains": {k: users[k]["domain"].n_unique() for k in users} | {"overall": all_users["domain"].n_unique()},
        "computers": {s: len(comp_sets["all_days"][s]) for s in ALL_SOURCES}
                     | {"overall": len(set().union(*comp_sets["all_days"].values()))},
        "computers_days_0_36": {s: len(comp_sets["days_0_36"][s]) for s in ALL_SOURCES},
        "auth_src_comp": auth_c["src_comp"][0].height, "auth_dst_comp": auth_c["dst_comp"][0].height,
        "flows_src_comp": other["flows"]["src_comp"][0].height, "flows_dst_comp": other["flows"]["dst_comp"][0].height,
        "dns_src_comp": other["dns"]["src_comp"][0].height, "dns_resolved_comp": other["dns"]["resolved_comp"][0].height,
        "processes": other["proc"]["proc_name"][0].height,
        "auth_edges(src,dst)": edges.height,
        "auth_edges_days_0_36": int((edges["n_0_36"] > 0).sum()),
    }
    top_domains = (pl.concat([u.group_by("domain").agg(pl.col("n").sum()).with_columns(pl.lit(k).alias("field"))
                              for k, u in users.items()])
                   .sort("n", descending=True))

    # ------------------------------------------------------------------ special accounts
    special = {}
    for k, u in users.items():
        g = (u.group_by("category").agg(pl.col("n").sum().alias("events"), pl.len().alias("unique_entities"))
             .with_columns((pl.col("events") / pl.col("events").sum()).alias("event_share")).sort("events", descending=True))
        special[k] = {r["category"]: {"events": r["events"], "unique_entities": r["unique_entities"],
                                      "event_share": r["event_share"]} for r in g.iter_rows(named=True)}
    # top 30 user names (domain stripped) that are not U<number>: machine accounts, service accounts, other
    nonU = pl.concat([u.filter(pl.col("category") != "U<number>").group_by("user", "field", "category")
                      .agg(pl.col("n").sum().alias("events"), pl.len().alias("n_domains"))
                      .sort("events", descending=True).head(30) for u in users.values()])
    # user@domain strings whose domain part is literally "?" (embedded '?', not converted to null)
    qdom = {k: {"events": int(u.filter(pl.col("domain") == "?")["n"].sum()),
                "unique": int((u["domain"] == "?").sum())} for k, u in users.items()}
    other_users = pl.concat([u.filter(pl.col("category") == "other").select("field", "user_domain", "n") for u in users.values()])
    save_csv(nonU, AUDIT_DIR / "top_nonU_users.csv")

    # ------------------------------------------------------------------ overlap
    rows = []
    for period, sets in comp_sets.items():
        for a in ALL_SOURCES:
            for b in ALL_SOURCES:
                inter = len(sets[a] & sets[b])
                rows.append({"period": period, "A": a, "B": b, "size_A": len(sets[a]), "size_B": len(sets[b]),
                             "intersection": inter, "pct_of_A": 100.0 * inter / len(sets[a]) if sets[a] else None})
    save_csv(pl.DataFrame(rows), OUT_OVERLAP)

    in_all4 = {p: len(set.intersection(*[sets[s] for s in EVENT_SOURCES])) for p, sets in comp_sets.items()}

    # event-weighted: share of auth events whose src / dst / both / either computer is in X
    weighted = {}
    for period, ncol in [("all_days", "n"), ("days_0_36", "n_0_36")]:
        sets = comp_sets[period]
        e = edges.select("src_comp", "dst_comp", pl.col(ncol).alias("w")).filter(pl.col("w") > 0)
        tot = e["w"].sum()
        targets = {"proc": sets["proc"], "flows": sets["flows"], "dns": sets["dns"],
                   "proc&flows&dns": sets["proc"] & sets["flows"] & sets["dns"]}
        weighted[period] = {"auth_events": int(tot)}
        for name, X in targets.items():
            xs = list(X)
            r = e.select(
                (pl.col("w").filter(pl.col("src_comp").is_in(xs)).sum() / tot).alias("src_in"),
                (pl.col("w").filter(pl.col("dst_comp").is_in(xs)).sum() / tot).alias("dst_in"),
                (pl.col("w").filter(pl.col("src_comp").is_in(xs) & pl.col("dst_comp").is_in(xs)).sum() / tot).alias("both_in"),
                (pl.col("w").filter(pl.col("src_comp").is_in(xs) | pl.col("dst_comp").is_in(xs)).sum() / tot).alias("either_in"),
            ).row(0, named=True)
            weighted[period][name] = r

    # ------------------------------------------------------------------ top tables
    top_comp = pl.concat([comp_events[s][0].head(20).rename({"value": "computer"})
                          .with_columns(pl.lit(s).alias("source"), pl.int_range(1, 21).alias("rank"))
                          for s in EVENT_SOURCES]).select("source", "rank", "computer", "n")
    save_csv(top_comp, AUDIT_DIR / "top_computers.csv")
    top_users = pl.concat([u.sort("n", descending=True).head(20).with_columns(pl.int_range(1, 21).alias("rank"))
                           .select("field", "rank", "user_domain", "category", "n") for k, u in users.items() if k != "redteam_user"])
    save_csv(top_users, AUDIT_DIR / "top_users.csv")
    procs = other["proc"]["proc_name"][0]
    save_csv(procs.head(20).rename({"value": "proc_name"}).with_columns(pl.int_range(1, 21).alias("rank"),
             (pl.col("n") / procs["n"].sum()).alias("share")), AUDIT_DIR / "top_processes.csv")

    def heavy(df: pl.DataFrame) -> dict:
        n = df["n"]
        tot = n.sum()
        srt = n.sort(descending=True).to_numpy()
        k1 = max(1, int(len(srt) * 0.01))
        return {"unique": df.height, "events": int(tot), "max": int(srt[0]), "median": float(n.median()),
                "top1pct_share": float(srt[:k1].sum() / tot), "top10_share": float(srt[:10].sum() / tot)}

    out = {
        "unique_counts": uniq,
        "special_accounts": special,
        "users_with_domain_question_mark": qdom,
        "other_category_users": other_users.to_dicts(),
        "top_domains": top_domains.head(30).to_dicts(),
        "computers_in_all4_event_sources": in_all4,
        "auth_event_weighted_coverage": weighted,
        "heavy_tail": {
            "events_per_computer": {s: heavy(comp_events[s][0]) for s in EVENT_SOURCES},
            "events_per_user_auth_src": heavy(users["auth_src_user"]),
            "events_per_user_proc": heavy(users["proc_user"]),
            "events_per_process": heavy(procs),
        },
        "notes": ["auth events per computer = src + dst - self-loop (each event counted once per computer)",
                  "flows/dns events per computer count a host once per role (src and dst/resolved)",
                  "user = part before the last '@', domain = part after it"],
    }
    save_json(out, OUT_JSON)

    # ------------------------------------------------------------------ figures
    plt = plt_setup()
    import numpy as np

    def rank_plot(series: dict[str, pl.DataFrame], title: str, fname: str, xlabel: str):
        fig, ax = plt.subplots(figsize=(7, 5))
        for name, df in series.items():
            y = np.sort(df["n"].to_numpy())[::-1]
            ax.loglog(np.arange(1, len(y) + 1), y, label=f"{name} (n={len(y):,})", lw=1.2)
        ax.set_xlabel(f"rank of {xlabel} (log)")
        ax.set_ylabel("events (log)")
        ax.set_title(title)
        ax.legend()
        savefig(fig, fname)

    rank_plot({s: comp_events[s][0] for s in EVENT_SOURCES}, "Rank-frequency: events per computer", "rank_freq_computers.png", "computer")
    rank_plot({"auth src_user": users["auth_src_user"], "auth dst_user": users["auth_dst_user"], "proc user": users["proc_user"]},
              "Rank-frequency: events per user@domain", "rank_freq_users.png", "user")
    rank_plot({"proc_name": procs}, "Rank-frequency: events per process name", "rank_freq_processes.png", "process")
    print("[entities] done:", {k: v for k, v in uniq.items() if not isinstance(v, dict)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
