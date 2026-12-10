"""Auto-generate reports/audit/audit_findings.md from the Step-3 json/csv outputs.

Every number in the file is read from (or computed from) an output of 3.1-3.6.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.data.audit_utils import AUDIT_DIR, EVENT_SOURCES, load_json  # noqa: E402

OUT = AUDIT_DIR / "audit_findings.md"
BASELINE_DAYS = range(0, 14)   # reference window for volume-regime detection
LOW, HIGH = 0.25, 4.0          # a day is "off-regime" if its volume is <25% or >4x the baseline median


def n(x) -> str:
    return f"{int(x):,}"


def p(x, d=1) -> str:
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def f(x, d=1) -> str:
    return f"{x:,.{d}f}"


def md_table(df: pl.DataFrame) -> str:
    cols = df.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.iter_rows():
        lines.append("| " + " | ".join(f"{v:,}" if isinstance(v, int) else (f"{v:.3g}" if isinstance(v, float) else str(v))
                                        for v in r) + " |")
    return "\n".join(lines)


def ranges(days: list[int]) -> str:
    if not days:
        return "none"
    out, start, prev = [], days[0], days[0]
    for d in days[1:] + [None]:
        if d is not None and d == prev + 1:
            prev = d
            continue
        out.append(f"{start}" if start == prev else f"{start}-{prev}")
        if d is not None:
            start = prev = d
    return ", ".join(out)


def regime(matrix: pl.DataFrame) -> dict:
    """Per source: baseline median (days 0-13) and days far below / above it."""
    out = {}
    for s in EVENT_SOURCES:
        v = matrix[s].to_numpy()
        base = float(np.median(v[list(BASELINE_DAYS)]))
        ratio = v / base
        out[s] = {"baseline_median": base,
                  "low_days": [int(d) for d in np.nonzero((ratio < LOW) & (v > 0))[0]],
                  "high_days": [int(d) for d in np.nonzero(ratio > HIGH)[0]],
                  "missing_days": [int(d) for d in np.nonzero(v == 0)[0]]}
    return out


def write_findings(timing: dict | None = None) -> Path:
    cov = load_json(AUDIT_DIR / "coverage.json")
    ent = load_json(AUDIT_DIR / "entities.json")
    cat = load_json(AUDIT_DIR / "categorical.json")
    win = load_json(AUDIT_DIR / "window_stats.json")
    rt = load_json(AUDIT_DIR / "redteam.json")
    split = pl.read_csv(AUDIT_DIR / "split_candidates.csv")
    matrix = pl.read_csv(AUDIT_DIR / "coverage_day_source.csv")
    rates = pl.read_csv(AUDIT_DIR / "redteam_match_rates.csv")
    reg = regime(matrix)
    L = []
    w = L.append

    w("# Step 3 — Data audit findings (auto-generated)")
    w(f"_Generated {datetime.now():%Y-%m-%d %H:%M} by `src/data/audit/run_audit.py` from the json/csv files in "
      f"`reports/audit/`. Do not edit by hand. Re-run the audit to refresh._\n")
    if timing:
        w("Script run time (s): " + ", ".join(f"{k} {v}" for k, v in timing.items())
          + f" — total {sum(timing.values()):.0f} s.\n")

    # ------------------------------------------------------------------ coverage
    w("## 1. Temporal coverage")
    w(f"- Days with data (of {cov['n_days']}): " + ", ".join(f"{s} {cov['days_with_data'][s]}" for s in cov["days_with_data"]) + ".")
    for s in EVENT_SOURCES:
        if cov["missing_days"][s]:
            w(f"- {s} has **no data** on days {ranges(cov['missing_days'][s])}.")
    w(f"- Days with all four event sources: **{cov['n_days_all4_sources']}** ({ranges(cov['days_all4_sources'])}).")
    w("- Zero-event hours inside days a source covers: " + ", ".join(f"{s} {v}" for s, v in cov["zero_hours_inside_covered_days"].items()) + ".")
    w(f"- **Volume regime shifts** (day volume <{LOW:.0%} or >{HIGH:.0f}x the source's median over days "
      f"{BASELINE_DAYS.start}-{BASELINE_DAYS.stop - 1}):")
    for s in EVENT_SOURCES:
        r = reg[s]
        w(f"  - {s}: baseline {n(r['baseline_median'])}/day; low days: {ranges(r['low_days'])}; "
          f"high days: {ranges(r['high_days'])}.")
    prof = cov["day_mod7_profile"]["auth"]
    lowk = sorted(range(7), key=lambda k: prof[k])[:2]
    w(f"- Weekly cycle: auth volume is lowest on days with `day % 7` in {lowk} "
      f"({n(prof[lowk[0]])} and {n(prof[lowk[1]])} vs max {n(max(prof))} events/day), consistent with weekends.")
    w(f"- Red-team events lie in hours {cov['redteam_first_hour']}-{cov['redteam_last_hour']} "
      f"(days {rt['days'][0]}-{rt['days'][-1]}, {rt['n_days']} distinct days, {rt['n_hours']} distinct hours).\n")

    # ------------------------------------------------------------------ entities
    u = ent["unique_counts"]
    w("## 2. Entities and cross-source overlap")
    w(f"- Unique computers: " + ", ".join(f"{s} {n(v)}" for s, v in u["computers"].items()) + ".")
    w(f"- Unique user@domain: overall {n(u['users_full(user@domain)']['overall'])}; user names without domain: "
      f"{n(u['user_names(no domain)']['overall'])}; domains: {n(u['domains']['overall'])}.")
    w(f"- Distinct process names: {n(u['processes'])}; distinct auth (src,dst) edges: {n(u['auth_edges(src,dst)'])}.")
    sa = ent["special_accounts"]["auth_src_user"]
    w("- auth.src_user event share by account category: "
      + ", ".join(f"{k} {p(v['event_share'])}" for k, v in sa.items()) + ".")
    pu = ent["special_accounts"]["proc_user"]
    w("- proc.user event share: " + ", ".join(f"{k} {p(v['event_share'])}" for k, v in pu.items()) + ".")
    q = ent["users_with_domain_question_mark"]
    w(f"- user@domain values whose domain is a literal `?` (not converted to null): auth.src_user "
      f"{n(q['auth_src_user']['events'])} events / {n(q['auth_src_user']['unique'])} values.")
    w(f"- Computers present in all 4 event sources: {n(ent['computers_in_all4_event_sources']['all_days'])} (all days), "
      f"{n(ent['computers_in_all4_event_sources']['days_0_36'])} (days 0-36).")
    ew = ent["auth_event_weighted_coverage"]["days_0_36"]
    w("- Event-weighted (days 0-36): share of auth events whose src / dst / both computers appear in X:")
    for k in ("proc", "flows", "dns", "proc&flows&dns"):
        w(f"  - {k}: src {p(ew[k]['src_in'])}, dst {p(ew[k]['dst_in'])}, both {p(ew[k]['both_in'])}, either {p(ew[k]['either_in'])}")
    ht = ent["heavy_tail"]
    w(f"- Heavy tails: top 1% of computers carry {p(ht['events_per_computer']['auth']['top1pct_share'])} of auth "
      f"computer-events (max {n(ht['events_per_computer']['auth']['max'])}, median {n(ht['events_per_computer']['auth']['median'])}); "
      f"process names: median {f(ht['events_per_process']['median'], 0)} events, top 1% carry "
      f"{p(ht['events_per_process']['top1pct_share'])}.\n")

    # ------------------------------------------------------------------ categorical
    a = cat["auth"]
    w("## 3. Field values and missing data")
    nulls_at = {r["auth_orient"]: r["n"] for r in a["crosstab_auth_type_null_vs_auth_orient"] if r["auth_type_null"]}
    tot_at_null = sum(nulls_at.values())
    w(f"- auth_type null = {p(a['value_counts']['auth_type'][0]['share'])} of auth; of these: "
      + ", ".join(f"{k} {p(v / tot_at_null)}" for k, v in sorted(nulls_at.items(), key=lambda kv: -kv[1])) + ". "
      "Missing auth_type is structural (LogOff / Kerberos ticket events), not random.")
    nulls_lt = {r["auth_orient"]: r["n"] for r in a["crosstab_logon_type_null_vs_auth_orient"] if r["logon_type_null"]}
    tot_lt = sum(nulls_lt.values())
    w("- logon_type null by auth_orient: " + ", ".join(f"{k} {p(v / tot_lt)}" for k, v in sorted(nulls_lt.items(), key=lambda kv: -kv[1])) + ".")
    trunc = [r for r in a["value_counts"]["auth_type"] if str(r["value"]).startswith("MICROSOFT_AUTH")
             and r["value"] != "MICROSOFT_AUTHENTICATION_PACKAGE_V1_0"]
    w(f"- auth_type has {a['n_distinct']['auth_type']} distinct values incl. {len(trunc)} **truncated variants** of "
      f"`MICROSOFT_AUTHENTICATION_PACKAGE_V1_0` ({n(sum(r['n'] for r in trunc))} events) -> normalise in cleaning.")
    w(f"- Distinct values: " + ", ".join(f"{k} {v}" for k, v in a["n_distinct"].items()) + ".")
    w(f"- Failure rate: overall {p(a['failure_rate_overall'], 2)}, per day {p(a['failure_rate_per_day']['min'], 2)}-"
      f"{p(a['failure_rate_per_day']['max'], 2)} (max on day {a['failure_rate_per_day']['argmax_day']}).")
    w(f"- Self-loops (src_comp == dst_comp): {p(a['self_loop_share'])} of auth events.")
    pr = cat["proc"]
    w(f"- proc: {n(pr['n_distinct_proc_names'])} process names ({n(pr['proc_names_seen_once'])} seen once); "
      f"top-k coverage " + ", ".join(f"{k.replace('top_', 'k=')} {p(v, 2)}" for k, v in pr["topk_coverage"].items())
      + "; k needed for " + ", ".join(f"{k}: {v}" for k, v in pr["k_for_coverage"].items()) + ".")
    w("- proc start/end: " + ", ".join(f"{r['value']} {p(r['share'])}" for r in pr["start_end"]) + ".")
    fl = cat["flows"]
    w("- flows protocol: " + ", ".join(f"{r['value']} {p(r['share'], 2)}" for r in fl["protocol"]) + ".")
    w(f"- flows ports: dst_port numeric share {p(fl['dst_port']['event_share_numeric'])} "
      f"({fl['dst_port']['distinct_numeric_ports']} numeric values, {n(fl['dst_port']['distinct_N_ports'])} anonymised N-ports); "
      f"src_port numeric share {p(fl['src_port']['event_share_numeric'])}. Top dst ports: "
      + ", ".join(f"{r['port']} ({p(r['share_of_flows'])})" for r in fl["top_numeric_dst_ports"][:8]) + ".")
    for c, s in fl["numeric"].items():
        w(f"- flows.{c}: min {n(s['min'])}, q50 {f(s['q50'], 0)}, q95 {f(s['q95'], 0)}, q99 {f(s['q99'], 0)}, "
          f"q99.9 {f(s['q99.9'], 0)}, max {n(s['max'])}, zeros {p(s['share_zero'])}, negatives {s['n_negative']}.")
    dn = cat["dns"]
    w(f"- dns: {n(dn['n_distinct_resolved'])} resolved computers; top-k coverage "
      + ", ".join(f"{k.replace('top_', 'k=')} {p(v, 2)}" for k, v in dn["topk_coverage_resolved"].items()) + ".\n")

    # ------------------------------------------------------------------ windows
    ph = win["per_host_hour"]
    w("## 4. Window sizes (hour = time // 3600)")
    w("| per host-hour | period | q50 | q90 | q95 | q99 | q99.9 | max | >64 | >128 | >256 | >512 |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in ("proc", "dns", "flows", "flows_any_role"):
        for per, s in ph[k].items():
            w(f"| {k} | {per} | {f(s['q50'], 0)} | {f(s['q90'], 0)} | {f(s['q95'], 0)} | {f(s['q99'], 0)} | "
              f"{f(s['q99.9'], 0)} | {n(s['max'])} | {p(s['share_gt_64'])} | {p(s['share_gt_128'])} | "
              f"{p(s['share_gt_256'])} | {p(s['share_gt_512'])} |")
    am = ph["flows_active_minutes"]["days_0_36"]
    w(f"\n- flows active minutes per src host-hour: q50 {f(am['q50'], 0)}, q90 {f(am['q90'], 0)}, q99 {f(am['q99'], 0)} (of 60).")
    g = win["auth_hourly_graph"]["all_days"]
    w(f"- auth hourly graph (median hour): {n(g['events']['q50'])} events -> {n(g['unique_edges']['q50'])} unique edges "
      f"over {n(g['nodes']['q50'])} nodes (max {n(g['nodes']['max'])}); aggregation compresses "
      f"{f(win['auth_compression_events_per_edge_overall'])}x. Self-loop events {p(win['auth_self_loop_event_share'])}.")
    od, idg = ph["auth_outdeg"]["all_days"], ph["auth_indeg"]["all_days"]
    w(f"- out-degree per node-hour: q50 {f(od['q50'], 0)}, q99 {f(od['q99'], 0)}, max {n(od['max'])}; "
      f"in-degree: q50 {f(idg['q50'], 0)}, q99 {f(idg['q99'], 0)}, q99.9 {f(idg['q99.9'], 0)}, max {n(idg['max'])} (hub servers).")
    av = win["availability_days_0_36"]
    w(f"- Auth host-hours (days 0-36, {n(av['auth_host_hours'])}) with proc {p(av['share_with_proc'])}, "
      f"flows {p(av['share_with_flows'])}, dns {p(av['share_with_dns'])}. Combinations (P/F/D):")
    for r in av["combinations"]:
        w(f"  - P{'+' if r['proc'] else '-'} F{'+' if r['flows'] else '-'} D{'+' if r['dns'] else '-'}: {p(r['share'])}")
    w("")

    # ------------------------------------------------------------------ red team
    w("## 5. Red-team ground truth (evaluation only)")
    un = rt["unique"]
    w(f"- {rt['n_events']} events, {un['users']} users, {un['src_comps']} source computers, {un['dst_comps']} destination "
      f"computers, {un['pairs']} unique (src,dst) pairs, {rt['self_loops']} self-loops.")
    top = rt["top_src_comps"][0]
    w(f"- Source computer {top['src_comp']} accounts for {top['n']} of {rt['n_events']} events ({p(top['n'] / rt['n_events'])}).")
    w("\nMatching to auth (same src_comp and dst_comp; share of red-team rows with >=1 match):\n")
    piv = rates.pivot(on="user_field", index="tolerance_s", values="match_rate")
    w(md_table(piv))
    w("")
    rows = pl.read_csv(AUDIT_DIR / "redteam_rows.csv")
    unmatched = rows.filter(pl.col("n_either_user_tol3600") == 0)
    from src.utils import paths as _P
    rtp = pl.read_parquet(sorted((_P.PARQUET / "redteam").rglob("*.parquet"))).with_row_index("rt_idx")
    um_pairs = rtp.join(unmatched.select("rt_idx"), on="rt_idx").select("src_comp", "dst_comp").unique()
    edges_path = _P.AUDIT_CACHE / "auth_edges.parquet"
    absent = um_pairs.join(pl.read_parquet(edges_path, columns=["src_comp", "dst_comp"]), on=["src_comp", "dst_comp"], how="anti").height
    w(f"- {unmatched.height} red-team rows match no auth event at any tolerance. They fall on {um_pairs.height} (src,dst) pairs, "
      f"of which {absent} **never occur in auth at all** ({un['pairs'] - rt['pairs_present_in_auth_ever']} of {un['pairs']} red-team "
      f"pairs are absent from auth). These labels cannot be mapped onto auth edges.")
    att = rt["matched_attributes_tol0_src_user"]
    w("- Exact matches (tol 0, user == src_user) attributes: " + "; ".join(
        f"{c}: " + ", ".join(f"{r['value']} {p(r['share_matched'])} (overall {p(r['share_overall'])})" for r in v[:2])
        for c, v in att.items()) + ".")
    nv, npair = rt["novelty_per_row"], rt["novelty_per_unique_pair_at_first_rt_event"]
    w(f"- Novelty: {p(npair['share_never_seen_before'])} of the {npair['n_pairs']} red-team (src,dst) pairs had **never** "
      f"appeared in auth before their first red-team event ({p(npair['share_not_seen_7d'])} not in the previous 7 days, "
      f"{p(npair['share_not_seen_24h'])} not in the previous 24 h). Per red-team row: {p(nv['share_never_seen_before'])} never seen before.")
    cs = rt["cross_source_same_hour_share"]
    w(f"- Same-hour activity of red-team computers: src has proc {p(cs['src_proc'])}, flows {p(cs['src_flows'])}, dns {p(cs['src_dns'])}; "
      f"dst has proc {p(cs['dst_proc'])}, flows {p(cs['dst_flows'])}, dns {p(cs['dst_dns'])}.")
    act = rt["activity_level_auth_percentile"]
    w(f"- Activity percentile (auth events): src computers median p{f(act['src_comp']['percentile_median'], 0)} "
      f"(range p{f(act['src_comp']['percentile_min'], 0)}-p{f(act['src_comp']['percentile_max'], 0)}); "
      f"dst computers median p{f(act['dst_comp']['percentile_median'], 0)}, {p(act['dst_comp']['share_above_p90'])} above p90.\n")

    # ------------------------------------------------------------------ split
    w("## 6. Split candidates (decision: TO BE DECIDED)")
    w(md_table(split.select("candidate", "part", "start_day", "end_day", "hours", "auth_events", "flows_events", "dns_events",
                            "days_with_all4_sources", "redteam_events", "redteam_hours", "redteam_pairs")))
    w("")
    contaminated = split.filter((pl.col("part") == "train") & (pl.col("redteam_events") > 0))["candidate"].to_list()
    empty_val = split.filter((pl.col("part") == "val") & (pl.col("redteam_events") == 0))["candidate"].to_list()
    w(f"- Train windows containing red-team events: {contaminated or 'none'}. "
      f"Validation windows with **no** red-team events: {empty_val or 'none'}.")
    w("")

    # ------------------------------------------------------------------ implications
    w("## 7. Implications for preprocessing (computed facts -> design choices to discuss)")
    pk = pr["k_for_coverage"]
    w(f"- proc vocabulary: k={pk['99%']} covers 99% of events and k={pk['99.9%']} covers 99.9%; map the rest to <UNK>.")
    w(f"- dns vocabulary: k={dn['k_for_coverage']['99%']} covers 99% of lookups.")
    w(f"- Sequence length per host-hour: proc q99 = {f(ph['proc']['all_days']['q99'], 0)} "
      f"({p(ph['proc']['all_days']['share_gt_256'])} of host-hours exceed 256); dns q99 = {f(ph['dns']['all_days']['q99'], 0)}; "
      f"flows q99 = {f(ph['flows']['days_0_36']['q99'], 0)}.")
    w(f"- flows ports: only {fl['dst_port']['distinct_numeric_ports']} numeric dst ports exist; anonymised N-ports "
      f"({p(fl['dst_port']['event_share_N'])} of dst_port values) can share one bucket.")
    w(f"- Flows and DNS change volume regime over time (section 1); per-source availability masks and per-period "
      f"normalisation are needed; flows are usable only on days {ranges([d for d in range(37) if d not in reg['flows']['missing_days'] and d not in reg['flows']['low_days']])}.")
    w(f"- Red-team edges are almost all exact NTLM/Network/LogOn auth events and mostly never-seen-before pairs, so a "
      f"rarity/novelty baseline is a strong reference to beat.")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    return OUT


if __name__ == "__main__":
    print(write_findings(load_json(AUDIT_DIR / "audit_timing.json") if (AUDIT_DIR / "audit_timing.json").exists() else None))
