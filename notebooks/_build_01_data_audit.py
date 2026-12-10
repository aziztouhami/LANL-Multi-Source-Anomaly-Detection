"""Builds notebooks/01_data_audit.ipynb (run from the project root)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _nbtools import Builder  # noqa: E402

B = Builder()
md, code = B.md, B.code

md("""
# 01 — Data audit of the LANL multi-source dataset

**CS495 — Multi-source anomaly detection (Deliverable 2).**

This notebook only **loads** the outputs of the audit scripts (`src/data/audit/*.py`, run with
`python src/data/audit/run_audit.py`). It recomputes nothing heavy. Every number shown here is
read from a file in `reports/audit/`. Numbers inside the interpretation text are generated from those files in code.
""")
code("""
# Setup: imports, project root, display helpers and the audit outputs this notebook reads
import json, os, sys
from pathlib import Path
import polars as pl
from IPython.display import Image, Markdown, display

ROOT = Path.cwd() if (Path.cwd() / "configs").exists() else Path.cwd().parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
AUDIT, FIG = ROOT / "reports" / "audit", ROOT / "reports" / "figures" / "audit"
pl.Config(tbl_rows=60, tbl_cols=30, tbl_width_chars=220, fmt_str_lengths=60, thousands_separator=",")

def load_json(name): return json.loads((AUDIT / name).read_text(encoding="utf-8"))
def show_img(name, width=900): display(Image(filename=str(FIG / name), width=width))
def show_md(text): display(Markdown(text))
def fmt_int(x): return f"{int(x):,}"
def pct(x, d=1): return f"{100*x:.{d}f}%"

from src.data.audit.findings import regime, ranges
cov, ent, cat, win, rt = (load_json(f) for f in ["coverage.json", "entities.json", "categorical.json", "window_stats.json", "redteam.json"])
timing = load_json("audit_timing.json")
show_md("Audit script run times (s): " + ", ".join(f"`{k}` {v}" for k, v in timing.items()))
""")

# 1
md("""
## 1. Dataset and citation

A. D. Kent, *Comprehensive, Multi-Source Cyber-Security Events*, Los Alamos National Laboratory, 2015.
DOI: [10.17021/1179829](https://doi.org/10.17021/1179829).

The dataset covers 58 consecutive days of de-identified events from LANL's corporate network, in five files:

| file | content | columns |
|---|---|---|
| auth | Windows authentication events | time, src_user@domain, dst_user@domain, src_comp, dst_comp, auth_type, logon_type, auth_orient, outcome |
| proc | process start/stop events | time, user@domain, comp, proc_name, start_end |
| flows | network flow events | time, duration, src_comp, src_port, dst_comp, dst_port, protocol, packets, bytes |
| dns | DNS lookups | time, src_comp, resolved_comp |
| redteam | known compromise events (**ground truth, evaluation only**) | time, user@domain, src_comp, dst_comp |

`time` is in seconds from the dataset start (resolution 1 s). We use `day = time // 86400` and
`hour = time // 3600`. `"?"` marks a missing field.
""")

# 2
md("## 2. Raw files and conversion to Parquet (steps 1–2)")
code("""
# Step 1-2 results: raw-file inspection summary and the Parquet conversion table
print((AUDIT / "step1_inspect.txt").read_text(encoding="utf-8").split("=" * 78)[-1])
rows = []
for s in ["auth", "proc", "flows", "dns", "redteam"]:
    st = json.loads((ROOT / "data" / "parquet" / s / "_SUCCESS.json").read_text())
    rows.append({"source": s, "rows": st["rows_written"], "malformed": st["malformed_lines"],
                 "day_min": st["day_min"], "day_max": st["day_max"], "day_partitions": st["n_day_partitions"],
                 "sorted": st["is_sorted"], "parquet_GB": st["parquet_size_gb"], "elapsed_s": st["elapsed_sec"]})
conv = pl.DataFrame(rows); conv
""")
code("""
# Parquet verification report (row counts, schema, first rows vs raw)
print((AUDIT / "verify_parquet.txt").read_text(encoding="utf-8"))""")
code("""
# Conversion verdict computed from the table above
show_md(f"The conversion read every raw line once and wrote **{fmt_int(conv['rows'].sum())}** rows, "
    f"with {fmt_int(conv['malformed'].sum())} malformed lines. Every source was already time-sorted, "
    f"and all verification checks are " + ("**PASS**." if "OVERALL=PASS" in (AUDIT / "verify_parquet.txt").read_text() else "**not all PASS**."))
""")
md("""
**Interpretation.** The Parquet copy is lossless (`"?"` → null is the only change) and was verified against the raw
files. All later steps read only the Parquet files. The raw files are never decompressed to disk.
""")

# 3
md("## 3. Temporal coverage")
code("""
# Day x source coverage heatmap
show_img("coverage_heatmap.png", 520)""")
code("""
# Events per hour per source with red-team hours marked
show_img("coverage_hourly.png")""")
code("""
# Coverage facts: all-four-source days, missing days, volume regime shifts
matrix = pl.read_csv(AUDIT / "coverage_day_source.csv"); reg = regime(matrix)
lines = [f"- Days with all four event sources: **{cov['n_days_all4_sources']}** ({ranges(cov['days_all4_sources'])})."]
for s in ["auth", "proc", "flows", "dns"]:
    r = reg[s]
    lines.append(f"- **{s}**: missing days {ranges(r['missing_days'])}; days below 25% of the day-0–13 median "
                 f"({fmt_int(r['baseline_median'])}/day): {ranges(r['low_days'])}; days above 4×: {ranges(r['high_days'])}.")
lines.append(f"- Zero-event hours inside covered days: " + ", ".join(f"{k} {v}" for k, v in cov['zero_hours_inside_covered_days'].items()) + ".")
lines.append(f"- Red-team events: hours {cov['redteam_first_hour']}–{cov['redteam_last_hour']}, on {rt['n_days']} distinct days.")
show_md("\\n".join(lines))
""")
code("""
# Day x source event-count matrix
matrix""")
md("""
**Interpretation.**
- auth and proc cover all 58 days without gaps and follow a clear daily and weekly (weekend) cycle.
- **flows** and **dns** are not stationary. Flow volume drops sharply in the second half of the flows period and is
  effectively absent after it. DNS volume jumps by an order of magnitude after the shared gap. A model trained on one
  regime will see a different input distribution in another, so the split and the normalisation must take this into account.
- The red-team activity falls entirely in the first half of the dataset, inside the period where flows still exist.
""")

# 4
md("## 4. Entities and cross-source overlap")
code("""
# Unique entity counts per source (users, domains, computers)
u = ent["unique_counts"]
uc = pl.DataFrame([{"entity": k, **{kk: vv for kk, vv in v.items()}} for k, v in u.items() if isinstance(v, dict) and k.startswith(("users", "user_names", "domains"))])
cc = pl.DataFrame([{"period": k, **u[k]} for k in ("computers", "computers_days_0_36")], strict=False)
display(uc); display(cc)
show_md(f"Distinct process names **{fmt_int(u['processes'])}**, distinct auth (src,dst) edges **{fmt_int(u['auth_edges(src,dst)'])}**; "
    f"computers in all four event sources: {fmt_int(ent['computers_in_all4_event_sources']['all_days'])} (all days).")
""")
code("""
# Special accounts and the most frequent non-U<number> user names
sa = pl.DataFrame([{"field": f, "category": c, **v} for f, d in ent["special_accounts"].items() for c, v in d.items()])
display(sa.sort("field", "events", descending=[False, True]))
display(pl.read_csv(AUDIT / "top_nonU_users.csv").filter(pl.col("field") == "auth.src_user").head(15))
q = ent["users_with_domain_question_mark"]["auth_src_user"]
show_md(f"`user@?` values (literal `?` domain, not converted to null): **{fmt_int(q['events'])}** auth.src_user events across {fmt_int(q['unique'])} distinct values.")
""")
code("""
# Computer overlap between sources (unique and event-weighted)
ov = pl.read_csv(AUDIT / "entity_overlap.csv")
for per in ("all_days", "days_0_36"):
    print(per, "— % of row-source computers that also appear in column-source")
    display(ov.filter(pl.col("period") == per).pivot(on="B", index="A", values="pct_of_A").with_columns(pl.exclude("A").round(1)))
ew = ent["auth_event_weighted_coverage"]
show_md("**Event-weighted coverage of auth (share of auth events whose computers appear in X):**")
display(pl.DataFrame([{"period": per, "X": k, **{kk: round(100 * vv, 1) for kk, vv in v.items()}}
                      for per, d in ew.items() for k, v in d.items() if k != "auth_events"]))
""")
code("""
# Rank-frequency plots (heavy tails) for computers, users and processes
show_img("rank_freq_computers.png", 600); show_img("rank_freq_users.png", 600); show_img("rank_freq_processes.png", 600)""")
code("""
# Most active computers (auth) and processes
display(pl.read_csv(AUDIT / "top_computers.csv").filter(pl.col("source") == "auth").head(10)); display(pl.read_csv(AUDIT / "top_processes.csv"))""")
md("""
**Interpretation.**
- Machine accounts (`...$`) produce most of the auth and proc events. Human users (`U<number>`) are a minority of the
  events but most of the identities. Service and anonymous accounts form a small, distinct group.
- Counted by unique computers, the overlap between sources looks weak. Weighted by events, it is much better: most auth
  events involve computers that also appear in proc / flows / dns. The fusion model therefore has multi-source context
  for most of the traffic, but it needs a **missing-source mask** for the rest.
- Every distribution (computers, users, processes) is extremely heavy-tailed. Use log-scaled counts, and frequency-capped
  vocabularies with an `<UNK>` token.
""")

# 5
md("## 5. Field distributions and missing values")
code("""
# Value counts of the auth categorical fields
a = cat["auth"]
for c in ["auth_type", "logon_type", "auth_orient", "outcome"]:
    print(c); display(pl.DataFrame(a["value_counts"][c]).head(12))
""")
code("""
# Missing-value structure: null auth_type / logon_type vs auth_orient
display(pl.DataFrame(a["crosstab_auth_type_null_vs_auth_orient"]))
display(pl.DataFrame(a["crosstab_logon_type_null_vs_auth_orient"]))
trunc = [r for r in a["value_counts"]["auth_type"] if str(r["value"]).startswith("MICROSOFT_AUTH") and r["value"] != "MICROSOFT_AUTHENTICATION_PACKAGE_V1_0"]
show_md(f"- auth_type null **{pct(a['value_counts']['auth_type'][0]['share'])}**; logon_type null "
    f"**{pct([r for r in a['value_counts']['logon_type'] if r['value']=='<null>'][0]['share'])}**.\\n"
    f"- {len(trunc)} truncated variants of `MICROSOFT_AUTHENTICATION_PACKAGE_V1_0` ({fmt_int(sum(r['n'] for r in trunc))} events).\\n"
    f"- Failure rate {pct(a['failure_rate_overall'], 2)} overall (per day {pct(a['failure_rate_per_day']['min'], 2)}–{pct(a['failure_rate_per_day']['max'], 2)}, max on day {a['failure_rate_per_day']['argmax_day']}); "
    f"self-loops {pct(a['self_loop_share'])} of auth events.")
""")
code("""
# Auth field distributions and the daily failure rate
show_img("cat_auth_fields.png"); show_img("cat_auth_failure_per_day.png", 700)""")
code("""
# Vocabulary coverage of process names and DNS targets; port structure
pr, dn, fl = cat["proc"], cat["dns"], cat["flows"]
show_md(f"- proc: {fmt_int(pr['n_distinct_proc_names'])} process names, {fmt_int(pr['proc_names_seen_once'])} seen only once. Top-k coverage: "
    + ", ".join(f"{k} {pct(v, 2)}" for k, v in pr["topk_coverage"].items()) + ". k for coverage: " + ", ".join(f"{k} → {v}" for k, v in pr["k_for_coverage"].items()) + ".\\n"
    f"- dns: {fmt_int(dn['n_distinct_resolved'])} resolved computers. Top-k coverage: " + ", ".join(f"{k} {pct(v, 2)}" for k, v in dn["topk_coverage_resolved"].items()) + ".\\n"
    f"- flows dst_port: {pct(fl['dst_port']['event_share_N'])} anonymised N-ports ({fmt_int(fl['dst_port']['distinct_N_ports'])} distinct), "
    f"{fl['dst_port']['distinct_numeric_ports']} distinct numeric ports.")
show_img("cat_topk_coverage.png", 600)
""")
code("""
# Flow numeric fields (quantiles), protocols and top destination ports
display(pl.DataFrame([{"field": c, **s} for c, s in fl["numeric"].items()]))
display(pl.DataFrame(fl["protocol"]))
display(pl.read_csv(AUDIT / "flows_top_ports.csv").filter(pl.col("column") == "dst_port").head(20))
show_img("cat_flows_numeric_hist.png"); show_img("cat_flows_top_ports.png", 700)
""")
md("""
**Interpretation.**
- Missing values in auth are **structural**. auth_type is null on LogOff and Kerberos ticket (TGS/TGT) events, and
  logon_type is null on ticket/AuthMap events. Treat null as its own category (`<NONE>`), not as noise to impute.
- auth_type contains truncated spellings of the same package name. Normalise them before building the vocabulary.
- A small process vocabulary covers almost all process events, and the long tail (many names seen once) should map to `<UNK>`.
  The same holds for DNS targets.
- Flow durations are mostly zero. Packets and bytes span many orders of magnitude, so use `log1p` features. Ports
  should be bucketed (well-known numeric ports + one anonymised bucket).
""")

# 6
md("## 6. Window sizes per host-hour")
code("""
# Events per host-hour (sizes the sequence lengths)
ph = win["per_host_hour"]
rows = [{"metric": k, "period": per, **{kk: vv for kk, vv in s.items() if kk != "n"}, "host_hours": s["n"]}
        for k in ("proc", "dns", "flows", "flows_any_role") for per, s in ph[k].items()]
display(pl.DataFrame(rows))
show_img("window_host_hour_hist.png")
""")
code("""
# Hourly auth graph size and degree distributions
g = win["auth_hourly_graph"]["all_days"]
display(pl.DataFrame([{"per_hour": k, **v} for k, v in g.items()]))
od, idg = ph["auth_outdeg"]["all_days"], ph["auth_indeg"]["all_days"]
show_md(f"Aggregating events to unique edges compresses auth by **{win['auth_compression_events_per_edge_overall']:.1f}×**. "
    f"Out-degree per node-hour: q50 {od['q50']:.0f}, q99 {od['q99']:.0f}. In-degree: q50 {idg['q50']:.0f}, q99.9 {idg['q99.9']:.0f}, max {fmt_int(idg['max'])} (hub servers).")
show_img("window_auth_hourly_graph.png"); show_img("window_auth_degree.png", 600)
""")
code("""
# Which other sources are present for auth host-hours
av = win["availability_days_0_36"]
display(pl.DataFrame(av["combinations"]))
show_md(f"Of {fmt_int(av['auth_host_hours'])} auth host-hours (days 0–36): proc present {pct(av['share_with_proc'])}, "
    f"flows {pct(av['share_with_flows'])}, dns {pct(av['share_with_dns'])}.")
show_img("window_availability.png", 650)
""")
md("""
**Interpretation.**
- Per host-hour sequences are short at the median and very long in the tail. A fixed sequence length near the q99 value,
  with truncation (or chunking) for the rare very long host-hours, covers almost every window at a manageable cost.
- The hourly auth graph has on the order of ten thousand nodes and tens of thousands of unique edges. That is small enough for a
  full-graph GNN per hour after edge aggregation (count/attributes per edge). A few hub servers have extreme in-degree.
- Most auth host-hours **do not** have all three other sources at the same time. Per-source missing masks are essential,
  and the fusion model must work with any subset.
""")

# 7
md("## 7. Red-team ground truth and matching to auth (evaluation only)")
code("""
# Red-team ground truth: counts per day and timeline
un = rt["unique"]
show_md(f"{rt['n_events']} red-team events, {un['users']} users, {un['src_comps']} source computers, {un['dst_comps']} destination computers, "
    f"{un['pairs']} (src,dst) pairs, days {ranges(rt['days'])}.")
display(pl.read_csv(AUDIT / "redteam_per_day.csv"))
show_img("redteam_timeline.png")
""")
code("""
# Matching red-team rows to auth events at several time tolerances
rates = pl.read_csv(AUDIT / "redteam_match_rates.csv")
display(rates.pivot(on="user_field", index="tolerance_s", values="match_rate"))
display(rates)
show_img("redteam_match_rates.png", 650)
""")
code("""
# Attributes of matched events, novelty, cross-source context and host activity
att = rt["matched_attributes_tol0_src_user"]
display(pl.DataFrame([{"field": c, **r} for c, v in att.items() for r in v]))
nv = rt["novelty_per_unique_pair_at_first_rt_event"]; cs = rt["cross_source_same_hour_share"]; act = rt["activity_level_auth_percentile"]
show_md(f"- **Novelty:** {pct(nv['share_never_seen_before'])} of red-team pairs had never appeared in auth before their first red-team event "
    f"({pct(nv['share_not_seen_7d'])} not in the previous 7 days).\\n"
    f"- **Same-hour context:** src has proc {pct(cs['src_proc'])}, flows {pct(cs['src_flows'])}, dns {pct(cs['src_dns'])}; "
    f"dst has proc {pct(cs['dst_proc'])}, flows {pct(cs['dst_flows'])}, dns {pct(cs['dst_dns'])}.\\n"
    f"- **Activity level:** src computers median auth-activity percentile p{act['src_comp']['percentile_median']:.0f}; "
    f"dst computers median p{act['dst_comp']['percentile_median']:.0f}.")
display(pl.DataFrame(act["src_computers"]))
""")
md("""
**Interpretation.**
- Almost every red-team row corresponds to an auth event with the same timestamp, computers and user, so the labels can
  be mapped exactly onto auth edges. Looser tolerances add other events on the same pair but no new matched rows.
  `src_user` and `dst_user` give the same result because red-team logons use the same account on both sides.
- Matched events are a narrow slice of auth (a single auth_type / logon_type / orientation). Red-team pairs are mostly
  **new edges**. A simple "never seen this edge before" rarity score is therefore a strong baseline that the deep model
  must beat.
- The attack comes from very few, low-activity source hosts that mostly lack proc/dns data. Destination hosts are
  usually busy machines with proc data. Edge scoring must cope with poorly observed source nodes.
""")

# 8
md("## 8. Split candidates")
code("""
# Split candidates (statistics only; the decision is made by the team)
sp = pl.read_csv(AUDIT / "split_candidates.csv")
display(sp.select("candidate", "part", "start_day", "end_day", "hours", "auth_events", "proc_events", "flows_events", "dns_events",
                  "flows_zero_hours", "dns_zero_hours", "days_with_all4_sources", "redteam_events", "redteam_hours", "redteam_pairs"))
contam = sp.filter((pl.col("part") == "train") & (pl.col("redteam_events") > 0))["candidate"].to_list()
noval = sp.filter((pl.col("part") == "val") & (pl.col("redteam_events") == 0))["candidate"].to_list()
show_md(f"- Train parts containing red-team events: {contam}. Val parts with **no** red-team events: {noval}.\\n"
    f"- Quiet period (days 30–36): {fmt_int(sp.filter(pl.col('candidate')=='quiet')['flows_events'][0])} flow events.")
""")
md("""
**Interpretation (facts only — no decision).**
- Only candidate A has an attack-free training window, but it is very short. Every later boundary puts some red-team
  activity in training. That is acceptable for unsupervised training only if those hours are masked or excluded.
- Some validation windows contain no red-team events, so they cannot be used to tune detection thresholds with labels.
- Flows thin out in the later test windows, and DNS changes regime after the gap. Test periods differ in source
  availability from training periods.

### Final split decision: **TO BE DECIDED** (by the team)
""")

# 9
md("## 9. Key findings and implications for preprocessing")
code("""
# Key findings and their implications for preprocessing (from audit_findings.md)
txt = (AUDIT / "audit_findings.md").read_text(encoding="utf-8")
show_md(txt[txt.index("## 7."):])
""")
md("""
**Summary of preprocessing decisions this audit supports** (to be confirmed in Step 4):
1. Normalise truncated auth_type spellings, and keep null auth_type / logon_type as an explicit category.
2. Split `user@domain`. Keep account-type flags (machine `$`, service, anonymous, human `U<n>`) as features.
3. Use frequency-capped vocabularies with `<UNK>` (process names, DNS targets, ports), with sizes taken from the coverage curves above.
4. Use per-host-hour sequence lengths near the q99 values, with truncation, and per-source presence masks.
5. Use `log1p` for counts, bytes and packets, and normalise per source with statistics from the training period only.
6. Choose the chronological split with the source regime changes and the red-team timeline in mind (Section 8).
""")

B.write(Path(__file__).resolve().parent / "01_data_audit.ipynb")
