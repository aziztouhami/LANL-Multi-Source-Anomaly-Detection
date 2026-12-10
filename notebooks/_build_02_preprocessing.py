"""Builds notebooks/02_preprocessing.ipynb. Later steps append sections here.

    python notebooks/_build_02_preprocessing.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocessing.ipynb
"""
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _nbtools import Builder  # noqa: E402

B = Builder()
md, code = B.md, B.code

md("""
# 02 — Preprocessing: scope, split, cleaning and encoding

**CS495 — Multi-source anomaly detection (Deliverable 2).** This notebook only loads saved outputs of the
Step-4 scripts (`src/data/make_splits.py`, `build_mappings.py`, `encode.py`, `verify_clean.py`, `report_rules.py`).
Every number is read from a file. Later preprocessing steps will add sections here.
""")
code("""
# Setup: imports, project root, display helpers and the configs / summaries this notebook reads
import json, os, sys
from pathlib import Path
import numpy as np, polars as pl, yaml
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display

ROOT = Path.cwd() if (Path.cwd() / "configs").exists() else Path.cwd().parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
AUD, PREP, MAP = ROOT / "reports" / "audit", ROOT / "reports" / "prep", ROOT / "data" / "mappings"
FIG = ROOT / "reports" / "figures" / "prep"; FIG.mkdir(parents=True, exist_ok=True)
pl.Config(tbl_rows=60, tbl_cols=30, tbl_width_chars=220, fmt_str_lengths=70, thousands_separator=",")
def load_json(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def show_md(t): display(Markdown(t))
def fmt_int(x): return f"{int(x):,}"
def pct(x, d=1): return f"{100*x:.{d}f}%"

splits = yaml.safe_load((ROOT / "configs" / "splits.yaml").read_text(encoding="utf-8"))
prepcfg = yaml.safe_load((ROOT / "configs" / "prep.yaml").read_text(encoding="utf-8"))
cstats, mstats = load_json(PREP / "clean_stats.json"), load_json(MAP / "mapping_stats.json")
""")

# ------------------------------------------------------------------ 1
md("## 1. Study scope and chronological split")
code("""
# Split table: hours, events per source and red-team raw rows per part
parts = splits["parts"]
tbl = pl.DataFrame([{"part": k, "hours": f"[{v['start_hour']}, {v['end_hour']})", "days": f"{v['start_day']:g}-{v['end_day'] - 1/24:.0f}",
                     "n_hours": v["hours"], **{f"{s}_events": v["events"][s] for s in ("auth", "proc", "flows", "dns")},
                     "flows_zero_hours": v["zero_hours"]["flows"], "redteam_events": v["redteam_events"],
                     "redteam_hours": v["redteam_hours"], "redteam_pairs": v["redteam_pairs"]} for k, v in parts.items()])
display(tbl)
show_md(f"**Candidate {splits['candidate']}**, {splits['interval_convention']}. Study scope: hours "
    f"[{splits['study_scope_hours'][0]}, {splits['study_scope_hours'][1]}).\\n\\n**Label policy:** {splits['labels_policy']}.\\n\\n"
    f"**Rationale.** {splits['rationale']}")
""")
code("""
# Timeline figure: hourly volume per source with the split parts shaded
hc = {s: pl.read_csv(AUD / f"hourly_counts_{s}.csv") for s in ("auth", "flows", "dns")}
rt = pl.read_csv(AUD / "redteam_per_hour.csv")
colors = {"train": "#4C9F70", "val": "#E1A33B", "test_T1": "#4C78A8", "test_T2": "#9E7BC4", "quiet": "#B0B0B0"}
fig, axes = plt.subplots(3, 1, figsize=(14, 8.5), sharex=True)
for ax, s in zip(axes, ("auth", "flows", "dns")):
    h = hc[s].filter(pl.col("hour") < 888)
    ax.plot(h["hour"] / 24, np.where(h["events"] > 0, h["events"], np.nan), lw=0.7, color="black")
    for k, c in colors.items():
        v = parts[k]; ax.axvspan(v["start_hour"] / 24, v["end_hour"] / 24, color=c, alpha=0.25, label=k if s == "auth" else None)
    for hr in rt["hour"]:
        ax.axvline(hr / 24, color="red", lw=0.6, alpha=0.5)
    ax.set_yscale("log"); ax.set_ylabel(f"{s} events / hour (log)"); ax.grid(alpha=0.3)
axes[0].legend(ncol=5, loc="lower right", fontsize=8)
axes[0].set_title("Chronological split (shaded) with red-team hours (red lines); flows/DNS regime changes visible")
axes[-1].set_xlabel("time (days)"); axes[-1].set_xlim(0, 37)
fig.tight_layout(); fig.savefig(FIG / "split_timeline.png", dpi=150); plt.show()
""")
code("""
# Red-team raw rows and flows volume per part
v = parts
show_md(f"- Train holds **{v['train']['redteam_events']}** red-team events ({v['train']['redteam_hours']} hours), val **{v['val']['redteam_events']}**, "
    f"test **{v['test']['redteam_events']}** (T1 {v['test_T1']['redteam_events']}, T2 {v['test_T2']['redteam_events']}). Quiet has {v['quiet']['redteam_events']}.\\n"
    f"- Flows volume: train {fmt_int(v['train']['events']['flows'])}, T1 {fmt_int(v['test_T1']['events']['flows'])}, T2 {fmt_int(v['test_T2']['events']['flows'])} "
    f"({v['test_T2']['zero_hours']['flows']} zero-flow hours in T2); quiet {fmt_int(v['quiet']['events']['flows'])}.")
""")
md("""
**Interpretation.** The split is chronological, so the model never sees the future. Splitting test into T1 and T2
separates how well the model detects attacks from the effect of losing a source: T1 has every source at full volume,
while T2 lacks flows for most of the period and DNS changes behaviour. The red-team events inside train are a known
contamination. Labels are never used for fitting, so they only make training slightly noisier for an unsupervised model.
""")

# ------------------------------------------------------------------ 2
md("## 2. Cleaning rules")
code("""
# Cleaning-rule change counts and the audit finding behind each rule
rules = pl.read_csv(PREP / "cleaning_rules.csv")
display(rules.select("rule", "source", "column", "counter", "count", "share_of_rows"))
desc = rules.select("rule", "description", "audit_finding").unique().sort("rule")
display(desc)
""")
code("""
# auth_type: 29 raw values mapped to the clean values
atm = pl.read_csv(PREP / "auth_type_mapping.csv")
display(atm)
ch = atm.filter(pl.col("changed"))
show_md(f"auth_type: **{atm.height}** raw values → **{atm['clean_value'].n_unique()}** clean values; "
    f"**{fmt_int(ch['events'].sum())}** events changed ({ch.height} raw values remapped, including null → NULL).")
""")
code("""
# Key cleaning counts in words
def cnt(src, key): return cstats["sources"][src]["rule_change_counts"].get(key, 0)
show_md(f"- `C123$@?`-style values → UNKNOWN_DOMAIN: auth src_user {fmt_int(cnt('auth', 'src_user.domain_question_mark->UNKNOWN_DOMAIN'))}, "
    f"dst_user {fmt_int(cnt('auth', 'dst_user.domain_question_mark->UNKNOWN_DOMAIN'))}.\\n"
    f"- Leading '@' stripped: auth src_user {cnt('auth', 'src_user.leading_at_stripped')}, dst_user {cnt('auth', 'dst_user.leading_at_stripped')}.\\n"
    f"- Truncated MICROSOFT_AUTH* → canonical: {fmt_int(cnt('auth', 'auth_type.truncated->MS_PACKAGE'))}; auth_type null → NULL: {fmt_int(cnt('auth', 'auth_type.null->NULL'))}; "
    f"logon_type null → NULL: {fmt_int(cnt('auth', 'logon_type.null->NULL'))}.\\n"
    f"- Self-loops flagged: {fmt_int(cnt('auth', 'is_self_loop.flagged_true'))} ({pct(cnt('auth', 'is_self_loop.flagged_true') / cstats['sources']['auth']['rows_clean'])} of auth rows).")
""")
md("""
**Interpretation.** Every rule follows from an audit finding and changes only how a value is written, never which
rows exist. No row is dropped, nulls are not imputed, and self-loops stay in the data with a flag (they become a node
feature in the graph, not an edge). The original `user@domain` string is kept through `userdom_id`, so the encoding is
lossless apart from the auth_type spelling normalisation.
""")

# ------------------------------------------------------------------ 3
md("## 3. Entity encoding")
code("""
# ID-table sizes, user-category counts and determinism check
sizes = pl.DataFrame([{"table": k, "rows (IDs)": v} for k, v in mstats["sizes"].items()])
display(sizes)
rec = mstats["computers_reconciliation"]
show_md(f"Computers: **{fmt_int(rec['found'])}** vs **{fmt_int(rec['expected_from_audit'])}** expected from the audit → {rec['explanation']}. "
    "Computers seen per source: " + ", ".join(f"{k} {fmt_int(v)}" for k, v in rec["seen_in"].items()) + ".")
display(pl.DataFrame([{"user_category": k, "user_names": v, "user@domain strings": mstats["userdom_category_counts"].get(k, 0)}
                      for k, v in mstats["user_category_counts"].items()]))
det = mstats["deterministic_vs_previous_run"]
show_md("**Determinism** (hash of every table equals the hash from the previous build): "
    + ("all identical ✔" if det and all(det.values()) else f"{det}"))
""")
code("""
# Enum code tables (NULL = code 0)
enums = load_json(MAP / "enums.json")
display(pl.DataFrame([{"enum": k, "code": c, "value": v} for k, m in enums.items() for v, c in m.items()]))
""")
code("""
# Encoded schema per source, duplicates and disk size
sch = pl.DataFrame([{"source": s, "column": c, "dtype": t} for s, d in cstats["sources"].items() for c, t in d["schema"].items()])
display(sch.group_by("source", maintain_order=True).agg(pl.col("column").str.join(", ").alias("columns")))
dup = pl.DataFrame([{"source": s, "rows": d["rows_clean"], "exact_duplicate_rows": d["exact_duplicate_rows"],
                     "duplicate_share": d["exact_duplicate_share"], "clean_GB": d["size_clean_gb"], "raw_parquet_GB": d["size_raw_parquet_gb"],
                     "encode_s": d["encode_elapsed_sec"]} for s, d in cstats["sources"].items()])
display(dup)
show_md(f"Disk: data/clean **{cstats['disk_gb']['clean']:.2f} GB** vs data/parquet **{cstats['disk_gb']['parquet']:.2f} GB**. "
    "Exact duplicates are **reported only** (repeated events are real repeated activity).")
""")
code("""
# Clean-data verification report
print((PREP / "verify_clean.txt").read_text(encoding="utf-8"))""")
md("""
**Interpretation.** Each string entity now has a compact integer ID, and the categorical fields are small int8 codes
with `NULL` as code 0. The clean files keep every row, in time order, and decode back to the cleaned raw values exactly.
The ID tables are built from all data, since they are identifiers, not statistics. Anything frequency-based
(vocabulary cut-offs, normalisation statistics) is fitted on the training period only, in Step 5.
""")

# ------------------------------------------------------------------ 4
md("## 4. Train-only fitting and leakage controls")
code("""
# Leakage controls: train hours, split hash of every artifact, what is fitted where
import hashlib
from src.data.prep_utils import split_hash, TRAIN_START, TRAIN_END
VOC = ROOT / "data" / "vocab"
vmeta = load_json(VOC / "vocab_meta.json")
fyaml = yaml.safe_load((ROOT / "configs" / "features.yaml").read_text(encoding="utf-8"))
cur = split_hash()
show_md(f"- Train hours **[{TRAIN_START}, {TRAIN_END})** (days {vmeta['train_days_read'][0]}–{vmeta['train_days_read'][-1]}). Every fitting function "
    f"calls `assert_train()` first, which raises `LeakageError` if any row has hour ≥ {TRAIN_END}, or if the input has no hour column.\\n"
    f"- Split-config hash (sha256 of `configs/splits.yaml`): `{cur[:16]}…`. Vocab artifacts: `{vmeta['split_hash'][:16]}…` "
    f"({'match ✔' if vmeta['split_hash'] == cur else 'MISMATCH ✘'}); features.yaml: `{fyaml['split_hash'][:16]}…` "
    f"({'match ✔' if fyaml['split_hash'] == cur else 'MISMATCH ✘'}). Step 6 refuses to run if they differ (`check_split_hash`).\\n"
    f"- Vocab created {vmeta['created_utc']}. Deterministic re-run: "
    + ("all hashes identical ✔" if vmeta['deterministic_vs_previous_run'] and all(vmeta['deterministic_vs_previous_run'].values()) else str(vmeta['deterministic_vs_previous_run'])))
display(pl.DataFrame([
    {"artifact": "proc / dns vocabularies", "fitted on": "train", "used for": "token ids, UNK rate"},
    {"artifact": "port buckets", "fitted on": "train", "used for": "flows per-bucket columns"},
    {"artifact": "train_activity / train_edges", "fitted on": "train", "used for": "cold-start / novelty reference, drift"},
    {"artifact": "normalisation mean/std", "fitted on": "train windows (step 6)", "used for": "feature scaling"},
    {"artifact": "ID tables (step 4)", "fitted on": "all data (identifiers only)", "used for": "integer encoding"},
    {"artifact": "red-team labels", "fitted on": "never", "used for": "evaluation only"}]))
""")
md("""
**Interpretation.** Leakage is prevented by code, not by convention. Every fitting function checks its input hours
before computing anything, and a unit test shows that a single validation row makes it fail. Every fitted artifact
records the hash of the split config it was fitted under, so changing the split without refitting stops the pipeline.
""")

# ------------------------------------------------------------------ 5
md("## 5. Vocabularies and port buckets")
code("""
# Vocabulary sizes, train coverage and the proc vocabulary
rows = []
for s in ("proc", "dns"):
    m = vmeta[s]
    rows.append({"vocab": s, "K (real tokens)": m["K"], "size incl. specials": m["vocab_size_with_specials"],
                 "train coverage": round(100 * m["train_coverage"], 3), "distinct in train": m["distinct_in_train"],
                 "below min count": m["below_min_count"], "target reached": m["coverage_target_reached"], "capped": m["capped"]})
display(pl.DataFrame(rows))
show_md(f"Rule: K = smallest k covering ≥ {100*vmeta['proc']['coverage_target']:.1f}% of train events among names with ≥ {vmeta['proc']['min_count']} "
    f"train events, capped at {vmeta['proc']['max_size']}. Special tokens: {vmeta['special_tokens']} (real tokens start at {vmeta['first_real_token']}).")
display(pl.read_parquet(VOC / "proc_vocab.parquet").head(10))
""")
code("""
# Port buckets with train shares, and train activity tables
pb = load_json(VOC / "port_buckets.json")["buckets"]
display(pl.DataFrame([{"idx": b["bucket_idx"], "bucket": b["bucket"], "train share dst %": round(100 * b["train_share_dst"], 2),
                       "train share src %": round(100 * b["train_share_src"], 2)} for b in pb]))
bm = pl.read_parquet(VOC / "port_bucket_map.parquet")
show_md(f"Port-bucket map covers **{fmt_int(bm.height)}** port_ids (all ports in the mapping table: {fmt_int(vmeta['ports_in_mapping_table'])}).")
ta = pl.read_parquet(VOC / "train_activity.parquet"); te = pl.read_parquet(VOC / "train_edges.parquet")
show_md(f"Train activity: {fmt_int(ta['seen_in_train'].sum())} of {fmt_int(ta.height)} computers active in train "
    f"({fmt_int(ta['seen_in_train_auth'].sum())} in auth); {fmt_int(te.height)} distinct non-self-loop auth edges carrying {fmt_int(te['n_events'].sum())} train events.")
""")
md("""
**Interpretation.** A few hundred process names and DNS targets cover 99.5% of train events. The long tail maps to
`UNK`, and the share of UNK tokens becomes a drift signal in its own right. A handful of numeric service ports carry
most non-anonymised traffic, and the anonymised N-ports dominate overall, so a compact bucket set preserves the
traffic structure with a small, fixed width.
""")

# ------------------------------------------------------------------ 6
md("## 6. Feature specification (`configs/features.yaml`)")
code("""
# Feature-contract dimensions per block
from src.data.feature_spec import FeatureSpec
fs = FeatureSpec()
dims = fs.dims()
display(pl.DataFrame([{"block": k, "dimension": v} for k, v in dims.items()]))
show_md(f"Sequences: proc {fyaml['proc']['sequence']['length']} tokens + CLS = {dims['proc_seq_positions']} positions × {dims['proc_seq_channels']} channels; "
    f"dns {fyaml['dns']['sequence']['length']} + CLS = {dims['dns_seq_positions']}. Flows: {dims['flows_bins']} one-minute bins × {dims['flows_bin']} features. "
    f"Truncation: {fyaml['proc']['sequence']['truncation']['rule']}.")
""")
code("""
# Every feature of every block (name, transform, description)
tab = pl.DataFrame(fs.table())
for b in ("edge", "node", "flows_bin", "proc_scalars", "dns_scalars", "flows_scalars", "masks", "time"):
    print(f"--- {b} ({fs.dim(b)})"); display(tab.filter(pl.col("block") == b).drop("block"))
""")
md("""
**Interpretation.** The contract fixes every tensor column, its order and its transform before any window is built,
so step 6 and the model code cannot disagree about shapes. Masks separate a host that is silent (`host_has_*` = 0)
from a source that is missing for the whole hour (`source_available_*` = 0). This matters because flows disappear
in the test period. Prior-hour counters are computed causally, using only earlier hours.
""")

# ------------------------------------------------------------------ 7
md("## 7. Drift across splits")
code("""
# Drift rates per part and the drift figures
dp = pl.read_csv(PREP / "drift_parts.csv")
rate_cols = [c for c in dp.columns if c.endswith("_rate") or c.endswith("_rate_authonly")]
display(dp.select("part", "days", *[pl.col(c).mul(100).round(2).alias(c + " %") for c in rate_cols]))
FP = ROOT / "reports" / "figures" / "prep"
for f in ("drift_oov.png", "drift_coldstart.png", "drift_truncation.png", "drift_port_buckets.png"):
    display(Image(filename=str(FP / f), width=950))
""")
code("""
# Drift numbers in words
r = {row["part"]: row for row in dp.iter_rows(named=True)}
def part_rate(part, c): return pct(r[part][c], 2) if part in r and r[part][c] is not None else "n/a"
dd = pl.read_csv(PREP / "drift_daily.csv")
peak_oov = dd.sort("proc_oov_rate", descending=True, nulls_last=True).row(0, named=True)
pp = pl.read_csv(PREP / "drift_ports_parts.csv")
anon = {row["part"]: row["share"] for row in pp.filter(pl.col("bucket") == "ANON").iter_rows(named=True)}
show_md(f"- proc OOV: train {part_rate('train','proc_oov_rate')}, val {part_rate('val','proc_oov_rate')}, T1 {part_rate('test_T1','proc_oov_rate')}, "
    f"T2 {part_rate('test_T2','proc_oov_rate')}, quiet {part_rate('quiet','proc_oov_rate')} (peak day {peak_oov['day']}: {pct(peak_oov['proc_oov_rate'], 1)}).\\n"
    f"- dns OOV: train {part_rate('train','dns_oov_rate')}, val {part_rate('val','dns_oov_rate')}, T1 {part_rate('test_T1','dns_oov_rate')}, T2 {part_rate('test_T2','dns_oov_rate')}, quiet {part_rate('quiet','dns_oov_rate')}.\\n"
    f"- auth cold-start (src computer unseen in train): val {part_rate('val','auth_cold_src_rate')}, T1 {part_rate('test_T1','auth_cold_src_rate')}, "
    f"T2 {part_rate('test_T2','auth_cold_src_rate')}, quiet {part_rate('quiet','auth_cold_src_rate')}.\\n"
    f"- new-edge rate (events on edges unseen in train): val {part_rate('val','new_edge_event_rate')}, T1 {part_rate('test_T1','new_edge_event_rate')}, "
    f"T2 {part_rate('test_T2','new_edge_event_rate')}, quiet {part_rate('quiet','new_edge_event_rate')}.\\n"
    f"- Truncation: proc host-hours > 128 events {part_rate('train','proc_trunc_rate')} in train; dns host-hours > 32 lookups {part_rate('train','dns_trunc_rate')}.\\n"
    f"- ANON dst-port share: " + ", ".join(f"{k} {pct(v)}" for k, v in anon.items()) + ".")
""")
md("""
**Interpretation.** The train-fitted artifacts age steadily with distance from the training period. OOV, cold-start
and new-edge rates are smallest in val and T1 and grow through T2. They jump again in the quiet period, where a few
new processes appear on thousands of hosts (a software-rollout-like change) and DNS is in its new regime. A model
should therefore be judged mainly on T1, with T2 reported as a robustness/drift result. The new-edge rate in normal
traffic is far from zero, so "new edge" alone cannot be the anomaly signal: most red-team edges are new, but so are
many benign ones. This is a limitation to state in the report.
""")

# ------------------------------------------------------------------ 8
md("## 8. Hourly windows (`data/windows/`)")
code("""
# Storage format of one hourly window file
from src.data.window_core import load_npz
WIN = ROOT / "data" / "windows"
idx = pl.read_parquet(WIN / "index.parquet")
ex_hour = int(idx.filter(pl.col("part") == "test_T1").sort("n_edges")["hour"][idx.filter(pl.col("part") == "test_T1").height // 2])
A = load_npz(WIN / "hours" / f"hour_{ex_hour:04d}.npz")
DESC = {"meta": "[hour, day, part code (0 train,1 val,2 T1,3 T2,4 quiet)]", "time_features": "hour_of_day, day_of_week, is_low_volume_day",
        "source_available": "global: source has any event this hour (auth, proc, flows, dns)",
        "host_comp_ids": "host set (sorted comp_id); all blocks use LOCAL indices into it", "node_x": "auth node features (27)",
        "host_masks": "host_has_auth/proc/flows/dns", "edge_index": "local (src, dst) of non-self-loop auth edges",
        "edge_attr": "edge features (46)", "proc_host": "local idx of hosts with proc", "proc_offsets": "ragged offsets into proc_* sequences",
        "proc_tokens": "proc vocab token_idx (CLS added at load)", "proc_start_end": "start_end code per token",
        "proc_user_cat": "user_category code per token", "proc_scalars": "proc scalars (5)", "dns_host": "local idx of hosts with dns (as src)",
        "dns_offsets": "ragged offsets", "dns_tokens": "dns vocab token_idx", "dns_scalars": "dns scalars (3)",
        "flow_host": "local idx of hosts with flows (src or dst)", "flow_minute_host": "row -> index into flow_host",
        "flow_minute": "minute 0-59 of the active row", "flow_minute_x": "flow features of active minutes (27)", "flow_scalars": "flow scalars (3)"}
display(pl.DataFrame([{"array": k, "shape": str(tuple(v.shape)), "dtype": str(v.dtype), "content": DESC.get(k, "")} for k, v in A.items()]))
show_md(f"Example: hour **{ex_hour}** (part {['train','val','test_T1','test_T2','quiet'][int(A['meta'][2])]}), file "
    f"{idx.filter(pl.col('hour') == ex_hour)['file_bytes'][0] / 2**20:.2f} MB. RAW counts are stored; log1p + standardisation are applied at load time.")
""")
code("""
# Window sizes over time and per part
tot = idx["file_bytes"].sum()
show_md(f"**{idx.height}** hour files (hours {idx['hour'].min()}–{idx['hour'].max()}), total **{tot / 2**30:.2f} GB**, "
    f"mean {idx['file_bytes'].mean() / 2**20:.2f} MB, max {idx['file_bytes'].max() / 2**20:.2f} MB (hour {idx.sort('file_bytes')['hour'][-1]}).")
per = (idx.group_by("part").agg([pl.col(c).mean().round(0).alias(f"mean_{c}") for c in ("n_hosts", "n_edges", "n_p", "n_d", "n_f", "active_minutes")]
                                + [pl.len().alias("hours")]))
per = per.with_columns(pl.col("part").replace_strict({"train": 0, "val": 1, "test_T1": 2, "test_T2": 3, "quiet": 4}).alias("o")).sort("o").drop("o")
display(per)
fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
x = idx["hour"] / 24
for c, lab in (("n_hosts", "hosts"), ("n_p", "hosts with proc"), ("n_d", "hosts with dns"), ("n_f", "hosts with flows")):
    axes[0].plot(x, idx[c], lw=0.7, label=lab)
axes[1].plot(x, idx["n_edges"], lw=0.7, color="black", label="auth edges (non-self-loop)")
for ax in axes:
    for k, cc in colors.items():
        v = parts[k]; ax.axvspan(v["start_hour"] / 24, v["end_hour"] / 24, color=cc, alpha=0.18)
    ax.set_yscale("log"); ax.legend(fontsize=8, ncol=4); ax.grid(alpha=0.3)
axes[0].set_ylabel("per hour (log)"); axes[1].set_ylabel("edges per hour (log)"); axes[1].set_xlabel("time (days)")
axes[0].set_title("Window sizes per hour (parts shaded)")
fig.tight_layout(); fig.savefig(FIG / "windows_sizes.png", dpi=150); plt.show()
""")
code("""
# Top edges of the example hour, decoded to computer names
fs = FeatureSpec()
comps = pl.read_parquet(MAP / "computers.parquet").select("comp_id", "comp_name")
cname = dict(zip(comps["comp_id"].to_list(), comps["comp_name"].to_list()))
H = A["host_comp_ids"]
en = fs.names("edge")
E = pl.DataFrame(A["edge_attr"], schema=en).with_columns(
    pl.Series("src", [cname[int(H[i])] for i in A["edge_index"][0]]), pl.Series("dst", [cname[int(H[i])] for i in A["edge_index"][1]]))
show_cols = ["src", "dst", "n_events", "n_success", "n_fail", "n_distinct_src_userdom", "auth_type_Kerberos", "auth_type_NTLM",
             "logon_type_Network", "auth_orient_LogOn", "auth_orient_TGS", "first_offset_h", "last_offset_h", "edge_prior_hours"]
show_md(f"**Top edges of hour {ex_hour}** (by n_events), names decoded through the mapping tables:")
display(E.sort("n_events", descending=True).select(show_cols).head(8))
""")
code("""
# One host's process sequence decoded to process names
pv = pl.read_parquet(ROOT / "data" / "vocab" / "proc_vocab.parquet")
tok2name = {0: "<PAD>", 1: "<UNK>", 2: "<CLS>", 3: "<MASK>", **dict(zip(pv["token_idx"].to_list(), pv["proc_name"].to_list()))}
ps = A["proc_scalars"]; pn = fs.names("proc_scalars")
j = int(np.argmax(ps[:, pn.index("n_events")]))
o = A["proc_offsets"]; toks = A["proc_tokens"][o[j]:o[j + 1]]; se = A["proc_start_end"][o[j]:o[j + 1]]
host = cname[int(H[A["proc_host"][j]])]
show_md(f"**Proc sequence of host {host}** in hour {ex_hour}: {int(ps[j, pn.index('n_events')])} events "
    f"(truncated={bool(ps[j, pn.index('was_truncated')])}, stored length {len(toks)}, UNK {int(ps[j, pn.index('n_unk')])}). First 20 tokens:")
inv_se = {v: k for k, v in load_json(MAP / "enums.json")["start_end"].items()}
display(pl.DataFrame({"pos": range(20), "token_idx": toks[:20], "process": [tok2name.get(int(t), "?") for t in toks[:20]],
                      "start_end": [inv_se[int(s)] for s in se[:20]]}))
""")
code("""
# One host's 60 x F flow matrix as a heatmap
from src.data.normalize import densify_flows
fb = fs.names("flows_bin")
k = int(np.argmax(A["flow_scalars"][:, fs.names("flows_scalars").index("active_minutes")]))
dense = densify_flows(A["flow_minute_host"], A["flow_minute"], A["flow_minute_x"], len(A["flow_host"]))[k]
fig, ax = plt.subplots(figsize=(14, 6))
im = ax.imshow(np.log1p(dense.T), aspect="auto", cmap="viridis")
ax.set_yticks(range(len(fb)), fb, fontsize=7); ax.set_xlabel("minute of the hour"); ax.grid(False)
ax.set_title(f"Flows 60x{len(fb)} of host {cname[int(H[A['flow_host'][k]])]} in hour {ex_hour} (log1p of raw values)")
fig.colorbar(im, ax=ax, label="log1p(value)"); fig.tight_layout(); fig.savefig(FIG / "windows_flows_heatmap.png", dpi=150); plt.show()
""")
code("""
# Host-level source availability per part
hh = pl.read_parquet(WIN / "host_hour_index.parquet").join(idx.select("hour", "part"), on="hour")
av = (hh.group_by("part").agg([pl.col(f"host_has_{s}").mean().mul(100).round(1).alias(f"% hosts with {s}") for s in ("auth", "proc", "flows", "dns")]
                              + [(~pl.any_horizontal([pl.col(f"host_has_{s}") for s in ("auth", "proc", "flows", "dns")])).mean().mul(100).round(2).alias("% hosts with none (dns-resolved only)"),
                                 pl.len().alias("host_hours")]))
av = av.with_columns(pl.col("part").replace_strict({"train": 0, "val": 1, "test_T1": 2, "test_T2": 3, "quiet": 4}).alias("o")).sort("o").drop("o")
display(av)
""")
code("""
# Normalisation statistics and constant-in-train features
ns = load_json(ROOT / "data" / "vocab" / "norm_stats.json")
rows = []
for b, s in ns["blocks"].items():
    for f, l, m, sd, rs in zip(s["features"], s["log1p"], s["mean"], s["std"], s["raw_std"]):
        rows.append({"block": b, "feature": f, "log1p": l, "mean": round(m, 4), "std": round(sd, 4), "constant_in_train": rs < ns["std_floor"]})
NS = pl.DataFrame(rows)
display(NS.group_by("block", maintain_order=True).agg(pl.len().alias("features"), pl.col("log1p").sum().alias("log1p"),
                                                       pl.col("constant_in_train").sum().alias("constant")))
show_md("**Constant in train (std = 0, carry no information in train):** " +
    "; ".join(f"{b}: {', '.join(v)}" for b, v in ns["constant_in_train"].items() if v))
ach = ns["achieved_on_train_after_apply_norm"]
show_md("After `apply_norm` on train: max |mean| / max |std − 1| over non-constant features: " +
    ", ".join(f"{b} {v['max_abs_mean_nonconst']:.1e} / {v['max_abs_std_minus_1_nonconst']:.1e}" for b, v in ach.items()))
display(NS.filter(pl.col("block") == "edge_attr").head(12))
""")
code("""
# Window verification report and warm-up of the causal counters
print((PREP / "verify_windows.txt").read_text(encoding="utf-8"))
warm = []
for d in (0, 7, 10):
    ep = np.concatenate([load_npz(WIN / "hours" / f"hour_{h:04d}.npz")["edge_attr"][:, fs.names("edge").index("edge_prior_hours")]
                         for h in range(d * 24, d * 24 + 24)])
    warm.append({"day": d, "median_edge_prior_hours": float(np.median(ep)), "share_edges_prior_0": float((ep == 0).mean())})
display(pl.DataFrame(warm))
""")
md("""
**Interpretation.** Each hour is one compressed, self-contained file. All blocks share the hour's host index, so the
Dataset can assemble the graph (edges + node features) and attach each host's proc/DNS sequences and its 60-minute
flow matrix without any join. Raw counts are stored, and the train-fitted log1p + standardisation is applied at load
time, so the stats can change without rebuilding the windows. The causal prior-hour counters start at zero and grow
over the first days (warm-up), so values in early train hours are lower by construction. Conservation, structure,
an independent pandas re-implementation, causality and determinism checks all have to pass before training uses the files.
""")

# ------------------------------------------------------------------ 9
md("""
## 9. Ground truth and evaluation protocol

Labels are read **only** through `src/eval/labels.py`. A test (`tests/test_no_label_leakage.py`) fails if any file in
`src/data`, `src/train` or `src/models` touches them. A positive means *known red-team activity*. **Unlabeled ≠ benign.**
""")
code("""
# Ground-truth construction: duplicates and unmatchable cases
from src.eval import labels as LB
lm = LB.meta()
cases = pl.DataFrame([
    {"case": "raw red-team rows", "count": lm["raw_rows"], "handling": "input"},
    {"case": "exact duplicate rows collapsed", "count": lm["duplicate_rows_collapsed"], "handling": "distinct on (time, user, src, dst); n_raw_rows kept"},
    {"case": "distinct events", "count": lm["distinct_events"], "handling": "evaluation unit 'event'"},
    {"case": "events with exact auth match", "count": lm["events_with_exact_auth_match"], "handling": "time tolerance 0 s, user = auth src_user, same src/dst"},
    {"case": "events in the window graph", "count": lm["events_in_window_graph"], "handling": "edge_idx into that hour's edge_index"},
    {"case": "events on pairs never in auth", "count": lm["unmatchable"]["events"], "handling": f"{lm['unmatchable']['pairs_never_in_auth']} pairs; counted as MISSED (also reported excluded)"},
    {"case": "positive edge-hours (in graph)", "count": lm["positive_edge_hours_in_graph"], "handling": "main evaluation unit"},
    {"case": "positive host-hours", "count": lm["positive_host_hours"], "handling": "host-level unit"},
    {"case": "red-team self-loops", "count": lm["self_loops"], "handling": "none exist, so excluding self-loops from the graph loses no label"}])
display(cases)
mr = pl.DataFrame(lm["matching_rule"]["audit_match_rates_by_tolerance"])
display(mr.pivot(on="user_field", index="tolerance_s", values="match_rate"))
show_md(f"Wider time tolerances and user = dst_user match **no additional rows**, so the exact rule (tolerance 0 s) is used. "
    f"Positive hours: {lm['hour_range'][0]}–{lm['hour_range'][1]} ({lm['hours_with_labels']} hours with labels).")
""")
code("""
# Label statistics per part, T1 imbalance and positive edge-hours per hour
ls = pl.read_csv(PREP / "label_stats.csv")
display(ls)
t1 = ls.filter(pl.col("part") == "test_T1").row(0, named=True)
show_md(f"**T1 imbalance: {t1['positive_edge_hours_in_graph']} positive edge-hours among {fmt_int(t1['total_edges'])} edge-hours "
    f"→ 1 positive per {t1['imbalance_1_per_N']:,.0f} edges** (positive rate {100 * t1['positive_rate']:.4f}%). "
    f"{pct(t1['share_pos_edge_hours_pair_unseen_in_train'])} of T1 positive edge-hours are on pairs never seen in train. "
    f"Events in the window graph per part: " + ", ".join(f"{r['part']} {r['events_in_window_graph']}/{r['distinct_events']}" for r in ls.iter_rows(named=True)) + ".")
eh = LB.edge_hour_labels().group_by("hour").agg(pl.len().alias("pos")).sort("hour")
fig, ax = plt.subplots(figsize=(14, 3.8))
for k, cc in colors.items():
    v = parts[k]; ax.axvspan(v["start_hour"] / 24, v["end_hour"] / 24, color=cc, alpha=0.2, label=k)
ax.bar(eh["hour"] / 24, eh["pos"], width=1 / 24, color="red")
ax.set_xlabel("time (days)"); ax.set_ylabel("positive edge-hours"); ax.set_xlim(0, 37); ax.legend(ncol=5, fontsize=8)
ax.set_title("Positive (red-team) edge-hours per hour; all other edges are unlabeled")
fig.tight_layout(); fig.savefig(FIG / "labels_per_hour.png", dpi=150); plt.show()
""")
code("""
# Evaluation protocol from configs/eval.yaml
ev_cfg = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))
display(pl.DataFrame([{"period": k, "part": v["name"], "hours": f"[{v['hours'][0]}, {v['hours'][1]})", "purpose": v["why"]} for k, v in ev_cfg["periods"].items()]))
display(pl.DataFrame([{"unit": k, "definition": v["definition"] + (f" — {v['unmatchable']}" if "unmatchable" in v else "")} for k, v in ev_cfg["units"].items()]))
m = ev_cfg["metrics"]
display(pl.DataFrame([{"item": "ranking metrics", "value": ", ".join(m["ranking"])},
                      {"item": "top-k", "value": f"Precision@k and Recall@k, k in {m['top_k']['precision_at_k']} ({m['top_k']['scope']})"},
                      {"item": "at threshold", "value": ", ".join(m["at_threshold"])},
                      {"item": "detection delay", "value": m["detection_delay"]["definition"] + "; grouped " + " and ".join(m["detection_delay"]["attack_grouping"])},
                      {"item": "threshold rule", "value": ev_cfg["threshold"]["rule"] + f"; B in {ev_cfg['threshold']['alert_budgets_per_day']}"},
                      {"item": "baselines", "value": "; ".join(f"{b['name']}: {b['score']}" for b in ev_cfg["baselines"])}]))
show_md("**Reporting rules.** " + " ".join(f"*{k.replace('_', ' ')}*: {v}." for k, v in ev_cfg["reporting"].items()))
""")
code("""
# Dataset decisions from configs/dataset.yaml (decision, reason, evidence)
ds = yaml.safe_load((ROOT / "configs" / "dataset.yaml").read_text(encoding="utf-8"))["decisions"]
def val(d):
    keep = {k: v for k, v in d.items() if k not in ("reason", "evidence", "features")}
    if "features" in d:
        keep["n_features"] = {b: len(v) for b, v in d["features"].items() if v}
    return json.dumps(keep, ensure_ascii=False)
display(pl.DataFrame([{"decision": k, "setting": val(d), "reason": d["reason"], "evidence": d["evidence"]} for k, d in ds.items()]))
""")
md("""
**Interpretation.** The ground truth is exact: almost every red-team row maps to one auth edge in that hour's window,
duplicates are collapsed, and the few unmatchable events are counted as misses. The problem is extremely imbalanced,
which is why PR-AUC and Precision@k (alert budgets) are the main metrics rather than accuracy or ROC-AUC. The decision
threshold is set from validation score quantiles alone, so no label influences any choice made before testing.
Most positive edges were never seen in training, which makes the rarity/novelty baselines strong references. The
protocol therefore also reports results excluding the dominant source host.
""")

# ------------------------------------------------------------------ 10
md("""
## 10. Dataset and sampling (`src/data/dataset.py`)

A sample for target hour *t* holds the **context** hours *t−W … t−1* (all sources, all features, normalised) and the
**target** hour *t*. Of the target hour, **only its edge list** is read. It supplies the positives of a
self-supervised edge-existence objective (or all edges, in score mode). No red-team label is involved.
""")
code("""
# Anatomy of one sample: what is input and what is target; tensor shapes
dcfg = yaml.safe_load((ROOT / "configs" / "dataset.yaml").read_text(encoding="utf-8"))["decisions"]
cd = load_json(PREP / "check_dataset.json")
W = dcfg["context"]["window_hours"]
display(pl.DataFrame([
    {"part of sample": f"context hours t-{W} … t-1", "content": "HourData per hour: node_x, edge_index/edge_attr, proc/dns sequences, dense flows, masks, time indices", "role": "INPUT"},
    {"part of sample": "comp_union + context_union_idx", "content": "sorted global comp_ids involved; per context hour local -> union index (memory alignment)", "role": "INPUT (indexing)"},
    {"part of sample": "target hour t: edge list", "content": "(src_comp, dst_comp) of every non-self-loop edge at t, in npz order", "role": "TARGET (positives / items to score)"},
    {"part of sample": "target hour t: negatives (train mode)", "content": f"{dcfg['negative_sampling']['k_uniform']} uniform + {dcfg['negative_sampling']['k_historical']} historical per positive", "role": "TARGET (label 0)"},
    {"part of sample": "target hour t: features", "content": "edge_attr, node_x, proc, dns, flows of hour t", "role": "NEVER READ"}]))
sh = cd["train_sample_shapes"]
show_md(f"**One real train sample** (t = {sh['t']}, context_len = {sh['context_len']}, context tensors {sh['sample_tensor_MB']:.0f} MB):")
display(pl.DataFrame([{"tensor": f"context[-1].{k}", "shape": str(v[0]), "dtype": v[1]} for k, v in sh["context_hour_example"].items()]
                     + [{"tensor": f"target.{k}", "shape": str(v[0]) if isinstance(v, list) else str(v), "dtype": v[1] if isinstance(v, list) else "int"}
                        for k, v in sh["target"].items()]
                     + [{"tensor": "comp_union", "shape": str(sh["comp_union"][0]), "dtype": "int64"}]))
""")
code("""
# Samples per split and negative-sampling numbers
ps = cd["per_split"]
display(pl.DataFrame([{"split": k, "samples (target hours)": v["samples"], "hours": f"[{v['target_hours'][0]}, {v['target_hours'][1]})",
                       "mean positives / edges": round(v["mean_positives_or_edges"]), "mean negatives": None if v["mean_negatives"] is None else round(v["mean_negatives"]),
                       "hist slots filled uniform %": None if v["mean_share_hist_slots_filled_uniform"] is None else round(100 * v["mean_share_hist_slots_filled_uniform"], 1)}
                      for k, v in ps.items()]))
ns_ = dcfg["negative_sampling"]
show_md(f"**Negative sampling.** Per positive edge (u, v) at hour t: {ns_['k_uniform']} *uniform* negatives (u, w), with w drawn from the hosts of "
    f"the last context hour ∪ the endpoints of hour t's edges. This pool keeps negatives among plausible, currently active hosts without "
    f"using hour-t features. Plus {ns_['k_historical']} *historical* negatives: edges first seen before t and absent at t. Constraints: "
    f"{'; '.join(ns_['constraints'])}; deterministic in (seed, epoch, t). When too few historical edges exist (early hours), the "
    f"remaining slots are filled with uniform negatives and counted: {ps['train']['mean_share_hist_slots_filled_uniform'] * 100:.1f}% of "
    f"historical slots on average in train ({ps['train']['share_hist_filled_first_target'] * 100:.1f}% at the first train target).")
""")
code("""
# Loading-layer checks and loading performance
print((PREP / "check_dataset.txt").read_text(encoding="utf-8").split("Per split")[0])
pf = cd["performance"]
display(pl.DataFrame([{"setting": "cold sample (24 hours from disk)", "value": f"{pf['cold_sample_s']} s"},
                      {"setting": "warm sample (sequential, LRU cache)", "value": f"{pf['warm_sample_s_mean']} s"}]
                     + [{"setting": f"DataLoader num_workers={k.split('_')[1]}",
                         "value": v.get("aborted") or v.get("skipped") or f"{v['steady_samples_per_s']} samples/s steady, first sample {v['first_sample_s']} s, peak RAM {v['peak_ram_GB_incl_workers']} GB"}
                        for k, v in pf.items() if k.startswith("workers_")]
                     + [{"setting": "device", "value": f"{cd['smoke']['device']} ({pf['gpu']})"}]))
""")
md("""
**Causality guarantee.** The target loader opens only `edge_index` and `host_comp_ids` of hour *t*. `.npz` arrays are
decompressed lazily, one at a time, so no other hour-*t* array is ever read. Context hours are `range(t−W, t)` by
construction, and an assert checks this on every sample. A test copies real window files, overwrites hour *t*'s
`edge_attr`, `node_x`, proc, DNS and flow arrays, and checks that the model inputs are bit-identical. Truncating hour *t*'s
edge list changes only the targets. The whole module is also covered by the label-leakage scan.

**Performance note.** A full-context sample is large (24 hours of dense flows), and a cold random-access sample costs
about one second per context hour. Training should therefore iterate target hours in chronological order, where
consecutive samples share 23 of 24 context hours through the LRU cache, or use a smaller W.
""")

B.write(Path(__file__).resolve().parent / "02_preprocessing.ipynb")
