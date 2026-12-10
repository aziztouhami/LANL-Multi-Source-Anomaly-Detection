"""Builds notebooks/D2_Dataset_and_Preprocessing.ipynb -- the consolidated Deliverable 2 notebook.

It reads only code/reports/ and code/configs/ (so it re-runs without data/); the live demo cells that need data/
check for it and skip cleanly. Details live in notebooks 01, 02, 03.
"""
from pathlib import Path

from _nbtools import Builder

B = Builder()
md, code = B.md, B.code

md("""
# Multi-Source Anomaly Detection on the LANL Cyber-Security Dataset
## Deliverable 2 — Dataset, Cleaning, Labeling, Preprocessing Pipeline and First Baselines

**Course:** CS495 — Deep Learning · **Fall 2026** · **Due:** Sunday, November 22, 23:59

**Team members:** Mohamed Aziz Touhami · Ilyes Fatnassi · Tarak Ben Sedrine · Farah Marnissi

| Part | Responsible | Contribution |
|---|---|---|
| Dataset acquisition, raw inspection, Parquet conversion | Tarak Ben Sedrine | Steps 1–2: download, streaming conversion, verification |
| Data audit | Tarak Ben Sedrine | Step 3: coverage, entities, field distributions, window sizes, red-team analysis |
| Cleaning rules and entity encoding | Mohamed Aziz Touhami | Step 4: cleaning rules + tests, ID tables, encoding, verification |
| Train-only vocabularies, feature contract, drift | Mohamed Aziz Touhami | Step 5 |
| Hourly windows and normalisation | Farah Marnissi | Step 6: window builder, reference implementation, verification |
| Labels and evaluation protocol | Farah Marnissi | Step 7 |
| Dataset / sampling layer | Ilyes Fatnassi | Step 8 |
| Baselines, evaluation harness, report | Ilyes Fatnassi | Step 9 |

**2-page summary:** `CS495_D2_Report.docx` (in the submission zip).

*Detailed notebooks:* `code/notebooks/01_data_audit.ipynb` · `code/notebooks/02_preprocessing.ipynb` ·
`code/notebooks/03_baselines.ipynb`. Every number below is read from files produced by the pipeline.
""")

md("""
## How to run

- All code is in the `code/` folder of the submission. To re-run this notebook, open it from `code/notebooks/`.
- **Setup:** `python -m venv .venv`, activate it (`.venv\\Scripts\\activate` on Windows, `source .venv/bin/activate` on
  Linux/macOS), then `pip install -r requirements.txt` (inside `code/`).
- **Data:** download the 5 files (`auth`, `proc`, `flows`, `dns`, `redteam` `.txt.gz`) from <https://csr.lanl.gov/data/>
  into `code/data/raw/`.
- **Full rebuild:** `python scripts/run_pipeline.py` (about 71 minutes on a CPU laptop).
- **This notebook only reads `code/reports/` and `code/configs/`, so it re-runs without the data.** The few live demo cells
  that need `data/` detect that it is missing and skip.
""")

code("""
# Setup: imports, project root, display helpers, and the summaries read from reports/ and configs/
import json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
import yaml
import matplotlib.pyplot as plt
from IPython.display import HTML, Image, Markdown, display

cwd = Path.cwd()
ROOT = next(r for r in (cwd, cwd / "code", cwd.parent) if (r / "configs" / "splits.yaml").exists())
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
AUDIT, PREP, RES = ROOT / "reports" / "audit", ROOT / "reports" / "prep", ROOT / "reports" / "results"
FIG_AUDIT, FIG_PREP, FIG_RES = (ROOT / "reports" / "figures" / x for x in ("audit", "prep", "results"))
HAVE_DATA = (ROOT / "data" / "windows" / "index.parquet").exists()
SKIP_MSG = "skipped: requires data/ (see code/README.md)"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def show_md(text):
    display(Markdown(text))


def show_img(path, width=900):
    display(Image(filename=str(path), width=width))


def fmt_int(x):
    return f"{int(x):,}"


def pct(x, digits=1):
    return "n/a" if x is None or x != x else f"{100 * x:.{digits}f}%"


def _fmt(v):
    if isinstance(v, (bool, np.bool_)) or v is None:
        return str(v)
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        if v != v:
            return "n/a"
        return f"{v:,.1f}" if abs(v) >= 1000 else f"{v:.4g}"
    return str(v)


TABLE_CSS = (
    "<style>table.d2{table-layout:fixed;width:100%;border-collapse:collapse;font-size:8.5pt}"
    "table.d2 th,table.d2 td{border:1px solid #ccc;padding:2px 4px;"
    "overflow-wrap:anywhere;word-break:break-word;text-align:left;vertical-align:top}"
    "table.d2 th{background:#eef2f7}</style>"
)


def show_table(df, title=None):
    \"\"\"Render a polars/pandas table as wrapped HTML (fixed layout) so nothing is cut at A4 width.\"\"\"
    pdf = df.to_pandas() if isinstance(df, pl.DataFrame) else df
    pdf = pdf.map(_fmt)
    head = f"<p><b>{title}</b></p>" if title else ""
    display(HTML(TABLE_CSS + head + pdf.to_html(index=False, classes="d2", escape=True, border=0)))


cov, ent, cat_, win, rt = (
    load_json(AUDIT / f)
    for f in ("coverage.json", "entities.json", "categorical.json", "window_stats.json", "redteam.json")
)
succ = load_json(PREP / "parquet_success.json")
lmeta = load_json(PREP / "labels_meta.json")
vmeta = load_json(PREP / "vocab_meta.json")
mstats = load_json(PREP / "mapping_stats.json")
check = load_json(PREP / "check_dataset.json")
splits = yaml.safe_load((ROOT / "configs" / "splits.yaml").read_text(encoding="utf-8"))
evcfg = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))
label_stats = pl.read_csv(PREP / "label_stats.csv")
results = pl.read_csv(RES / "baselines.csv")
METHODS = ["random", "train_rarity", "novelty", "causal_rarity", "src_fanout"]


def get_metric(method, part, unit, metric, variant="all"):
    r = results.filter(
        (pl.col("method") == method) & (pl.col("part") == part) & (pl.col("unit") == unit)
        & (pl.col("variant") == variant) & (pl.col("metric") == metric)
    )
    return float(r["value"][0]) if r.height else float("nan")


print(f"project root: {ROOT.name}/ · data/ present: {HAVE_DATA}")
""")

md("## Executive summary")
code("""
# Executive summary: 10 key facts, every number read from the pipeline outputs
from src.data.audit.findings import regime, ranges

coverage_matrix = pl.read_csv(AUDIT / "coverage_day_source.csv")
reg = regime(coverage_matrix)
flow_low0, dns_hi0 = reg["flows"]["low_days"][0], reg["dns"]["high_days"][0]
dns_ratio = float(
    coverage_matrix.filter(pl.col("day") >= dns_hi0)["dns"].median()
    / coverage_matrix.filter((pl.col("day") < dns_hi0) & (pl.col("dns") > 0))["dns"].median()
)
total_rows = sum(s["rows_written"] for s in succ.values())
t1 = label_stats.filter(pl.col("part") == "test_T1").row(0, named=True)
best = max(METHODS[1:], key=lambda m: get_metric(m, "test_T1", "edge_hour", "pr_auc"))
best_ap = get_metric(best, "test_T1", "edge_hour", "pr_auc")
rate = get_metric("random", "test_T1", "edge_hour", "positive_rate")
uc = ent["unique_counts"]
bullets = [
    f"**Data:** LANL multi-source events, 58 days, **{fmt_int(total_rows)}** events in 5 sources "
    f"(auth {fmt_int(succ['auth']['rows_written'])}, proc {fmt_int(succ['proc']['rows_written'])}, "
    f"flows {fmt_int(succ['flows']['rows_written'])}, dns {fmt_int(succ['dns']['rows_written'])}, "
    f"red team {fmt_int(succ['redteam']['rows_written'])} raw rows); "
    f"{sum(s['malformed_lines'] for s in succ.values())} malformed lines.",
    "**Lossless, verified conversion** to day-partitioned Parquet; every later step reads Parquet, never the raw files.",
    f"**Sources are not stationary:** flows exist on {cov['days_with_data']['flows']} of 58 days and drop below 25 % "
    f"of their early volume from day {flow_low0}; DNS volume is {dns_ratio:.0f}× higher from day {dns_hi0}; "
    f"only {cov['n_days_all4_sources']} days have all four sources.",
    f"**Structural missing values:** auth_type is null on "
    f"{pct(cat_['auth']['value_counts']['auth_type'][0]['share'])} of auth events (LogOff / Kerberos tickets) and is "
    f"kept as an explicit NULL category, never imputed.",
    f"**Entities:** {fmt_int(mstats['sizes']['computers'])} computers, {fmt_int(mstats['sizes']['userdoms'])} "
    f"user@domain, {fmt_int(mstats['sizes']['processes'])} processes, each with a deterministic integer ID; "
    f"all {total_rows / 1e9:.2f} B rows encoded and round-trip verified.",
    f"**Train-only fitting** (days 0–7) with code-enforced leakage guards: proc vocabulary K = {vmeta['proc']['K']}, "
    f"DNS K = {vmeta['dns']['K']} ({pct(vmeta['proc']['train_coverage'], 1)} train coverage), "
    f"{vmeta['n_port_buckets']} port buckets, normalisation statistics.",
    f"**{fmt_int(pl.read_csv(PREP / 'windows_index_summary.csv').height)} hourly windows** (one self-contained file per "
    "hour) feed the four encoders: a GNN (auth graph), a Transformer (process sequences), a 1D-CNN/GRU (60-minute "
    "flows) and a GRU encoder (DNS sequences). They are verified by conservation laws, an independent pandas "
    "re-implementation, causality and determinism checks.",
    f"**Ground truth:** {lmeta['raw_rows']} red-team raw rows → {lmeta['distinct_events']} distinct events, "
    f"{lmeta['events_in_window_graph']} mapped exactly onto auth edges. T1 test imbalance: "
    f"**1 positive per {t1['imbalance_1_per_N']:,.0f} edges**. Labels are used for evaluation only.",
    "**Chronological split** (train days 0–7, val 8–9, test 10–29 as T1 / T2) and an evaluation protocol fixed "
    "before any model: PR-AUC, Precision@k, label-free alert budgets.",
    f"**First baselines:** best T1 edge-hour PR-AUC **{best_ap:.4f}** ({best}, {best_ap / rate:,.0f}× random). "
    "Novelty explains part of the signal but drowns in benign new edges, and scores whose scale drifts over time "
    "break frozen thresholds.",
]
show_md("\\n".join(f"{i + 1}. {b}" for i, b in enumerate(bullets)))
""")

md("""
## 1. Pipeline overview

Code: `scripts/run_pipeline.py` (runs steps 2–9 in order; each step skips if its output exists).
""")
code("""
# Pipeline diagram (steps 1-9) and the step -> script -> output table
steps = [
    ("1 Acquire", "5 .txt.gz files\\n(LANL portal)"), ("2 Parquet", "lossless, typed,\\nper day + verify"),
    ("3 Audit", "coverage, entities,\\nred team, splits"), ("4 Clean+encode", "rules, ID tables,\\nint Parquet + verify"),
    ("5 Fit on train", "vocab, buckets,\\nfeature contract, drift"), ("6 Windows", "888 hourly .npz\\n+ norm stats"),
    ("7 Labels", "eval-only ground truth\\n+ protocol"), ("8 Dataset", "PyTorch samples,\\nnegatives, checks"),
    ("9 Baselines", "scores + harness\\n-> results"),
]
fig, ax = plt.subplots(figsize=(15, 3.2))
ax.axis("off")
for i, (title, desc) in enumerate(steps):
    x = i * 1.65
    ax.add_patch(plt.Rectangle((x, 0.2), 1.4, 1.2, fc="#E8EEF7", ec="#4C78A8", lw=1.5))
    ax.text(x + 0.7, 1.05, title, ha="center", va="center", fontsize=9, weight="bold")
    ax.text(x + 0.7, 0.6, desc, ha="center", va="center", fontsize=7.5)
    if i < len(steps) - 1:
        ax.annotate("", xy=(x + 1.62, 0.8), xytext=(x + 1.42, 0.8), arrowprops=dict(arrowstyle="->", lw=1.3))
ax.set_xlim(-0.1, len(steps) * 1.65)
ax.set_ylim(0, 1.6)
ax.set_title("Data pipeline (one command: python scripts/run_pipeline.py)", fontsize=11)
plt.show()
show_table(pl.DataFrame([
    {"step": "2", "script": "src/data/to_parquet.py, verify_parquet.py", "output": "data/parquet/<src>/day=DD/"},
    {"step": "3", "script": "src/data/audit/run_audit.py, make_splits.py", "output": "reports/audit/, configs/splits.yaml"},
    {"step": "4", "script": "clean_rules.py, build_mappings.py, encode.py, verify_clean.py", "output": "data/mappings/, data/clean/"},
    {"step": "5", "script": "fit_vocab.py, make_features_config.py, drift_report.py", "output": "data/vocab/, configs/features.yaml"},
    {"step": "6", "script": "window_core.py, build_windows.py, verify_windows.py, fit_norm.py", "output": "data/windows/hours/*.npz"},
    {"step": "7", "script": "src/eval/build_labels.py, make_eval_config.py, verify_labels.py", "output": "data/labels/, configs/eval.yaml"},
    {"step": "8", "script": "edge_history.py, dataset.py, check_dataset.py", "output": "TemporalEdgeDataset"},
    {"step": "9", "script": "src/eval/baselines.py, metrics.py, evaluate.py", "output": "data/scores/, reports/results/"},
]))
""")

md("""
## 2. Dataset acquisition and conversion

Code: `src/data/inspect_raw.py`, `src/data/to_parquet.py`, `src/data/verify_parquet.py`.

**Source.** A. D. Kent, *Comprehensive, Multi-Source Cyber-Security Events*, Los Alamos National Laboratory, 2015,
DOI [10.17021/1179829](https://doi.org/10.17021/1179829). The five gzip files (`auth`, `proc`, `flows`, `dns`,
`redteam`) are downloaded into `data/raw/` and never modified. Each file is read **once**, streaming, and written as
typed, day-partitioned Parquet. The only change is `"?"` → null.
""")
code("""
# Conversion summary per source (rows, malformed lines, days, size, time) and the verification verdict
show_table(pl.DataFrame([
    {"source": s, "rows": v["rows_written"], "malformed": v["malformed_lines"], "days": f"{v['day_min']}-{v['day_max']}",
     "time-sorted": v["is_sorted"], "parquet GB": v["parquet_size_gb"], "minutes": round(v["elapsed_sec"] / 60, 1)}
    for s, v in succ.items()
]))
print((AUDIT / "verify_parquet.txt").read_text(encoding="utf-8").split("SUMMARY")[-1].strip())
""")

md("""
## 3. Data audit — essentials (full: `code/notebooks/01_data_audit.ipynb`)

Code: `src/data/audit/` (`run_audit.py` → `coverage.py`, `entities.py`, `categorical.py`, `window_stats.py`,
`redteam.py`, `split_candidates.py`).
""")
code("""
# Events per hour and source, with red-team hours marked
show_img(FIG_AUDIT / "coverage_hourly.png")
""")
code("""
# Key audit facts and the split candidates (red-team counts are RAW rows here)
show_md(
    f"- Days with all four sources: **{cov['n_days_all4_sources']}** ({ranges(cov['days_all4_sources'])}).\\n"
    f"- flows: no data on days {ranges(reg['flows']['missing_days'])}; volume < 25 % of the early-days median "
    f"on {ranges(reg['flows']['low_days'])}.\\n"
    f"- dns: volume > 4× the early-days median on days {ranges(reg['dns']['high_days'])}.\\n"
    f"- Auth self-loops: {pct(cat_['auth']['self_loop_share'])} of events. "
    f"Failure rate {pct(cat_['auth']['failure_rate_overall'], 2)}.\\n"
    f"- Event-weighted overlap: {pct(ent['auth_event_weighted_coverage']['days_0_36']['proc']['either_in'])} of auth "
    f"events touch a computer that also has proc data.\\n"
    f"- Red team: {rt['n_events']} raw rows, {rt['unique']['src_comps']} source hosts "
    f"(top one: {pct(rt['top_src_comps'][0]['n'] / rt['n_events'])} of raw rows), "
    f"{pct(rt['novelty_per_unique_pair_at_first_rt_event']['share_never_seen_before'])} of red-team pairs never seen "
    f"before their first attack."
)
show_table(
    pl.read_csv(AUDIT / "split_candidates.csv")
    .select("candidate", "part", "start_day", "end_day", "auth_events", "flows_events", "redteam_events", "redteam_pairs")
    .rename({"redteam_events": "red-team raw rows", "redteam_pairs": "red-team pairs"}),
    title="Split candidates (the team chose B)",
)
""")
md("### 3.1 Coverage by day and source, entities and field distributions")
code("""
# Day x source coverage heatmap
show_img(FIG_AUDIT / "coverage_heatmap.png", 480)
""")
code("""
# Heavy-tailed activity per computer and the auth field distributions; structure of missing auth_type
show_img(FIG_AUDIT / "rank_freq_computers.png", 560)
show_img(FIG_AUDIT / "cat_auth_fields.png", 900)
nulls = [x for x in cat_["auth"]["crosstab_auth_type_null_vs_auth_orient"] if x["auth_type_null"]]
total_null = sum(x["n"] for x in nulls)
show_md(
    "Missing auth_type is structural: of the null values, "
    + ", ".join(f"{r['auth_orient']} {pct(r['n'] / total_null)}" for r in sorted(nulls, key=lambda r: -r["n"])[:4])
    + "."
)
""")
md("### 3.2 Window sizes and red-team ground truth")
code("""
# Events per host-hour (sizes the sequence lengths) and their quantiles
show_img(FIG_AUDIT / "window_host_hour_hist.png", 950)
per_host_hour = win["per_host_hour"]
show_table(pl.DataFrame([
    {"per host-hour": k, "period": "all days" if "all_days" in v else "days 0-36",
     "q50": v.get("all_days", v.get("days_0_36"))["q50"], "q99": v.get("all_days", v.get("days_0_36"))["q99"],
     "max": v.get("all_days", v.get("days_0_36"))["max"]}
    for k, v in per_host_hour.items() if k in ("proc", "dns", "flows")
]))
""")
code("""
# Red-team timeline and the share of red-team raw rows matched to an auth event, per time tolerance
show_img(FIG_AUDIT / "redteam_timeline.png", 900)
match_rates = pl.read_csv(AUDIT / "redteam_match_rates.csv")
show_table(
    match_rates.pivot(on="user_field", index="tolerance_s", values="match_rate"),
    title="Share of red-team raw rows with >= 1 matching auth event",
)
""")

md("""
## 4. Cleaning rules and entity encoding (full: `code/notebooks/02_preprocessing.ipynb` §2–3)

Code: `src/data/clean_rules.py` (pure, unit-tested rules), `src/data/build_mappings.py`, `src/data/encode.py`,
`src/data/verify_clean.py`, `src/data/report_rules.py`.
""")
code("""
# Live demo: the cleaning rules of src/data/clean_rules.py applied to edge cases (no data needed)
from src.data import clean_rules as R

users = pl.DataFrame({"raw": ["U5474@@win.alnl.gov", "C123$@?", "ANONYMOUS LOGON@C586", "U66@DOM1", None]})
show_table(
    users.select(
        pl.col("raw").alias("input user@domain"),
        R.user_name("raw").alias("user_name"),
        R.domain("raw").alias("domain"),
        R.user_category(R.user_name("raw")).alias("user_category"),
    ),
    title="Rules a + b: user@domain parsing and user category",
)
auth_types = pl.DataFrame({"raw": ["MICROSOFT_AUTHENTICATION_PACKAG", "MICROSOFT_AUTHENTICATION_PACKAGE_V1_0", "NTLM", None]})
show_table(
    auth_types.select(pl.col("raw").alias("input auth_type"), R.auth_type_clean("raw").alias("clean auth_type")),
    title="Rules c + d: truncated package names and structural nulls",
)
""")
code("""
# How many values each cleaning rule changed, the auth_type mapping, and the ID-table sizes
rules = pl.read_csv(PREP / "cleaning_rules.csv").filter(pl.col("count") > 0)
show_table(rules.select("rule", "source", "column", "counter", "count", "share_of_rows"), title="Cleaning-rule change counts")
show_table(pl.read_csv(PREP / "auth_type_mapping.csv"), title="auth_type: raw value -> clean value (rule c)")
show_table(pl.DataFrame([{"ID table": k, "IDs": v} for k, v in mstats["sizes"].items()]), title="Deterministic ID tables")
print((PREP / "verify_clean.txt").read_text(encoding="utf-8").split("Disk:")[-1].strip())
""")

md("""
## 5. Chronological split, train-only fitting and feature contract (full: notebook 02 §1, §4–7)

Code: `src/data/make_splits.py`, `src/data/fit_vocab.py`, `src/data/make_features_config.py`,
`src/data/feature_spec.py`, `src/data/drift_report.py`.
""")
code("""
# The split: hours per part with red-team RAW rows and DISTINCT events, and the timeline figure
distinct = dict(zip(label_stats["part"].to_list(), label_stats["distinct_events"].to_list()))
show_table(pl.DataFrame([
    {"part": k, "hours": f"[{v['start_hour']}, {v['end_hour']})", "red-team raw rows": v["redteam_events"],
     "red-team distinct events": distinct.get(k, 0), "flows events": v["events"]["flows"]}
    for k, v in splits["parts"].items()
]))
show_img(FIG_PREP / "split_timeline.png")
""")
code("""
# Feature contract dimensions, train-only vocabularies and drift of the train-fitted artifacts
from src.data.feature_spec import FeatureSpec

spec = FeatureSpec()
show_table(pl.DataFrame([{"block": k, "dimension": v} for k, v in spec.dims().items()]), title="Feature blocks")
show_md(
    f"Vocabularies fitted on train only: proc K = {vmeta['proc']['K']} (coverage {pct(vmeta['proc']['train_coverage'], 2)}), "
    f"dns K = {vmeta['dns']['K']}; {vmeta['n_port_buckets']} port buckets. Every fitting function asserts "
    f"hour < {splits['parts']['train']['end_hour']}, and every artifact stores the split hash."
)
drift = pl.read_csv(PREP / "drift_parts.csv")
show_table(
    drift.select("part", *[pl.col(c).mul(100).round(2).alias(c.replace("_rate", "") + " %")
                           for c in ("proc_oov_rate", "dns_oov_rate", "auth_cold_src_rate", "new_edge_event_rate")]),
    title="Drift per part (computed with the train-fitted artifacts)",
)
""")
code("""
# Drift figures: OOV rates, cold-start / new-edge rates, port-bucket mix per day
show_img(FIG_PREP / "drift_oov.png")
show_img(FIG_PREP / "drift_coldstart.png")
show_img(FIG_PREP / "drift_port_buckets.png")
""")

md("""
## 6. Hourly windows (full: notebook 02 §8)

Code: `src/data/window_core.py` (pure `build_hour`), `src/data/build_windows.py`, `src/data/verify_windows.py`,
`src/data/reference_window.py` (independent pandas re-implementation), `src/data/fit_norm.py`, `src/data/normalize.py`.
""")
code("""
# Window sizes, one flows heatmap, host-level source availability per part, and the verification table
windows_index = pl.read_csv(PREP / "windows_index_summary.csv")
show_md(
    f"**{windows_index.height}** hour files, **{windows_index['file_bytes'].sum() / 2**30:.2f} GB**. One hour = host set "
    f"+ auth graph (edges with {spec.dim('edge')} features, nodes with {spec.dim('node')} features) + ragged proc/DNS "
    "token sequences + sparse 60-minute flow matrices + masks. Raw values are stored; log1p and train "
    "standardisation are applied at load time."
)
show_img(FIG_PREP / "windows_sizes.png")
show_img(FIG_PREP / "windows_flows_heatmap.png", 850)
avail = pl.read_csv(PREP / "host_availability_by_part.csv")
show_table(
    avail.select("part", *[pl.col(f"share_hosts_with_{s}").mul(100).round(1).alias(f"% hosts with {s}")
                           for s in ("auth", "proc", "flows", "dns")]),
    title="Host-level source availability per part",
)
print((PREP / "verify_windows.txt").read_text(encoding="utf-8"))
""")
code("""
# Live demo: open one real hourly window file and list its arrays (needs data/)
if not HAVE_DATA:
    print(SKIP_MSG)
else:
    from src.data.window_core import load_npz

    t0 = time.time()
    demo_hour = 250
    arrays = load_npz(ROOT / "data" / "windows" / "hours" / f"hour_{demo_hour:04d}.npz")
    show_table(
        pl.DataFrame([{"array": k, "shape": str(tuple(v.shape)), "dtype": str(v.dtype)} for k, v in arrays.items()]),
        title=f"data/windows/hours/hour_{demo_hour:04d}.npz (loaded in {time.time() - t0:.2f} s)",
    )
""")
code("""
# Live demo: decode one host's process-token sequence back to process names (needs data/)
if not HAVE_DATA:
    print(SKIP_MSG)
else:
    vocab = pl.read_parquet(ROOT / "data" / "vocab" / "proc_vocab.parquet")
    token_to_name = {0: "<PAD>", 1: "<UNK>", 2: "<CLS>", 3: "<MASK>",
                     **dict(zip(vocab["token_idx"].to_list(), vocab["proc_name"].to_list()))}
    comps = pl.read_parquet(ROOT / "data" / "mappings" / "computers.parquet")
    comp_name = dict(zip(comps["comp_id"].to_list(), comps["comp_name"].to_list()))
    n_events = arrays["proc_scalars"][:, spec.names("proc_scalars").index("n_events")]
    j = int(np.argsort(n_events)[len(n_events) // 2])          # a typical (median-size) host
    off = arrays["proc_offsets"]
    tokens = arrays["proc_tokens"][off[j]:off[j + 1]]
    host = comp_name[int(arrays["host_comp_ids"][arrays["proc_host"][j]])]
    print(f"host {host}, hour {demo_hour}: {int(n_events[j])} process events, stored sequence length {len(tokens)}")
    print(" -> ".join(token_to_name.get(int(t), "?") for t in tokens[:20]))
""")

md("""
## 7. Labels and evaluation protocol (full: notebook 02 §9)

Code: `src/eval/build_labels.py`, `src/eval/labels.py` (the only entry point to the labels), `src/eval/verify_labels.py`,
`src/eval/make_eval_config.py`.
""")
code("""
# Label statistics per part (raw rows and distinct events), the matching rule and the verification verdict
show_table(
    label_stats.select("part", "raw_rows", "distinct_events", "events_in_window_graph", "positive_edge_hours_in_graph",
                       "total_edges", "imbalance_1_per_N")
    .rename({"raw_rows": "red-team raw rows", "distinct_events": "distinct events",
             "events_in_window_graph": "distinct events in graph", "positive_edge_hours_in_graph": "positive edge-hours",
             "imbalance_1_per_N": "1 positive per N edges"}),
    title="Ground truth per part",
)
show_md(
    "Matching rule: exact time, user = auth src_user, same computers (wider tolerances add nothing). "
    f"{lmeta['unmatchable']['events']} distinct events on {lmeta['unmatchable']['pairs_never_in_auth']} pairs never "
    f"appear in auth and count as missed. **{evcfg['reporting']['unlabeled_is_not_benign']}.** "
    f"Thresholds: {evcfg['threshold']['rule']}."
)
print((PREP / "verify_labels.txt").read_text(encoding="utf-8").split("------")[-1].strip())
show_img(FIG_PREP / "labels_per_hour.png")
""")

md("""
## 8. Dataset and sampling layer (full: notebook 02 §10)

Code: `src/data/dataset.py` (`HourLoader`, `NegativeSampler`, `TemporalEdgeDataset`), `src/data/edge_history.py`,
`src/data/check_dataset.py`.
""")
code("""
# What one training sample contains, the loading-layer checks, and the recorded shapes of one train sample
sample_shapes = check["train_sample_shapes"]
show_md(
    "A sample = **24 context hours** (all features) + the **edge list** of target hour t (positives) + 5 uniform + "
    "5 historical negatives per positive. No hour-t feature is read (tested by mutating hour t). "
    f"One train sample: {sample_shapes['sample_tensor_MB']:.0f} MB of tensors; warm load "
    f"{check['performance']['warm_sample_s_mean']} s, cold {check['performance']['cold_sample_s']} s (CPU only)."
)
print((PREP / "check_dataset.txt").read_text(encoding="utf-8").split("Per split")[0].split("------")[-1].strip())
show_table(pl.DataFrame(
    [{"tensor": f"context[-1].{k}", "shape": str(v[0]), "dtype": v[1]} for k, v in sample_shapes["context_hour_example"].items()]
    + [{"tensor": f"target.{k}", "shape": str(v[0]) if isinstance(v, list) else str(v),
        "dtype": v[1] if isinstance(v, list) else "int"} for k, v in sample_shapes["target"].items()]
), title=f"Recorded train sample (t = {sample_shapes['t']}, 24 context hours)")
""")
code("""
# Live demo: build one TemporalEdgeDataset sample (2 context hours, max_target_positives=1024) (needs data/)
if not HAVE_DATA:
    print(SKIP_MSG)
else:
    from src.data.dataset import TemporalEdgeDataset

    t0 = time.time()
    ds = TemporalEdgeDataset("train", mode="train", window=2, max_target_positives=1024)
    sample = ds[60]
    print(f"target hour t = {sample['t']}, context hours {sample['context_hours']}, built in {time.time() - t0:.1f} s")
    rows = [{"tensor": f"context[-1].{k}", "shape": str(tuple(v.shape)), "dtype": str(v.dtype).replace("torch.", "")}
            for k, v in sample["context"][-1].tensors().items()]
    rows += [{"tensor": f"target.{k}", "shape": str(tuple(v.shape)), "dtype": str(v.dtype).replace("torch.", "")}
             for k, v in sample["target"].items() if hasattr(v, "shape")]
    show_table(pl.DataFrame(rows))
    tg = sample["target"]
    print(f"positives {tg['n_pos']} (of {tg['n_pos_total']} edges at t), uniform negatives {tg['n_uniform']}, "
          f"historical {tg['n_hist']}, historical slots filled with uniform {tg['n_hist_filled_uniform']}")
""")

md("""
## 9. First baseline results (full: `code/notebooks/03_baselines.ipynb`)

Code: `src/eval/baselines.py` (label-free scores), `src/eval/metrics.py` (tested against scikit-learn),
`src/eval/evaluate.py` (protocol of `configs/eval.yaml`).
""")
code("""
# Main results on T1 (primary test period), edge-hour unit, plus host-hour and robustness columns
show_table(pl.DataFrame([
    {"method": m, "T1 PR-AUC": get_metric(m, "test_T1", "edge_hour", "pr_auc"),
     "T1 ROC-AUC": get_metric(m, "test_T1", "edge_hour", "roc_auc"),
     "T1 P@100": get_metric(m, "test_T1", "edge_hour", "precision@100"),
     "T1 R@1000": get_metric(m, "test_T1", "edge_hour", "recall@1000"),
     "T2 PR-AUC": get_metric(m, "test_T2", "edge_hour", "pr_auc"),
     "T1 PR-AUC excl. C17693": get_metric(m, "test_T1", "edge_hour", "pr_auc", "excl_C17693"),
     "T1 host-hour PR-AUC (src)": get_metric(m, "test_T1", "host_hour_src", "pr_auc")}
    for m in METHODS
]), title="T1 edge-hour results")
""")
code("""
# Alert budgets: thresholds frozen on validation (no labels), applied to T1
show_table(pl.DataFrame([
    {"method": m, "B (alerts/day)": b,
     "T1 alerts/day": get_metric(m, "test_T1", "edge_hour", f"alerts_per_day@B{b}"),
     "T1 edge recall": get_metric(m, "test_T1", "edge_hour", f"recall@B{b}"),
     "T1 edge precision": get_metric(m, "test_T1", "edge_hour", f"precision@B{b}"),
     "T1 event recall (distinct events)": get_metric(m, "test_T1", "event", f"recall@B{b}")}
    for m in METHODS[1:] for b in (50, 200, 1000)
]), title="T1 at the alert budgets")
show_img(FIG_RES / "pr_and_precision_at_k_T1.png")
""")
code("""
# T2 and full-test results, alert volume vs recall, and the T1 timeline of the best baseline
for part, title in (("test_T2", "T2 (flows degraded or missing)"), ("test", "Full test (hours 240-719)")):
    show_table(pl.DataFrame([
        {"method": m, "PR-AUC": get_metric(m, part, "edge_hour", "pr_auc"),
         "ROC-AUC": get_metric(m, part, "edge_hour", "roc_auc"),
         "positive edge-hours": int(get_metric(m, part, "edge_hour", "positives")),
         "recall@B200": get_metric(m, part, "edge_hour", "recall@B200"),
         "alerts/day@B200": get_metric(m, part, "edge_hour", "alerts_per_day@B200"),
         "event recall@B200": get_metric(m, part, "event", "recall@B200")}
        for m in METHODS
    ]), title=title)
show_img(FIG_RES / "alerts_vs_recall_T1.png", 700)
show_img(FIG_RES / "timeline_T1_best.png")
""")
code("""
# Interpretation, generated from the numbers in notebook 03 (code/notebooks/03_baselines.ipynb)
nb3 = load_json(ROOT / "notebooks" / "03_baselines.ipynb")
texts = ["".join(o["data"]["text/markdown"]) for c in nb3["cells"] if c["cell_type"] == "code"
         for o in c.get("outputs", []) if o.get("data", {}).get("text/markdown")]
show_md("**Interpretation (from notebook 03):**\\n\\n" + texts[-1])
""")

md("## 10. Limitations")
code("""
# Limitations, with the supporting numbers
last_flow_day = max(d for d in range(37) if d not in reg["flows"]["missing_days"])
drift_of = lambda part, col: drift.filter(pl.col("part") == part)[col][0]  # noqa: E731
show_md(
    f"- **Label coverage.** Only {lmeta['distinct_events']} distinct red-team events are labeled, from "
    f"{rt['unique']['src_comps']} source hosts, and one host produces {pct(rt['top_src_comps'][0]['n'] / rt['n_events'])} "
    "of the raw rows. Unlabeled ≠ benign, so precision is a lower bound and conclusions about 'attacks in general' "
    "are limited. Results excluding C17693 are reported for this reason.\\n"
    f"- **Train contamination.** Train hours contain {splits['parts']['train']['redteam_events']} red-team raw rows "
    f"({distinct['train']} distinct events). Labels are never used for training, so the unsupervised model may learn "
    "some attack edges as normal.\\n"
    f"- **Source regime changes.** Flows drop from day {flow_low0} and are absent after day {last_flow_day}; DNS changes "
    f"volume and targets from day {dns_hi0}, so T2 measures robustness to missing or changed sources rather than "
    "detection quality alone.\\n"
    f"- **Drift.** Train-fitted vocabularies age: proc OOV {pct(drift_of('test_T2', 'proc_oov_rate'))} in T2 and "
    f"{pct(drift_of('quiet', 'proc_oov_rate'))} in the quiet days; {pct(drift_of('test_T1', 'new_edge_event_rate'))} "
    "of benign T1 auth events are on edges unseen in train.\\n"
    f"- **Compute.** CPU-only machine (12 GB RAM): one sample with 24 h of context is "
    f"~{sample_shapes['sample_tensor_MB'] / 1024:.1f} GB, so training will run on a Kaggle GPU using a portable "
    "package of the prepared windows.\\n"
    "- **Heuristic baselines** whose score grows with time violate the frozen-threshold protocol (alert volume far "
    "above budget); the protocol reports this instead of hiding it."
)
""")

md("""
## 11. Next steps (model phase)

1. One encoder per source on the prepared tensors: a **GNN** over the hourly auth graph (edge features + self-loop
   node features), a **Transformer** over process token sequences, a **1D-CNN/GRU** over the 60-minute flow matrix and
   a **GRU encoder** over DNS token sequences. Masks handle missing sources.
2. Per-host-per-hour fusion and a temporal GRU memory over 24 context hours (indexed by global comp_id).
3. Edge scorer P(u→v) trained self-supervised on edge existence (positives + uniform and historical negatives), with
   `max_target_positives` to bound the cost per step.
4. Evaluate with exactly the same protocol and harness (`src/eval/evaluate.py`): beat the best heuristic on T1 PR-AUC
   and Precision@k at fixed alert budgets, with a score whose scale stays stationary so validation thresholds hold.
5. Ablations: drop one source at a time (masks) and check robustness on T2.
""")

B.write(Path(__file__).resolve().parent / "D2_Dataset_and_Preprocessing.ipynb")
