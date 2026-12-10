"""Builds notebooks/03_baselines.ipynb (first baseline results under configs/eval.yaml)."""
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _nbtools import Builder  # noqa: E402

B = Builder()
md, code = B.md, B.code

md("""
# 03 — First baseline results

**CS495 — Multi-source anomaly detection (Deliverable 2).** Non-learned baselines scored on every hourly window and
evaluated with the protocol fixed in Step 7 (`configs/eval.yaml`). Scores never use labels. Thresholds come from
**validation score quantiles** (alert budgets), not from labels. Labels are read only by `src/eval/`.
Every number below is loaded from `reports/results/`.
""")
code("""
# Setup: imports, project root, display helpers and the result files
import json, os, sys
from pathlib import Path
import numpy as np, polars as pl, yaml
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
ROOT = Path.cwd() if (Path.cwd() / "configs").exists() else Path.cwd().parent
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
RES = ROOT / "reports" / "results"; FIG = ROOT / "reports" / "figures" / "results"; FIG.mkdir(parents=True, exist_ok=True)
pl.Config(tbl_rows=80, tbl_cols=30, tbl_width_chars=220, fmt_str_lengths=80, thousands_separator=",")
show_md = lambda t: display(Markdown(t))
pct = lambda x, d=1: "n/a" if x is None or x != x else f"{100*x:.{d}f}%"
df = pl.read_csv(RES / "baselines.csv")
cfg = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))
METHODS = ["random", "train_rarity", "novelty", "causal_rarity", "src_fanout"]
method_json = {m: json.loads((RES / f"{m}.json").read_text()) for m in METHODS}
def val(m, part, unit, metric, variant="all"):
    r = df.filter((pl.col("method") == m) & (pl.col("part") == part) & (pl.col("unit") == unit) & (pl.col("variant") == variant) & (pl.col("metric") == metric))
    return float(r["value"][0]) if r.height else float("nan")
""")

md("## 1. Protocol")
code("""
# Evaluation protocol and baseline definitions
display(pl.DataFrame([{"period": k, "part": v["name"], "hours": f"[{v['hours'][0]}, {v['hours'][1]})", "use": v["why"]} for k, v in cfg["periods"].items()]))
display(pl.DataFrame([{"baseline": b["name"], "score": b["score"], "fitted on": b.get("fitted_on", "")} for b in cfg["baselines"][:-1]]
                     + [{"baseline": "src_fanout", "score": "number of never-seen destinations of the source this hour (ties: causal rarity)", "fitted on": "causal running state"},
                        {"baseline": "causal_rarity", "score": "-log((1 + edge_prior_hours) / (1 + t))", "fitted on": "causal running state"},
                        {"baseline": "random", "score": "uniform random (seed 495)", "fitted on": "-"}]))
show_md(f"Thresholds: {cfg['threshold']['rule']}. Budgets B = {cfg['threshold']['alert_budgets_per_day']} alerts/day. "
    f"**{cfg['reporting']['unlabeled_is_not_benign']}.**")
""")

md("## 2. Main table — T1 (primary), edge-hour unit")
code("""
# Main table: T1 edge-hour metrics for every baseline
def table(part, unit="edge_hour", variant="all"):
    rows = []
    for m in METHODS:
        rows.append({"method": m, "PR-AUC": val(m, part, unit, "pr_auc", variant), "ROC-AUC": val(m, part, unit, "roc_auc", variant),
                     "P@50": val(m, part, unit, "precision@50", variant), "P@100": val(m, part, unit, "precision@100", variant),
                     "R@1000": val(m, part, unit, "recall@1000", variant), "positives": int(val(m, part, unit, "positives", variant)),
                     "n": int(val(m, part, unit, "n", variant))})
    return pl.DataFrame(rows).with_columns([pl.col(c).round(5) for c in ("PR-AUC", "ROC-AUC", "P@50", "P@100", "R@1000")])
T1 = table("test_T1"); display(T1)
best = T1.filter(pl.col("method") != "random").sort("PR-AUC", descending=True)["method"][0]
rate = val("random", "test_T1", "edge_hour", "positive_rate")
show_md(f"T1 has **{int(T1['positives'][0])} positive edge-hours among {int(T1['n'][0]):,}** (rate {rate:.2e}). Random PR-AUC "
    f"{T1.filter(pl.col('method')=='random')['PR-AUC'][0]:.2e} ≈ the positive rate (sanity check). Best baseline by PR-AUC: **{best}** "
    f"({T1.filter(pl.col('method')==best)['PR-AUC'][0]:.4f}, {T1.filter(pl.col('method')==best)['PR-AUC'][0] / rate:,.0f}× random).")
""")

md("## 3. T2, full test, host-hour and event units")
code("""
# T2, full test and host-hour tables
print("T2 (robustness: flows degraded/missing)"); display(table("test_T2"))
print("Full test 240-719"); display(table("test"))
print("T1 host-hour, source role (host score = max over outgoing edges; label = red-team source)"); display(table("test_T1", "host_hour_src"))
print("T1 host-hour, destination role"); display(table("test_T1", "host_hour_dst"))
""")
code("""
# Alert budgets: recall, precision, event recall and alert volume
rows = []
for m in METHODS:
    for B in cfg["threshold"]["alert_budgets_per_day"]:
        rows.append({"method": m, "B (alerts/day)": B, "T1 edge recall": val(m, "test_T1", "edge_hour", f"recall@B{B}"),
                     "T1 edge precision": val(m, "test_T1", "edge_hour", f"precision@B{B}"),
                     "T1 alerts/day": val(m, "test_T1", "edge_hour", f"alerts_per_day@B{B}"),
                     "T1 event recall": val(m, "test_T1", "event", f"recall@B{B}"),
                     "T1 event recall (excl. unmatchable)": val(m, "test_T1", "event", f"recall_excl_unmatchable@B{B}"),
                     "test event recall": val(m, "test", "event", f"recall@B{B}"),
                     "quiet alerts/day": val(m, "quiet", "edge_hour", f"alerts_per_day@B{B}"),
                     "src hosts detected": val(m, "test_T1", "delay_per_source_host", f"detected@B{B}"),
                     "median delay h (src host)": val(m, "test_T1", "delay_per_source_host", f"median_delay_h@B{B}")})
EV = pl.DataFrame(rows).with_columns([pl.col(c).round(4) for c in ("T1 edge recall", "T1 edge precision", "T1 event recall", "T1 event recall (excl. unmatchable)", "test event recall")]
                                     + [pl.col(c).round(1) for c in ("T1 alerts/day", "quiet alerts/day")])
display(EV)
""")
code("""
# Robustness: results excluding every edge whose source is C17693
print(f"Robustness: EXCLUDING every edge whose source is C17693")
display(table("test_T1", variant="excl_C17693"))
rows = [{"method": m, "B": B, "T1 event recall excl. C17693": val(m, "test_T1", "event", f"recall@B{B}", "excl_C17693"),
         "T1 edge recall excl. C17693": val(m, "test_T1", "edge_hour", f"recall@B{B}", "excl_C17693")} for m in METHODS for B in (200,)]
display(pl.DataFrame(rows))
""")

md("## 4. Curves")
code("""
# Precision-recall and Precision@k curves on T1
from src.eval.evaluate import Catalog, load_scores
from src.eval import metrics as M
cat = Catalog(cfg); c1 = cat.get("test_T1"); y1 = c1["y"]
S1 = {m: load_scores(m, cat.hours["test_T1"]) for m in METHODS}
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for m in METHODS:
    o = np.argsort(-S1[m].astype(np.float64), kind="mergesort"); yy = y1[o]
    tp = np.cumsum(yy); k = np.arange(1, len(yy) + 1)
    sel = np.unique(np.r_[np.geomspace(1, len(yy), 400).astype(int) - 1, len(yy) - 1])
    axes[0].plot(tp[sel] / max(1, y1.sum()), (tp / k)[sel], label=f"{m} (AP {M.average_precision(y1, S1[m]):.4f})")
    kk = np.arange(1, 5001); axes[1].plot(kk, (tp / k)[:5000], label=m)
axes[0].set_xlabel("recall (edge-hours)"); axes[0].set_ylabel("precision (w.r.t. known red team)"); axes[0].set_yscale("log")
axes[0].set_title("Precision-recall, T1 edge-hours"); axes[0].legend(fontsize=8)
axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].set_xlabel("k (top-k alerts over all T1 hours)"); axes[1].set_ylabel("Precision@k")
axes[1].set_title("Precision@k, T1"); axes[1].legend(fontsize=8)
for a in axes: a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "pr_and_precision_at_k_T1.png", dpi=150); plt.show()
""")
code("""
# Alert volume vs recall for the three budgets
fig, ax = plt.subplots(figsize=(8, 5))
for m in METHODS:
    xs = [val(m, "test_T1", "edge_hour", f"alerts_per_day@B{B}") for B in cfg["threshold"]["alert_budgets_per_day"]]
    ys = [val(m, "test_T1", "edge_hour", f"recall@B{B}") for B in cfg["threshold"]["alert_budgets_per_day"]]
    ax.plot(xs, ys, marker="o", label=m)
    for x, y_, B in zip(xs, ys, cfg["threshold"]["alert_budgets_per_day"]):
        ax.annotate(f"B={B}", (x, y_), fontsize=7)
ax.set_xscale("log"); ax.set_xlabel("alerts per day on T1 (threshold frozen from validation)"); ax.set_ylabel("edge-hour recall on T1")
ax.set_title("Alert volume vs recall (budgets 50 / 200 / 1000 per day)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "alerts_vs_recall_T1.png", dpi=150); plt.show()
""")
code("""
# T1 timeline: hourly max score of the best baseline vs red-team edges
from src.eval import labels as LB
s = S1[best]; hrs = c1["hour"]
hmax = pl.DataFrame({"hour": hrs, "s": s, "y": y1}).group_by("hour").agg(pl.col("s").max(), pl.col("s").filter(pl.col("y") == 1).max().alias("s_pos")).sort("hour")
thr200 = method_json[best]["thresholds"]["200"]["threshold"]
fig, ax = plt.subplots(figsize=(14, 4.5))
ax.plot(hmax["hour"] / 24, hmax["s"], lw=0.8, label=f"hourly max score ({best})")
pos = hmax.filter(pl.col("s_pos").is_not_null())
ax.scatter(pos["hour"] / 24, pos["s_pos"], color="red", s=14, zorder=3, label="max score of a red-team edge in that hour")
ax.axhline(thr200, color="grey", ls="--", lw=0.8, label=f"threshold B=200/day (from validation; fraction at threshold {method_json[best]['thresholds']['200']['fraction_at_threshold']:.3f})")
ax.set_xlabel("time (days)"); ax.set_ylabel("score"); ax.set_title(f"T1 timeline — {best}"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "timeline_T1_best.png", dpi=150); plt.show()
""")

md("## 5. Interpretation")
code("""
# Interpretation generated from the numbers
new_all = float(np.mean(np.concatenate([np.load(ROOT / "data" / "scores" / "novelty" / f"hour_{h:04d}.npy") >= 1000 for h in cat.hours["test_T1"]])))
pos_new = float((S1["novelty"][y1 == 1] >= 1000).mean())
B = 200
def at(m, k, v="all"): return val(m, "test_T1", "edge_hour", f"{k}@B{B}", v)
pr = {m: val(m, "test_T1", "edge_hour", "pr_auc") for m in METHODS}
rate_ex = val("random", "test_T1", "edge_hour", "positive_rate", "excl_C17693")
drift = [m for m in METHODS if at(m, "alerts_per_day") > 2 * B]
host_best = max(METHODS[1:], key=lambda m: val(m, "test_T1", "host_hour_src", "pr_auc"))
lines = [
 f"- **Novelty is informative but not sufficient.** {pct(pos_new)} of T1 red-team edge-hours are on edges never seen before, versus "
 f"{pct(new_all, 2)} of all T1 edges ({pos_new / new_all:,.0f}× enrichment). The other {pct(1 - pos_new)} are repeats of edges the attacker "
 f"already used, which novelty cannot flag a second time. Benign new edges still outnumber red-team ones by far, which caps precision.",
 f"- **Ranking quality.** Best T1 PR-AUC: **{best}** {pr[best]:.4f} ({pr[best] / rate:,.0f}× random); ROC-AUC is high for all heuristics "
 f"(≥ {min(val(m, 'test_T1', 'edge_hour', 'roc_auc') for m in METHODS[1:]):.3f}), but with 1 positive per {1 / rate:,.0f} edges ROC-AUC says little. "
 f"Precision@100 is at most {max(val(m, 'test_T1', 'edge_hour', 'precision@100') for m in METHODS):.3f}.",
 f"- **Frozen thresholds expose non-stationary scores.** With the budget set to {B} alerts/day on validation, "
 + ", ".join(f"{m} produces {at(m, 'alerts_per_day'):,.0f} alerts/day on T1" for m in METHODS[1:])
 + (f". {', '.join(drift)} exceed the budget by far, because their score scale grows with t (−log(1/(1+t))), so a threshold from "
    f"earlier hours is crossed by every new edge later. A deployable score must be stationary or recalibrated." if drift else "."),
 f"- **Within budget**, train_rarity reaches recall {pct(at('train_rarity', 'recall'), 2)} and novelty {pct(at('novelty', 'recall'), 2)} "
 f"at {B}/day; event-level recall {pct(val('train_rarity', 'test_T1', 'event', f'recall@B{B}'), 2)} / {pct(val('novelty', 'test_T1', 'event', f'recall@B{B}'), 2)}.",
 f"- **Without C17693** (positive rate {rate_ex:.1e}), the best PR-AUC drops to "
 f"{max(val(m, 'test_T1', 'edge_hour', 'pr_auc', 'excl_C17693') for m in METHODS[1:]):.1e}. The heuristics mostly detect that one "
 f"low-activity host fanning out to many new destinations.",
 f"- **Host level:** {host_best} is best at ranking red-team SOURCE host-hours (PR-AUC {val(host_best, 'test_T1', 'host_hour_src', 'pr_auc'):.4f}), "
 f"consistent with lateral movement appearing as a burst of new destinations from one host.",
 f"- **What the learned model must improve:** separate malicious from benign new edges using the context the heuristics ignore "
 f"(source host's recent processes, DNS and flows, the user and auth type on the edge, the destination's role), produce a stationary score "
 f"so validation thresholds hold at test time, and beat {best} on T1 PR-AUC and Precision@k at the same budgets."]
show_md(chr(10).join(lines))
""")

B.write(Path(__file__).resolve().parent / "03_baselines.ipynb")
