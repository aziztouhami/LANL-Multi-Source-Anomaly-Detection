"""Figures of docs/report.md, and the training history the demo app shows (checkpoints/ is not versioned).

    python src/eval/report_figures.py      # run after compare.py and failure_analysis.py

Reads reports/results/{comparison,failure_analysis}.csv and checkpoints/<run>/history.json.
Writes reports/figures/results/report_*.png and reports/results/training_history.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.utils import paths as P  # noqa: E402

FIGURES = ROOT / "reports" / "figures" / "results"
BLUE, GRAY, INK, MUTED = "#257de0", "#b4b4b4", "#191919", "#666666"
BASELINES = {"causal_rarity": "Rarity (causal)", "novelty": "Never seen before", "src_fanout": "New destinations of source",
             "train_rarity": "Rarity (training days)", "random": "Random"}
RUNS = {"full_short": "All four sources", "only_auth": "Logins only", "only_proc": "Processes only", "only_flows": "Flows only",
        "only_dns": "DNS only", "no_auth": "Without logins", "no_proc": "Without processes", "no_flows": "Without flows",
        "no_dns": "Without DNS", "fusion_mean": "Fusion: average", "fusion_attention": "Fusion: attention",
        "pair_history": "With pair history"}


def training_history() -> pl.DataFrame:
    rows = []
    for name in ["multi_source", *RUNS]:
        path = P.CHECKPOINTS / name / "history.json"
        if path.exists():
            rows += [{"run": name, "epoch": h["epoch"] + 1, "train_loss": h["train_loss"], "val_loss": h["val_loss"],
                      "val_ap": h["val_ap"]} for h in json.loads(path.read_text(encoding="utf-8"))]
    return pl.DataFrame(rows)


def clean(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#d0d0d0")
    ax.tick_params(length=0, colors=MUTED, labelsize=9)


def bars(ax, labels: list[str], values: list[float], title: str, highlight: set[str], line: float | None = None) -> None:
    y = range(len(labels))[::-1]
    ax.barh(y, values, height=0.6, color=[BLUE if name in highlight else GRAY for name in labels])
    for pos, v in zip(y, values):
        ax.annotate(f"{v:.2g}" if v >= 1e-4 else f"{v:.1e}", (v, pos), (5, 0), textcoords="offset points", va="center",
                fontsize=9, color=INK, zorder=3,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    if line is not None:
        ax.axvline(line, color=INK, lw=1, ls=(0, (4, 3)), zorder=2)
    ax.set_yticks(list(y), labels, color=INK)
    ax.set_xlim(0, max([*values, line or 0]) * 1.45)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.xaxis.set_major_locator(plt.MaxNLocator(3, steps=[1, 2, 5, 10]))
    clean(ax)


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES / f"report_{name}.png", dpi=180, facecolor="white")
    plt.close(fig)


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    table = pl.read_csv(P.RESULTS / "comparison.csv")
    value = {m: r for m, r in zip(table["method"], table.iter_rows(named=True))}

    history = training_history()
    if history.height:
        history.write_csv(P.RESULTS / "training_history.csv")
        h = history.filter(pl.col("run") == "multi_source")
        fig, (a, b) = plt.subplots(1, 2, figsize=(8, 2.8))
        a.plot(h["epoch"], h["train_loss"], color=GRAY, lw=2, label="training")
        a.plot(h["epoch"], h["val_loss"], color=BLUE, lw=2, label="validation")
        a.legend(frameon=False, fontsize=9)
        a.set_title("Loss", loc="left", fontsize=10)
        b.plot(h["epoch"], h["val_ap"], color=BLUE, lw=2, marker="o", ms=4)
        b.set_title("Validation average precision (training task)", loc="left", fontsize=10)
        for ax in (a, b):
            ax.set_xlabel("epoch", fontsize=9, color=MUTED)
            ax.set_xticks(h["epoch"].to_list())
            ax.grid(axis="y", color="#ececec")
            clean(ax)
        save(fig, "training")

    names = {"multi_source": "Our model", **BASELINES}
    shown = [m for m in table["method"] if m in names]
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
    for ax, part in zip(axes, ("T1", "T2")):
        order = sorted(shown, key=lambda m: -value[m][f"{part} pr_auc"])
        bars(ax, [names[m] for m in order], [value[m][f"{part} pr_auc"] for m in order], f"{part} PR-AUC", {"Our model"})
    save(fig, "main_results")

    runs = [m for m in RUNS if m in value]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 1.1 + 0.32 * len(runs)), sharey=True)
    for ax, (col, title, line) in zip(axes, (("val_link_ap", "Training task (validation AP)", None),
                                             ("T1 pr_auc", "T1 PR-AUC", value["causal_rarity"]["T1 pr_auc"]),
                                             ("T2 pr_auc", "T2 PR-AUC", value["causal_rarity"]["T2 pr_auc"]))):
        bars(ax, [RUNS[m] for m in runs], [value[m][col] for m in runs], title, {"All four sources"}, line)
    save(fig, "experiments")
    print(f"figures -> {FIGURES}\nruns with results: {', '.join(runs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
