"""Draw the two architecture diagrams of docs/report.md -> reports/figures/model/*.png.

    python scripts/architecture_figures.py

The sizes in the boxes are those of configs/model.yaml; the parameter counts are read from the model itself.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.train.common import build_model, count_parameters  # noqa: E402

OUT = ROOT / "reports" / "figures" / "model"
INK, MUTED, LINE = "#191919", "#555555", "#8a8a8a"
DATA, LEARNED, RESULT = ("#f3f3f3", "#c4c4c4"), ("#e4effc", "#257de0"), ("#fdeee4", "#f47230")     # (fill, border)


def box(ax, x, y, w, h, title, text="", kind=LEARNED, size=8.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc=kind[0], ec=kind[1], lw=1))
    if text:
        lines = text.count("\n") + 1
        ax.text(x + w / 2, y + h / 2 + 1.05 * lines, title, ha="center", va="center", fontsize=size, weight="bold", color=INK)
        ax.text(x + w / 2, y + h / 2 - 1.15, text, ha="center", va="center", fontsize=size - 1, color=MUTED, linespacing=1.3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=size, color=INK, linespacing=1.3)


def arrow(ax, *points):
    xs, ys = zip(*points)
    if len(points) > 2:
        ax.plot(xs[:-1], ys[:-1], color=LINE, lw=1.1, solid_joinstyle="round")
    ax.annotate("", points[-1], points[-2], arrowprops={"arrowstyle": "-|>", "color": LINE, "lw": 1.1, "shrinkA": 0, "shrinkB": 0})


def canvas(width, height, xmax, ymax):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def overview(k: dict[str, str]):
    fig, ax = canvas(8.6, 5.7, 100, 66)
    ax.add_patch(FancyBboxPatch((1, 24.5), 98, 40.5, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec="#c4c4c4", lw=1, ls=(0, (4, 3))))
    ax.text(3, 62.3, "Repeated for each of the 24 previous hours, with the same weights", fontsize=8.6, color=INK, weight="bold", va="center")
    rows = [("Logins", "graph: 26 features per computer,\n28 per connection", "AuthGNN", f"2 graph layers · {k['auth_encoder']}"),
            ("Processes", "up to 128 events per computer", "ProcessTransformer", f"2 layers, 4 heads · {k['process_encoder']}"),
            ("Network flows", "60 minutes × 27 features", "FlowCNN", f"2 convolutions · {k['flow_encoder']}"),
            ("DNS", "up to 32 lookups per computer", "DNSGRU", f"bidirectional GRU · {k['dns_encoder']}")]
    for i, (source, detail, encoder, info) in enumerate(rows):
        y = 52 - 8.6 * i
        box(ax, 3, y, 27, 7.2, source, detail, DATA)
        arrow(ax, (30, y + 3.6), (35, y + 3.6))
        box(ax, 35, y, 24, 7.2, encoder, info)
        arrow(ax, (59, y + 3.6), (66, y + 3.6))
        ax.text(62.3, y + 4.6, "128", fontsize=7.2, color=MUTED, ha="center")
    box(ax, 66, 26.2, 15, 33, "Fusion", f"4 × 128 numbers\n+ 4 presence bits\n516 → 128 → 128\n\n{k['fusion']}")
    arrow(ax, (81, 42.7), (85, 42.7))
    box(ax, 85, 34, 12.5, 17.4, "Per computer", "one vector\nof 128\nfor this hour", DATA)
    arrow(ax, (91.2, 34), (91.2, 21.5), (13, 21.5), (13, 17))
    ax.text(50, 22.4, "24 vectors per computer, in time order", fontsize=7.6, color=MUTED, ha="center")
    box(ax, 3, 5, 20, 12, "Alignment", "same computer, same row\nin all 24 hours", DATA)
    arrow(ax, (23, 11), (28, 11))
    box(ax, 28, 5, 20, 12, "TemporalGRU", f"24 steps → one memory\nvector of 128 · {k['temporal']}")
    arrow(ax, (48, 11), (53, 11))
    box(ax, 53, 5, 22, 12, "EdgeScorer", f"A, B and A ⊙ B\n384 → 128 → 1 · {k['edge_scorer']}")
    arrow(ax, (75, 11), (80, 11))
    box(ax, 80, 5, 17.5, 12, "Anomaly score", "= − logit of\n“A logs into B”", RESULT)
    for x, kind, label in ((3, DATA, "data or fixed operation"), (27, LEARNED, "learned part"), (43, RESULT, "output")):
        ax.add_patch(FancyBboxPatch((x, 1.1), 2, 1.5, boxstyle="round,pad=0,rounding_size=0.3", fc=kind[0], ec=kind[1], lw=1))
        ax.text(x + 2.8, 1.85, label, fontsize=7.4, color=MUTED, va="center")
    return fig


def encoders():
    cols = [("AuthGNN", ["Computer features\n26", "Linear 26 → 128, ReLU\nLinear 128 → 128", "GINE layer 1\nedges: Linear 28 → 128\nMLP 128 → 128 → 128",
                         "ReLU, dropout, add input\nLayerNorm", "GINE layer 2\nsame structure", "ReLU, dropout, add input\nLayerNorm"]),
            ("ProcessTransformer", ["129 positions\nCLS + up to 128 events", "Sum of 4 embeddings\nprogram, start/end,\nuser type, position", "Transformer layer 1\n4 heads, feed-forward 256",
                                    "Transformer layer 2\nsame structure", "Keep the CLS position", "Add MLP of 5 counts\nLayerNorm"]),
            ("FlowCNN", ["60 minutes × 27 features", "Conv1d 27 → 64, kernel 5\nGELU, dropout", "Conv1d 64 → 128, kernel 3\nGELU", "Average over\nthe 60 minutes", "Add MLP of 3 counts\nLayerNorm"]),
            ("DNSGRU", ["33 positions\nCLS + up to 32 lookups", "Embedding 561 → 128\ndropout", "Bidirectional GRU\n64 forward + 64 backward", "Average over\nreal positions", "Add MLP of 3 counts\nLayerNorm"])]
    fig, ax = canvas(8.6, 6.0, 100, 70)
    for c, (name, steps) in enumerate(cols):
        x = 1.5 + 24.6 * c
        ax.text(x + 11.5, 67.6, name, ha="center", va="center", fontsize=9.6, weight="bold", color=INK)
        for i, step in enumerate(steps):
            y = 57.5 - 9.6 * i
            box(ax, x, y, 23, 7.6, step, kind=DATA if i == 0 or step.startswith(("Average", "Keep")) else LEARNED, size=7.6)
            arrow(ax, (x + 11.5, y), (x + 11.5, y - 2 if i < len(steps) - 1 else 6.2))
        box(ax, x, 1, 23, 5.2, "128 numbers per computer", kind=RESULT, size=7.8)
    return fig


def main():
    model = build_model()
    k = {name: f"{count_parameters(part):,} param." for name, part in model.named_children()}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fig in (("architecture", overview(k)), ("encoders", encoders())):
        fig.savefig(OUT / f"{name}.png", dpi=190, facecolor="white")
    print(f"{count_parameters(model):,} parameters -> {OUT}")


if __name__ == "__main__":
    main()
