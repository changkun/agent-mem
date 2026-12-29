"""Shared matplotlib style for every figure in the paper.

Colours are a validated colour-blind-safe order. Use them in this order and
never cycle. A given entity (a model or a harness) keeps its colour in every
figure; see MODEL_COLOR and HARNESS_COLOR.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600",
    "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

HARNESS_COLOR = {
    "FULL": INK2,      # reference arm, neutral
    "SUM": BLUE,
    "IDX": ORANGE,
    "GREP": AQUA,
    "BIDX": YELLOW,
    "REBUILD": MAGENTA,
}
HARNESS_MARK = {"FULL": "s", "SUM": "o", "IDX": "^", "GREP": "D", "BIDX": "v", "REBUILD": "P"}

MODEL_COLOR = {
    "claude-haiku-4-5": YELLOW,
    "claude-haiku-5-5": BLUE,
    "claude-sonnet-5-6": ORANGE,
    "claude-opus-5-6": AQUA,
}
MODEL_LABEL = {
    "claude-haiku-4-5": "Haiku 4.5",
    "claude-haiku-5-5": "Haiku 5.5",
    "claude-sonnet-5-6": "Sonnet 5.6",
    "claude-opus-5-6": "Opus 5.6",
}


def use():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "axes.linewidth": 0.7,
        "lines.linewidth": 1.6, "lines.markersize": 5,
        "legend.frameon": False, "legend.fontsize": 7,
        "pdf.fonttype": 42,
    })
    return plt
