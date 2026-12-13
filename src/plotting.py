"""Shared chart style and saving, so every figure in the project looks the same."""
from pathlib import Path

import matplotlib.pyplot as plt

# Colors (validated categorical palette, light mode)
BLUE = "#257de0"     # main series
ORANGE = "#f47230"   # second series / highlight
GRAY = "#b4b2a9"     # background context (raw, noisy data)
TEXT = "#191919"
TEXT_MUTED = "#666666"

FIGURES = Path(__file__).resolve().parent.parent / "figures"


def apply_style():
    """Clean, minimal defaults: light grid, no top/right borders, readable text."""
    plt.rcParams.update({
        "figure.figsize": (10, 4.5),
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "normal",
        "axes.titlelocation": "left",
        "axes.labelcolor": TEXT_MUTED,
        "axes.edgecolor": "#d3d1c7",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#ecebe6",
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "lines.linewidth": 2,
        "legend.frameon": False,
    })


def save_fig(fig, name):
    """Save a figure to figures/<name>.png and return the path."""
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    return path
