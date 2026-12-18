"""Shared matplotlib/seaborn styling and civic palette helpers."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "sky": "#2B7BBA",
    "amber": "#E09F3E",
    "coral": "#D1495B",
    "sage": "#4F772D",
    "slate": "#5C6B73",
    "light_bg": "#F8FAFC",
}

SEGMENT_COLORS = [
    "#1B365D",  # Deep Navy
    "#008080",  # Teal
    "#E09F3E",  # Amber
    "#D1495B",  # Coral
    "#2B7BBA",  # Civic Blue
    "#6A4C93",  # Plum
]


def apply_civic_theme() -> None:
    """Apply clean, publication-ready matplotlib & seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 180,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "grid.alpha": 0.45,
        }
    )


def save_figure(fig: plt.Figure, path: str | Path) -> Path:
    """Save a matplotlib figure cleanly and close it to free memory."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return out_path
