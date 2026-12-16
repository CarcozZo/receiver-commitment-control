"""Shared IEEE-style settings for the experimental figures."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt


TEAL = "#007C78"
INK = "#1F2933"
GRID = "#DCE3E8"
MID_GRAY = "#6F7882"
LIGHT_GRAY = "#CBD2D8"
PALE_TEAL = "#DCEFED"


def setup_ieee_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "font.size": 6.2,
            "axes.labelsize": 6.2,
            "xtick.labelsize": 5.2,
            "ytick.labelsize": 5.2,
            "legend.fontsize": 4.8,
            "axes.linewidth": 0.58,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "receiver-service",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def style_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.42, zorder=0)
    ax.tick_params(colors=INK, labelcolor=INK)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(INK)
        spine.set_linewidth(0.58)


def save_pub(
    fig: plt.Figure, stem: Path, png_dpi: int = 520, *, crop: bool = True
) -> list[str]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    exports: list[str] = []
    bounds = {"bbox_inches": "tight", "pad_inches": 0.025} if crop else {}
    # Timestamps otherwise change the file even when the plot is identical.
    metadata = {".pdf": {"CreationDate": None}, ".svg": {"Date": None}, ".png": {}}
    for suffix, attributes in metadata.items():
        path = stem.with_suffix(suffix)
        fig.savefig(path, dpi=png_dpi, metadata=attributes, **bounds)
        exports.append(str(path))
    plt.close(fig)
    return exports


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
