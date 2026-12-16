"""Plot the matched latency-validity intervention."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

from style import (
    GRID,
    INK,
    LIGHT_GRAY,
    MID_GRAY,
    PALE_TEAL,
    TEAL,
    save_pub,
    setup_ieee_style,
    style_axes,
)


REFERENCE = "PROGRESS_LP"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def plot_primary_drift(source: Path, output_dir: Path) -> list[str]:
    rows = [row for row in read_rows(source) if row["method"] == REFERENCE]
    rows.sort(key=lambda row: int(row["delay_slots"]))
    if len(rows) != 5:
        raise ValueError("dose-response data must contain five delays")

    delay = np.array([float(row["delay_slots"]) for row in rows])
    hazard = np.array([float(row["hazard_mean"]) for row in rows])
    nohazard = np.array([float(row["nohazard_mean"]) for row in rows])
    interaction = np.array([float(row["mean_interaction"]) for row in rows])
    ci_low = np.array([float(row["ci_low"]) for row in rows])
    ci_high = np.array([float(row["ci_high"]) for row in rows])

    fig, ax = plt.subplots(figsize=(3.52, 2.25))
    fig.subplots_adjust(left=0.145, right=0.855, bottom=0.19, top=0.82)
    style_axes(ax)

    ax.fill_between(
        delay,
        hazard,
        nohazard,
        color=LIGHT_GRAY,
        alpha=0.30,
        linewidth=0,
        zorder=1,
    )
    ax.plot(
        delay,
        nohazard,
        color=MID_GRAY,
        linestyle="--",
        linewidth=1.05,
        marker="o",
        markersize=3.3,
        markerfacecolor="white",
        markeredgewidth=0.7,
        label="no post-generation invalidation",
        zorder=3,
    )
    ax.plot(
        delay,
        hazard,
        color=INK,
        linestyle="-",
        linewidth=1.15,
        marker="s",
        markersize=3.1,
        markerfacecolor=INK,
        markeredgewidth=0.6,
        label="post-generation invalidation",
        zorder=4,
    )
    for x, y0, y1 in zip(delay, hazard, nohazard, strict=True):
        ax.plot(
            [x, x],
            [y0, y1],
            color=MID_GRAY,
            linestyle=":" ,
            linewidth=0.55,
            zorder=2,
        )

    ax.set_xlim(-0.25, 6.25)
    ax.set_ylim(0.32, 0.66)
    ax.set_xticks(delay)
    ax.set_xlabel("receiver visibility delay (slots)")
    ax.set_ylabel("weighted safe completion rate")

    interaction_ax = ax.twinx()
    interaction_ax.axhline(0.0, color=GRID, linewidth=0.65, zorder=0)
    interaction_ax.fill_between(
        delay,
        ci_low,
        ci_high,
        color=PALE_TEAL,
        alpha=0.92,
        linewidth=0,
        zorder=1,
    )
    interaction_ax.plot(
        delay,
        interaction,
        color=TEAL,
        linewidth=1.35,
        marker="D",
        markersize=3.0,
        markerfacecolor=TEAL,
        markeredgecolor=TEAL,
        zorder=5,
    )
    interaction_ax.set_ylim(-0.056, 0.010)
    interaction_ax.set_yticks([-0.05, -0.03, -0.01, 0.0])
    interaction_ax.set_ylabel(r"latency $\times$ validity interaction", color=TEAL)
    interaction_ax.tick_params(axis="y", colors=TEAL)
    interaction_ax.spines["right"].set_color(TEAL)
    interaction_ax.spines["right"].set_linewidth(0.65)
    interaction_ax.spines["top"].set_visible(False)
    interaction_ax.spines["bottom"].set_visible(False)
    interaction_ax.spines["left"].set_visible(False)
    interaction_ax.text(
        6.0,
        interaction[-1] - 0.002,
        f"${interaction[-1]:.3f}$",
        color=TEAL,
        fontsize=5.2,
        ha="right",
        va="top",
    )

    quantile_ms = {
        "p25": 2264.09470025,
        "p50": 3114.3195235,
        "p75": 5796.73054975,
        "p95": 8117.1844769,
    }
    for label, milliseconds in quantile_ms.items():
        x = milliseconds / 1500.0
        ax.scatter(
            [x],
            [1.035],
            transform=ax.get_xaxis_transform(),
            marker="v",
            s=11,
            color=TEAL,
            edgecolor=TEAL,
            clip_on=False,
            zorder=6,
        )
        ax.text(
            x,
            1.075,
            label,
            transform=ax.get_xaxis_transform(),
            color=TEAL,
            fontsize=4.4,
            ha="center",
            va="bottom",
            clip_on=False,
        )
    ax.text(
        0.0,
        1.075,
        "Qwen latency",
        transform=ax.transAxes,
        color=TEAL,
        fontsize=4.4,
        ha="left",
        va="bottom",
        clip_on=False,
    )

    interaction_handle = mlines.Line2D(
        [],
        [],
        color=TEAL,
        marker="D",
        markersize=2.8,
        linewidth=1.15,
        label="interaction (95% CI)",
    )
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles=handles + [interaction_handle],
        labels=labels + ["interaction (95% CI)"],
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.0, 0.0),
        borderaxespad=0.25,
        handlelength=1.8,
    )
    ax.text(
        0.98,
        0.97,
        "100 paired seeds",
        transform=ax.transAxes,
        color=MID_GRAY,
        fontsize=4.6,
        ha="right",
        va="top",
    )

    return save_pub(
        fig,
        output_dir / "fig2_latency_validity_drift",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    setup_ieee_style()
    for path in plot_primary_drift(args.source, args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
