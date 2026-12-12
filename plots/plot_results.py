"""Render the controller, portfolio, runtime, and network figures."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

import plot_network as net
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
    write_csv,
)


PROPOSED = "CSDC-CDBB"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _operating_summaries(source: Path) -> dict[str, dict[str, float]]:
    rows = read_csv(source)
    by_method: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_method[row["method"]].append(row)
    progress = {row["scenario"]: row for row in rows if row["label"] == "Progress"}
    summaries: dict[str, dict[str, float]] = {}
    for points in by_method.values():
        label = points[0]["label"]
        service = [f(row, "service_valid_fraction") for row in points]
        gain = [
            f(row, "task_per_source") - f(progress[row["scenario"]], "task_per_source")
            for row in points
        ]
        unsafe = [
            f(progress[row["scenario"]], "unsafe_per_request")
            - f(row, "unsafe_per_request")
            for row in points
        ]
        summaries[label] = {
            "service_min": min(service),
            "service_max": max(service),
            "task_gain": float(np.mean(gain)),
            "unsafe_reduction": float(np.mean(unsafe)),
        }
    return summaries


def _draw_operating_points(
    ax: plt.Axes,
    summaries: dict[str, dict[str, float]],
    *,
    labels: bool,
    compact: bool,
) -> None:
    unsafe_scale = max(max(0.0, row["unsafe_reduction"]) for row in summaries.values())
    key_labels = {PROPOSED, "Progress", "CSEC", "SACC", "Chance", "Risk-ACT"}
    offsets = {
        PROPOSED: (5, 7),
        "Progress": (-33, 4),
        "CSEC": (4, -9),
        "SACC": (-28, 4),
        "Chance": (4, 4),
        "Risk-ACT": (4, -8),
    }
    for label, row in summaries.items():
        proposed = label == PROPOSED
        emphasized = label in key_labels
        color = TEAL if proposed else (INK if emphasized else MID_GRAY)
        alpha = 1.0 if proposed else (0.88 if emphasized else 0.55)
        reduction = max(0.0, row["unsafe_reduction"])
        size = 17.0 + 58.0 * (
            np.sqrt(reduction / unsafe_scale) if unsafe_scale > 0 else 0.0
        )
        x, xmax, y = row["service_min"], row["service_max"], row["task_gain"]
        ax.hlines(
            y,
            x,
            xmax,
            color=color,
            linewidth=1.05 if proposed else 0.55,
            alpha=alpha,
            zorder=2,
        )
        ax.scatter(
            [x],
            [y],
            s=size * (0.76 if compact else 1.0),
            marker="D" if label == "Progress" else "o",
            facecolor=TEAL if proposed else "white",
            edgecolor=color,
            linewidth=1.2 if proposed else 0.68,
            alpha=alpha,
            zorder=5 if proposed else 3,
        )
        if labels and emphasized:
            ax.annotate(
                label,
                (x, y),
                xytext=offsets[label],
                textcoords="offset points",
                fontsize=4.8 if proposed else 4.2,
                color=color,
                fontweight="bold" if proposed else "normal",
                arrowprops=(
                    {"arrowstyle": "-", "color": color, "linewidth": 0.42}
                    if proposed or label in {"CSEC", "SACC"}
                    else None
                ),
                zorder=6,
            )


def plot_rq2(source: Path, output: Path) -> list[str]:
    summaries = _operating_summaries(source)
    fig, ax = plt.subplots(figsize=(3.48, 2.34))
    fig.subplots_adjust(left=0.17, right=0.985, bottom=0.20, top=0.90)
    style_axes(ax)
    focus_xlim = (0.755, 0.835)
    focus_ylim = (0.605, 0.765)
    ax.axvspan(0.8, focus_xlim[1], color=PALE_TEAL, alpha=0.56, zorder=0)
    ax.axvline(0.8, color=TEAL, linewidth=0.72, linestyle=(0, (3, 2)))
    _draw_operating_points(ax, summaries, labels=True, compact=False)
    ax.set_xlim(*focus_xlim)
    ax.set_ylim(*focus_ylim)
    ax.set_xlabel("worst-regime service-valid fraction")
    ax.set_ylabel("mean task gain / source vs Progress")
    ax.text(
        0.802,
        0.758,
        "service-valid region",
        color=TEAL,
        fontsize=4.4,
        va="top",
    )
    peer = [summaries[name] for name in ("CSEC", "SCDC", "SGCC")]
    ax.annotate(
        "service-aware cluster",
        (float(np.mean([r["service_min"] for r in peer])),
         float(np.mean([r["task_gain"] for r in peer]))),
        xytext=(18, -17),
        textcoords="offset points",
        color=MID_GRAY,
        fontsize=4.1,
        arrowprops={"arrowstyle": "-", "color": MID_GRAY, "linewidth": 0.42},
    )

    inset = ax.inset_axes([0.055, 0.075, 0.32, 0.34])
    style_axes(inset)
    _draw_operating_points(inset, summaries, labels=False, compact=True)
    inset.add_patch(
        Rectangle(
            (focus_xlim[0], focus_ylim[0]),
            focus_xlim[1] - focus_xlim[0],
            focus_ylim[1] - focus_ylim[0],
            fill=False,
            edgecolor=TEAL,
            linewidth=0.75,
            linestyle=(0, (3, 2)),
            zorder=8,
        )
    )
    inset.set_xlim(0.36, 1.02)
    inset.set_ylim(-0.08, 1.76)
    inset.set_xticks([0.4, 0.7, 1.0])
    inset.set_yticks([0.0, 0.8, 1.6])
    inset.tick_params(labelsize=3.7, length=1.2)
    inset.set_xlabel("")
    inset.set_ylabel("")
    inset.text(0.96, 0.95, "global context", transform=inset.transAxes,
               fontsize=3.8, color=INK, va="top", ha="right")

    handles = [
        mlines.Line2D([], [], color=TEAL, marker="o", markerfacecolor=TEAL,
                      linewidth=1.1, label="CSDC"),
        mlines.Line2D([], [], color=MID_GRAY, marker="o", markerfacecolor="white",
                      linewidth=0.6, label="others"),
        mlines.Line2D([], [], color=INK, linewidth=0.8, label="range"),
    ]
    fig.legend(
        handles=handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.965),
        ncol=3,
        fontsize=4.25,
        handlelength=1.0,
        handletextpad=0.34,
        columnspacing=1.52,
        borderaxespad=0,
    )
    return save_pub(fig, output / "fig3_operating_region")


HEADROOM_X = {"singleton_visible": 0.0, "pair_boundary": 1.0, "high_coverage": 2.0}
COMPOSITIONS = {"m03": (-0.20, "o", "$m=3$"), "m08": (0.0, "s", "$m=8$"), "m12": (0.20, "^", "$m=12$")}


def plot_rq3(summary_path: Path, output: Path) -> list[str]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (
        int(summary.get("completed_instances", -1)) != 360
        or not summary.get("all_oracle_audits_pass")
    ):
        raise ValueError("portfolio summary is incomplete")
    cells = {tuple(key.split("__")): value for key, value in summary["cells"].items()}
    max_regret = max(float(row["mean_true_objective_regret"]) for row in cells.values())

    fig, ax = plt.subplots(figsize=(3.48, 2.14))
    fig.subplots_adjust(left=0.17, right=0.975, bottom=0.22, top=0.85)
    style_axes(ax)
    ax.axvspan(0.55, 1.45, color=PALE_TEAL, alpha=0.55, zorder=0)
    ax.axvline(0.5, color=GRID, linewidth=0.55)
    ax.axvline(1.5, color=GRID, linewidth=0.55)
    for obligation, y in (("low", 0.0), ("high", 1.0)):
        for headroom, x in HEADROOM_X.items():
            for composition, (dx, marker, _) in COMPOSITIONS.items():
                row = cells[(headroom, composition, obligation)]
                rate = float(row["act_set_disagreement_rate"])
                regret = float(row["mean_true_objective_regret"])
                size = 22.0 + 78.0 * np.sqrt(regret / max_regret) if max_regret else 22.0
                if rate <= 1e-12:
                    face, edge, alpha = "white", MID_GRAY, 0.90
                elif rate < 0.5:
                    face, edge, alpha = PALE_TEAL, TEAL, 1.0
                else:
                    face, edge, alpha = TEAL, TEAL, 1.0
                ax.scatter(
                    [x + dx], [y], s=size, marker=marker, facecolor=face,
                    edgecolor=edge, linewidth=1.0 if rate > 0 else 0.65,
                    alpha=alpha, zorder=4,
                )
    ax.set_xlim(-0.42, 2.42)
    ax.set_ylim(-0.46, 1.46)
    ax.set_xticks([0, 1, 2], ["singleton\nvisible", "pair\nboundary", "high\ncoverage"])
    ax.set_yticks([0, 1], ["low", "high"])
    ax.set_xlabel("lower-tail certificate headroom")
    ax.set_ylabel("service obligation")
    ax.annotate("100% / 1.55", (-0.20, 1.0), xytext=(-16, 17),
                textcoords="offset points", color=TEAL, fontsize=4.4,
                arrowprops={"arrowstyle": "-", "color": TEAL, "linewidth": 0.42})
    ax.annotate("100% / 5.28", (1.0, 1.0), xytext=(0, 19),
                textcoords="offset points", ha="center", color=TEAL,
                fontsize=4.6, fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": TEAL, "linewidth": 0.42})
    ax.text(2.0, 1.18, "0% / 0", ha="center", fontsize=4.2, color=MID_GRAY)

    shape_handles = [
        mlines.Line2D([], [], color=INK, linestyle="None", marker=marker,
                      markerfacecolor="white", label=label)
        for _, marker, label in COMPOSITIONS.values()
    ]
    encoding_handles = [
        mlines.Line2D([], [], color=TEAL, linestyle="None", marker="o",
                      markerfacecolor=TEAL, label="filled: change"),
        mlines.Line2D([], [], color=INK, linestyle="None", marker="o",
                      markersize=6.5, markerfacecolor="white", label="size: regret"),
    ]
    fig.legend(
        handles=shape_handles, frameon=False,
        loc="upper center", bbox_to_anchor=(0.52, 0.982), ncol=3,
        fontsize=4.15, markerscale=0.82,
        handlelength=0.88, handletextpad=0.34, columnspacing=1.45,
        borderaxespad=0,
    )
    fig.legend(
        handles=encoding_handles, frameon=False,
        loc="upper center", bbox_to_anchor=(0.52, 0.925), ncol=2,
        fontsize=4.05, markerscale=0.82,
        handlelength=0.88, handletextpad=0.34, columnspacing=1.55,
        borderaxespad=0,
    )
    return save_pub(fig, output / "fig4_portfolio_activation")


def empirical_cdf(values: list[float], grid: np.ndarray) -> np.ndarray:
    data = np.asarray(sorted(values))
    return np.searchsorted(data, grid, side="right") / len(data)


def plot_rq4(runtime_path: Path, exactness_path: Path, output: Path) -> list[str]:
    rows = read_csv(runtime_path)
    exactness = json.loads(exactness_path.read_text(encoding="utf-8"))
    by_label: dict[str, list[float]] = defaultdict(list)
    csdc_scenario: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = f(row, "max_controller_seconds")
        by_label[row["label"]].append(value)
        if row["label"] == PROPOSED:
            csdc_scenario[row["scenario"]].append(value)
    all_values = [v for values in by_label.values() for v in values]
    grid = np.geomspace(max(1e-4, min(all_values) * 0.8), max(all_values) * 1.25, 450)

    fig, ax = plt.subplots(figsize=(3.48, 2.20))
    fig.subplots_adjust(left=0.16, right=0.975, bottom=0.20, top=0.82)
    style_axes(ax)
    ax.set_xscale("log")

    background = [empirical_cdf(values, grid) for label, values in by_label.items()
                  if label not in {PROPOSED, "SCDC", "SGCC", "CSEC", "Progress"}]
    envelope = np.vstack(background)
    specs = {
        "SCDC": (INK, "--", 0.9),
        "SGCC": (MID_GRAY, "-.", 0.9),
        "CSEC": (INK, (0, (4, 1.5)), 0.9),
        "Progress": (MID_GRAY, ":", 1.0),
        PROPOSED: (TEAL, "-", 2.0),
    }
    ax.axvspan(grid[0], 0.375, color=PALE_TEAL, alpha=0.26, zorder=0)
    ax.fill_between(grid, np.min(envelope, axis=0), np.max(envelope, axis=0),
                    color=LIGHT_GRAY, alpha=0.50, label="other baselines")
    for label, (color, ls, width) in specs.items():
        ax.plot(grid, empirical_cdf(by_label[label], grid), color=color,
                linestyle=ls, linewidth=width, label=label,
                zorder=3 if label == PROPOSED else 2)
    ax.set_ylim(0, 1.01)
    ax.set_xlim(max(0.015, grid[0]), 2.2)
    ax.axvline(0.375, color=INK, linestyle=(0, (3, 2)), linewidth=0.75)
    ax.axvline(1.5, color=TEAL, linestyle=(0, (1, 2)), linewidth=0.75)
    ax.text(0.355, 0.08, "0.375-s budget", fontsize=4.0, color=INK,
            rotation=90, va="bottom", ha="right")
    ax.text(1.58, 0.08, "1.5-s epoch", fontsize=4.0, color=TEAL,
            rotation=90, va="bottom")
    ax.text(2.10, 0.965, "BCVF tail $\\rightarrow$", fontsize=3.9,
            color=MID_GRAY, ha="right", va="top")
    marker_map = {"balanced": "o", "delayed_verification": "s", "network_scarcity": "^"}
    for scenario, values in csdc_scenario.items():
        p95 = float(np.quantile(values, 0.95))
        ax.scatter([p95], [0.95], marker=marker_map[scenario], s=22,
                   facecolor=TEAL, edgecolor="white", linewidth=0.5, zorder=5)
    ax.text(0.74, 0.08,
            f"{exactness['oracle_compared_calls']}/{exactness['oracle_compared_calls']} oracle matches",
            transform=ax.transAxes, ha="right", va="bottom", color=INK,
            fontsize=3.8)
    ax.set_ylabel("empirical CDF")
    fig.supxlabel("episode-maximum controller time (s, log scale)", y=0.055, fontsize=6.2)
    handles, labels = ax.get_legend_handles_labels()
    order = [5, 1, 2, 3, 4, 0]
    compact_labels = ["CSDC", "SCDC", "SGCC", "CSEC", "Progress", "other"]
    fig.legend([handles[i] for i in order], compact_labels,
               frameon=False, loc="upper center", bbox_to_anchor=(0.52, 0.982),
               ncol=3, fontsize=4.05, columnspacing=1.40, handlelength=1.00,
               handletextpad=0.34, labelspacing=0.16, borderaxespad=0)
    return save_pub(fig, output / "fig5_runtime")


def plot_rq5(per_run_path: Path, ci_path: Path, output: Path) -> list[str]:
    rows = net.read_csv(per_run_path)
    cis = net.ci_index(net.read_csv(ci_path))
    means = net.aggregate(rows)
    for method in net.METHODS:
        for regime in net.REGIMES:
            for metric in ("traffic_bytes", "p95_latency_ms", "shared_queue_mean"):
                if (method, regime, metric) not in cis:
                    raise ValueError(f"missing CI: {method}/{regime}/{metric}")
    displacements: dict[tuple[str, str], dict[str, float]] = {}
    for mi, method in enumerate(("bcvf", "sgcc", "csdc")):
        for ri, regime in enumerate(net.REGIMES):
            displacements[(method, regime)] = net.paired_displacement(
                rows, method, regime, seed=20260831 + mi * 10 + ri
            )

    fig, ax = plt.subplots(figsize=(3.48, 2.30))
    fig.subplots_adjust(left=0.18, right=0.975, bottom=0.20, top=0.85)
    style_axes(ax)
    ax.set_facecolor("white")
    ax.add_patch(Rectangle((6.0, 17.0), 17.0, 22.0, facecolor=PALE_TEAL,
                           edgecolor="none", alpha=0.38, zorder=0))
    for regime in net.REGIMES:
        target = displacements[("csdc", regime)]
        for method, ls in (("bcvf", "-"), ("sgcc", (0, (3, 2)))):
            source = displacements[(method, regime)]
            ax.plot([source["traffic_reduction_pct"], target["traffic_reduction_pct"]],
                    [source["queue_reduction_pct"], target["queue_reduction_pct"]],
                    color=MID_GRAY, linewidth=0.52, linestyle=ls, alpha=0.72, zorder=1)

    max_latency = max(abs(row["latency_improvement_ms"]) for row in displacements.values())
    offsets = {"adequate": (4, -9), "delayed_scarce": (4, 5), "bursty_bottleneck": (-30, 5)}
    for method in ("bcvf", "sgcc", "csdc"):
        color = net.METHOD_COLORS[method]
        for regime in net.REGIMES:
            row = displacements[(method, regime)]
            x, y = row["traffic_reduction_pct"], row["queue_reduction_pct"]
            xerr = np.asarray([[x-row["traffic_ci_low"]], [row["traffic_ci_high"]-x]])
            yerr = np.asarray([[y-row["queue_ci_low"]], [row["queue_ci_high"]-y]])
            ax.errorbar([x], [y], xerr=xerr, yerr=yerr, fmt="none", ecolor=color,
                        elinewidth=0.55 if method == "csdc" else 0.40,
                        capsize=1.2, alpha=0.86, zorder=3)
            gain = row["latency_improvement_ms"]
            size = 24.0 + 34.0 * np.sqrt(abs(gain) / max_latency)
            ax.scatter([x], [y], marker=net.REGIME_MARKERS[regime], s=size,
                       facecolor=color if gain >= 0 else "white", edgecolor=color,
                       linewidth=1.05 if method == "csdc" else 0.70,
                       zorder=5 if method == "csdc" else 4)
            if method == "csdc":
                ax.annotate(net.REGIME_LABELS[regime], (x, y), xytext=offsets[regime],
                            textcoords="offset points", color=TEAL, fontsize=4.5,
                            fontweight="bold", arrowprops={"arrowstyle": "-",
                            "color": TEAL, "linewidth": 0.42})
    ax.set_xlim(6.0, 22.7)
    ax.set_ylim(17.0, 39.0)
    ax.set_xlabel("scheduled-traffic reduction vs Progress (%)")
    ax.set_ylabel("shared-queue reduction vs Progress (%)")
    ax.text(6.35, 17.8, "Progress reference: (0, 0), outside focus",
            fontsize=3.9, color=MID_GRAY, va="bottom")
    ax.text(22.2, 38.2, "less traffic / smaller queue", color=TEAL,
            fontsize=4.3, ha="right", va="top")

    method_handles = [
        mlines.Line2D([], [], color=net.METHOD_COLORS[m], marker="o",
                      markerfacecolor=net.METHOD_COLORS[m] if m == "csdc" else "white",
                      linestyle="None", label=net.METHOD_LABELS[m])
        for m in ("bcvf", "sgcc", "csdc")
    ]
    regime_handles = [
        mlines.Line2D([], [], color=INK, marker=net.REGIME_MARKERS[r],
                      markerfacecolor="white", linestyle="None",
                      label=net.REGIME_LABELS[r]) for r in net.REGIMES
    ]
    fig.legend(handles=method_handles, frameon=False,
               loc="upper center", bbox_to_anchor=(0.52, 0.982), ncol=3,
               fontsize=4.15, handletextpad=0.34, handlelength=0.95,
               columnspacing=1.55, borderaxespad=0)
    fig.legend(handles=regime_handles, frameon=False,
               loc="upper center", bbox_to_anchor=(0.52, 0.925), ncol=3,
               fontsize=4.05, handletextpad=0.34, handlelength=0.95,
               columnspacing=1.25, borderaxespad=0)

    exports = save_pub(fig, output / "fig6_network_displacement")
    derived = [{"method": m, "regime": r, **row}
               for (m, r), row in displacements.items()]
    write_csv(output / "fig6_network_displacement.csv", derived)
    if not all(means[(m, r)]["on_time_ratio"] >= net.ON_TIME_GATES[r]
               for m in net.METHODS for r in net.REGIMES):
        raise ValueError("network data do not satisfy the registered on-time thresholds")
    return exports


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    setup_ieee_style()
    exports = {
        "operating_region": plot_rq2(
            args.source_root / "controller" / "operating_region.csv",
            args.output_dir,
        ),
        "portfolio_activation": plot_rq3(
            args.source_root / "portfolio" / "summary.json",
            args.output_dir,
        ),
        "runtime": plot_rq4(
            args.source_root / "controller" / "runtime_rows.csv",
            args.source_root / "controller" / "solver_exactness.json",
            args.output_dir,
        ),
        "network_displacement": plot_rq5(
            args.source_root / "network" / "per_run_metrics.csv",
            args.source_root / "network" / "clustered_ci.csv",
            args.output_dir,
        ),
    }
    (args.output_dir / "figure_index.json").write_text(
        json.dumps(exports, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(exports, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
