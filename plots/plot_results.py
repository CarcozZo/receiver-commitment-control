"""Plot receiver control, the portfolio audit, runtime and network displacement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import NullFormatter

from figure_data import PROPOSED, activation, operating_region, runtimes
import plot_network as net
from style import INK, TEAL, save_pub, setup_ieee_style, style_axes, write_csv


def setup_plot_style():
    setup_ieee_style()
    mpl.rcParams.update(
        {
            "axes.labelsize": 6.6,
            "xtick.labelsize": 5.8,
            "ytick.labelsize": 5.8,
            "legend.fontsize": 5.8,
            "text.color": INK,
            "mathtext.fontset": "dejavuserif",
            "axes.unicode_minus": True,
        }
    )


GRAY = "#596773"
SOFT = "#eef6f5"
STROKE = "#a3afb8"
STEMS = {
    3: "fig3_operating_region",
    4: "fig4_portfolio_activation",
    5: "fig5_runtime",
    6: "fig6_packet_service",
}


def page(height):
    return plt.figure(figsize=(252 / 72, height / 72))


def axes(f, x, y, w, h, grid="both"):
    height = f.get_figheight() * 72
    ax = f.add_axes([x / 252, y / height, w / 252, h / height])
    style_axes(ax, grid)
    ax.tick_params(pad=2.0, length=2.4)
    ax.set_axisbelow(True)
    return ax


def word(f, x, y, label, **kwargs):
    h = f.get_figheight() * 72
    settings = {"ha": "center", "va": "center", "fontsize": 6.1}
    settings.update(kwargs)
    return f.text(x / 252, y / h, label, **settings)


def key(marker, edge, face, label, size=4.5):
    return Line2D(
        [],
        [],
        color=edge,
        marker=marker,
        mec=edge,
        mfc=face,
        ms=size,
        mew=0.82,
        ls="none",
        label=label,
    )


def save(f, number, output):
    return save_pub(f, output / STEMS[number], png_dpi=370, crop=False)


def plot_rq2(rows, output):
    SG88, SG89, SG98, SG99 = "SGCC $q_a=q_c=.8$", "SGCC $q_a=.8$", "SGCC $q_c=.8$", "SGCC"
    focus = [k for k, row in rows.items() if 0.75 <= row["service_min"] <= 0.84]
    cluster = [PROPOSED, "SCDC", SG88]
    # A shared label is valid only while the three markers coincide at print resolution.
    if (
        len(focus) != 10
        or len(
            {
                (
                    rows[k]["service_min"],
                    f"{rows[k]['task_gain']:.3f}",
                    f"{1000 * rows[k]['unsafe_reduction']:.1f}",
                )
                for k in cluster
            }
        )
        != 1
    ):
        raise ValueError("Update the operating-point labels for these inputs")

    def x(k):
        return round(rows[k]["service_min"] * 100, 6)

    def y(k):
        return rows[k]["task_gain"]

    def avoided(k):
        return 1000 * rows[k]["unsafe_reduction"]

    def mark(k):
        if k == PROPOSED:
            return "D", TEAL, TEAL, 5.0
        if rows[k]["frontier"]:
            return "o", INK, "white", 3.95
        if rows[k]["qualified"]:
            return "s", GRAY, "white", 4.0
        return "x", GRAY, GRAY, 4.7

    def scatter(ax, keys, scale=1):
        for k in sorted(keys, key=lambda n: n == PROPOSED):
            shape, edge, fill, size = mark(k)
            ax.plot(
                x(k),
                y(k),
                marker=shape,
                mec=edge,
                mfc=fill,
                ms=size * scale,
                mew=0.9 * scale,
                ls="none",
                zorder=6,
            )

    def legend(f):
        items = [
            key(*mark(k)[:3], txt, mark(k)[3])
            for k, txt in [
                (PROPOSED, "CSDC-CDBB"),
                ("CSEC", "Frontier peers"),
                ("SACC", "Other qualified"),
                ("BCVF", "Below 80%"),
            ]
        ]
        f.legend(
            handles=items,
            loc="upper center",
            bbox_to_anchor=(0.50, 0.999),
            ncol=4,
            frameon=False,
            handlelength=0.9,
            handletextpad=0.43,
            columnspacing=1.12,
            fontsize=5.8,
        )

    def full(f, left, bottom, w, h):
        a = axes(f, left, bottom, w, h)
        a.set(xlim=(36, 104), ylim=(-0.14, 1.78), xticks=[40, 60, 80, 100], yticks=[0, 0.8, 1.6])
        a.set_yticklabels(["0", ".8", "1.6"])
        a.tick_params(labelsize=4.85, length=1.5, pad=1.1)
        a.axvspan(80, 104, fc="#daeeeb", zorder=-1)
        a.axvline(80, lw=0.6, ls=(0, (2.5, 2)), color=TEAL)
        a.add_patch(Rectangle((75.1, 0.632), 9.2, 0.126, ec=TEAL, lw=0.65, fc="none", zorder=3))
        a.text(101, 1.46, f"All {len(rows)}", size=5.25, ha="right", va="center", color=INK)
        scatter(a, rows, scale=0.6)
        return a

    def guide(ax, px, py, tx, ty, color=GRAY):
        ax.annotate(
            "",
            (px, py),
            xytext=(tx, ty),
            arrowprops=dict(arrowstyle="-", color=color, lw=0.5, shrinkB=3, shrinkA=1.1),
        )

    def backdrop(a):
        a.axvspan(80, 84.3, color=SOFT, zorder=-3)
        a.axvline(80, lw=0.85, color=TEAL, ls=(0, (3, 2)))
        a.set(xlim=(75.1, 84.3), xticks=range(76, 85))
        a.grid(axis="x", color="#d7e1e5", lw=0.4)
        a.tick_params(pad=2.3)

    f = page(164)
    legend(f)
    a = axes(f, 28, 24, 221, 124)
    backdrop(a)
    a.set(ylim=(0.632, 0.758), yticks=[0.64, 0.66, 0.68, 0.70, 0.72, 0.74])
    a.set_yticklabels([".64", ".66", ".68", ".70", ".72", ".74"])
    a.set_ylabel("Mean task gain per source", labelpad=2.5)
    a.set_xlabel("Worst-regime service pass rate (%)", labelpad=2.8)
    a.text(79.83, 0.748, "80% threshold", size=5.85, color=TEAL, ha="right")
    a.text(
        75.27,
        0.6363,
        "\u2193 Unsafe closures avoided per 1,000",
        va="center",
        ha="left",
        color=INK,
        size=5.25,
    )
    scatter(a, focus)
    # Encircle the plotted CSDC coordinate to retain the visible peer symbol.
    a.plot(x(PROPOSED), y(PROPOSED), marker="o", ms=8.65, mec=INK, mfc="none", mew=0.65, zorder=7)

    def label(k, txt, tx, ty, right=False):
        guide(a, x(k), y(k), tx + (0.06 if right else -0.06), ty)
        a.text(
            tx,
            ty,
            txt + "  \u2193" + f"{avoided(k):.1f}",
            size=5.68,
            ha="right" if right else "left",
            va="center",
            color=INK if rows[k]["frontier"] else GRAY,
        )

    label("RCLC", "RCLC", 77.33, 0.740)
    label("BCVF", "BCVF", 76.33, 0.724)
    label("CVCC", "CVCC", 77.66, 0.683, True)
    label(SG99, "SGCC (.9, .9)", 78.63, 0.648, True)
    label(SG98, "SGCC (.9, .8)", 80.43, 0.645)
    label(SG89, "SGCC (.8, .9)", 81.38, 0.668)
    label("CSEC", "CSEC", 81.43, 0.6915)
    # All three plotted values round to the same displayed precision.
    a.annotate(
        "",
        xy=(x(PROPOSED), y(PROPOSED)),
        xytext=(79.52, 0.704),
        arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8, shrinkB=4.5, shrinkA=0),
    )
    a.text(
        79.44,
        0.709,
        "CSDC-CDBB  \u2193" + f"{avoided(PROPOSED):.1f}",
        color=TEAL,
        ha="right",
        va="center",
        size=6.45,
        weight="bold",
    )
    a.text(79.44, 0.700, "SCDC, SGCC (.8, .8)", ha="right", size=5.75, va="center")
    inset = full(f, 170, 103, 74.5, 40.5)
    for k, tx, ty in [("Chance", 46, 1.56), ("Risk-ACT", 49, 1.15)]:
        inset.text(tx, ty, k, ha="left", va="center", color=GRAY, fontsize=4.45)
    return save(f, 3, output)


def plot_rq3(src, output):
    f = page(157)
    natural = src["natural"]
    rate = 100 * natural["changed"] / natural["n"]
    loss = natural["regret"]
    # Each pair uses the same headroom and the same 20 instances per pool size.
    act = axes(f, 54, 25, 90, 116, grid="x")
    gap = axes(f, 151, 25, 98, 116, grid="x")
    for a in (act, gap):
        a.set(ylim=(-0.73, 6.64), yticks=[])
        a.axhspan(1.52, 3.48, fc=SOFT, zorder=-2)
        a.axhspan(5.61, 6.64, fc="#f1f3f5", zorder=-2)
        for y in [1.5, 3.5, 5.6]:
            a.axhline(y, color=STROKE, lw=0.48)
    act.set(xlim=(-6, 106), xticks=[0, 25, 50, 75, 100])
    gap.set(xlim=(-0.28, 5.93), xticks=[0, 1, 2, 3, 4, 5])
    act.set_xlabel("ACT sets changed (%)", labelpad=3.3, fontsize=6.25)
    gap.set_xlabel("Mean additive regret", labelpad=3.3, fontsize=6.25)
    for y, lab in [
        (6.1, "Natural\ntrajectories"),
        (4.53, "Singleton\nvisible"),
        (2.5, "Pair\nboundary"),
        (0.45, "High\ncoverage"),
    ]:
        act.text(
            -14,
            y,
            lab,
            ha="right",
            va="center",
            size=6.25,
            color=TEAL if y == 2.5 else INK,
            weight="bold" if y == 2.5 else "normal",
        )
    legend = [
        key("D", INK, "white", "Natural"),
        key("o", GRAY, "white", "Low obligation"),
        key("s", TEAL, TEAL, "High obligation"),
    ]
    f.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.997),
        ncol=3,
        frameon=False,
        fontsize=6.06,
        columnspacing=2.4,
        handletextpad=0.2,
    )
    act.plot(rate, 6.1, marker="D", ms=4.4, mfc="white", mec=INK)
    act.text(9, 6.1, f"{natural['changed']} / {natural['n']}", color=INK, va="center", fontsize=6.4)
    gap.plot(loss, 6.1, marker="D", ms=4.4, mfc="white", mec=INK)
    gap.text(0.32, 6.1, f"{loss:g}", va="center", fontsize=6.4)
    for i, label in enumerate(["singleton_visible", "pair_boundary", "high_coverage"]):
        y = 4.55 - 2.04 * i
        pair = [src["stress"][label + "_" + k] for k in ("high", "low")]
        for a, metric in [
            (act, lambda r: 100 * r["changed"] / r["n"]),
            (gap, lambda r: r["regret"]),
        ]:
            hi, lo = map(metric, pair)
            if hi > lo:
                a.plot([lo, hi], [y - 0.36, y + 0.36], lw=1.1, color="#879d9d", zorder=1)
            for j, (row, x) in enumerate(zip(pair, (hi, lo))):
                color = GRAY if j else TEAL
                y0 = y + (0.36 if not j else -0.36)
                right = x > (50 if a == act else 3.6)
                a.plot(
                    x,
                    y0,
                    ms=4.9,
                    marker="o" if j else "s",
                    mec=color,
                    mfc="white" if j else color,
                    mew=0.82,
                    zorder=3,
                )
                if a == act:
                    txt = f"{row['changed']} / {row['n']}"
                else:
                    txt = f"{x:.2f}" if x > 0.01 else (f"{x:.5f}" if x else "0")
                dy = (2.9 if not j else -2.9) if hi - lo > 1.8 else 0
                a.annotate(
                    txt,
                    xy=(x, y0),
                    xytext=(-5 if right else 5, dy),
                    textcoords="offset points",
                    va="center",
                    ha="right" if right else "left",
                    size=6.05,
                    color=color,
                    weight="bold" if not j and x != 0 else "normal",
                )
    return save(f, 4, output)


def plot_rq4(curves, stats, output):
    f = page(161)
    a = axes(f, 26, 51, 223, 93)
    band = axes(f, 26, 25, 223, 21, grid="x")
    styles = {
        "SCDC": (INK, (0, (3, 1)), 0.89),
        "SGCC": (GRAY, "-.", 0.85),
        "CSEC": (INK, (0, (5, 1, 1, 1)), 0.95),
        "Progress": (GRAY, ":", 1.15),
        PROPOSED: (TEAL, "-", 1.7),
    }
    xmin, xmax = 0.015, 2.20
    ticks = [0.02, 0.04, 0.1, 0.2, 0.375, 0.75, 1.5]
    for ax in (a, band):
        ax.set_xscale("log")
        ax.set_xlim(xmin, xmax)
        ax.set_xticks(ticks)
        ax.set_xticks([], minor=True)
        ax.axvspan(xmin, 0.375, fc=SOFT, zorder=-2)
    a.xaxis.set_major_formatter(NullFormatter())
    band.set_xticklabels([".02", ".04", ".1", ".2", ".375", ".75", "1.5"])
    a.set(ylim=(-0.023, 1.032), yticks=np.arange(0, 1.1, 0.2))
    # Zoom the axes only: all 300 observations per curve stay in the denominator.
    grid = np.unique(np.r_[xmin, np.concatenate(list(curves.values())), xmax])

    def cdf(k, pts=grid):
        return np.searchsorted(np.sort(curves[k]), pts, side="right") / len(curves[k])

    env = np.array([cdf(k) for k in curves if k not in styles])
    a.fill_between(grid, env.min(axis=0), env.max(axis=0), step="post", color="#d5dee3", lw=0)
    traces = {}
    for k, (color, ls, lw) in styles.items():
        traces[k] = a.step(
            grid, cdf(k), where="post", lw=lw, color=color, ls=ls, zorder=4 if k == PROPOSED else 3
        )[0]
    handles = [traces[k] for k in (PROPOSED, "CSEC", "SCDC", "SGCC", "Progress")] + [
        Patch(fc="#d5dee3", ec=STROKE, lw=0.35)
    ]
    f.legend(
        handles,
        ["CSDC", "CSEC", "SCDC", "SGCC", "Progress", "Others"],
        loc="upper center",
        ncol=6,
        frameon=False,
        bbox_to_anchor=(0.51, 1.003),
        handlelength=1.55,
        fontsize=5.55,
        handletextpad=0.36,
        columnspacing=1.06,
    )
    a.set_ylabel("Empirical CDF", labelpad=2.5)
    a.axvline(0.375, color=INK, lw=0.88, ls=(0, (3, 2)), zorder=1.3)
    a.axvline(1.5, color=TEAL, lw=0.95, ls=(0, (1, 1.5)), zorder=1.3)
    a.text(0.335, 0.37, "0.375-s budget", ha="right", va="center", fontsize=5.8, rotation=90)
    a.text(1.65, 0.46, "1.5-s epoch", ha="left", va="center", fontsize=5.8, rotation=90, color=TEAL)
    b = axes(f, 186, 81, 42.5, 40)
    maxima = stats["maxima"]

    tail = sorted(z for z in curves["BCVF"] if z > 1.5)
    if not tail or max(tail) > 44 or any(x > 1.5 for k, x in maxima.items() if k != "BCVF"):
        raise ValueError("Update the time range of the runtime inset")
    z = np.array([1.5] + tail + [44])
    b.set_xscale("log")
    b.step(z, cdf("BCVF", z), where="post", color=GRAY, lw=1.0)
    b.scatter(tail, cdf("BCVF", tail), s=9, fc="white", ec=INK, lw=0.65, zorder=4)
    b.set(
        xlim=(1.5, 47),
        ylim=(0.9889, 1.0014),
        yticks=[0.99, 0.995, 1],
        xticks=[1.5, 7, round(max(tail), 1)],
    )
    b.set_xticklabels(["1.5", "7", f"{max(tail):.1f}"])
    b.set_yticklabels([".990", ".995", "1"])
    b.set_xticks([], minor=True)
    b.tick_params(pad=1.0, length=1.5, labelsize=4.7)
    b.text(1.86, 0.9996, "BCVF tail", size=5.3, ha="left", va="center")
    b.text(39, 0.9907, "Time (s)", color=GRAY, ha="right", size=5.0, va="center")
    word(f, 201, 66, "Oracle matches", fontsize=5.7)
    word(f, 201, 57.8, f"{stats['matches']}/{stats['total']}", weight="bold", fontsize=6.05)
    word(f, 12, 40, "CSDC", weight="bold", fontsize=5.55, color=TEAL)
    word(f, 12, 32, "p95", weight="bold", fontsize=5.8, color=TEAL)
    band.set(ylim=(0, 1), yticks=[])
    for k, name, marker, off in [
        ("network_scarcity", "Scarce", "^", (-4, 0)),
        ("balanced", "Balanced", "o", (0, 6.8)),
        ("delayed_verification", "Delayed", "s", (5, 0)),
    ]:
        t = stats["p95"][k]
        band.plot(t, 0.32, marker=marker, ms=4.45, mfc=TEAL, mec=TEAL, mew=0.55)
        band.annotate(
            f"{name} {1000 * t:.0f} ms",
            (t, 0.32),
            xytext=off,
            textcoords="offset points",
            ha="left" if off[0] > 0 else "right" if off[0] < 0 else "center",
            va="center",
            color=TEAL,
            fontsize=5.36,
        )
    band.set_xlabel("Episode-maximum controller time (s, log scale)", labelpad=3)
    return save(f, 5, output)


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
    if len(rows) != 360 or not all(
        means[m, r]["on_time_ratio"] >= net.ON_TIME_GATES[r]
        for m in net.METHODS
        for r in net.REGIMES
    ):
        raise ValueError("Incomplete packet replay or missed on-time threshold")
    packet = {m: {r: displacements[m, r] for r in net.REGIMES} for m in ("bcvf", "sgcc", "csdc")}
    f = page(159)
    a = axes(f, 30, 26, 217, 118)
    a.set(
        xlim=(5.65, 22.9),
        ylim=(16, 50),
        xticks=[6, 8, 10, 12, 14, 16, 18, 20, 22],
        yticks=[20, 25, 30, 35, 40, 45, 50],
    )
    a.set_ylabel("Mean queue reduction (%)", labelpad=2.6)
    a.set_xlabel("Scheduled traffic reduction vs. Progress (%)", labelpad=2.6)

    marks = {
        "bcvf": ("o", INK, "white", 4.3),
        "sgcc": ("s", GRAY, "white", 4.0),
        "csdc": ("D", TEAL, TEAL, 4.5),
    }
    lab = ["BCVF", "SGCC", "CSDC-CDBB"]
    legend = [key(m, e, c, name, s) for (m, e, c, s), name in zip(marks.values(), lab)]
    legend += [
        Line2D([], [], color=GRAY, marker="|", markevery=[0, -1], ms=4.4, lw=0.6, label="95% CI")
    ]
    f.legend(
        handles=legend,
        loc="upper center",
        frameon=False,
        ncol=4,
        fontsize=6.05,
        columnspacing=1.7,
        bbox_to_anchor=(0.525, 0.995),
        handletextpad=0.4,
    )
    for r, p in packet["csdc"].items():
        for method in ("sgcc", "bcvf"):
            other = packet[method][r]
            a.plot(
                [p["traffic_reduction_pct"], other["traffic_reduction_pct"]],
                [p["queue_reduction_pct"], other["queue_reduction_pct"]],
                ls=(0, (2, 1.45)),
                color=GRAY,
                lw=0.62,
                zorder=2,
            )
    for k, (marker, ec, fc, ms) in marks.items():
        for reg, p in packet[k].items():
            x, y = p["traffic_reduction_pct"], p["queue_reduction_pct"]
            xerr = np.array([[x - p["traffic_ci_low"]], [p["traffic_ci_high"] - x]])
            yerr = np.array([[y - p["queue_ci_low"]], [p["queue_ci_high"] - y]])
            if not (
                16 < p["queue_ci_low"] <= p["queue_ci_high"] < 50
                and 5.65 < p["traffic_ci_low"] <= p["traffic_ci_high"] < 22.9
            ):
                raise ValueError(f"Clipped interval for {k}/{reg}")
            a.errorbar(
                x,
                y,
                xerr=xerr,
                yerr=yerr,
                fmt="none",
                ecolor=ec,
                elinewidth=0.7 if k == "csdc" else 0.48,
                capsize=1.6,
                capthick=0.62,
                alpha=0.86 if k == "csdc" else 0.68,
                zorder=2,
            )
            a.plot(
                x, y, marker=marker, ms=ms, mec=ec, mfc=fc, mew=0.88, zorder=5 if k == "csdc" else 4
            )
    for reg, name, tx, ty in [
        ("adequate", "Adequate", 15.65, 20.3),
        ("bursty_bottleneck", "Burst", 8.22, 45.7),
        ("delayed_scarce", "Delayed", 18.35, 41.7),
    ]:
        r = packet["csdc"][reg]
        p = r["traffic_reduction_pct"], r["queue_reduction_pct"]
        a.annotate(
            name,
            p,
            xytext=(tx, ty),
            ha="center",
            va="bottom",
            fontsize=6.3,
            weight="bold",
            color=TEAL,
            arrowprops=dict(
                arrowstyle="-",
                color=TEAL,
                shrinkB=3.2,
                shrinkA=6.8,
                connectionstyle="arc3,rad=.10",
                lw=0.65,
            ),
        )
        change = -r["latency_improvement_ms"]
        a.annotate(
            "p95 " + f"{change:+.2f}".replace("-", chr(8722)) + " ms",
            (tx, ty),
            ha="center",
            va="top",
            color=TEAL,
            fontsize=5.65,
        )
    exports = save(f, 6, output)
    write_csv(
        output / "fig6_network_displacement.csv",
        [{"method": m, "regime": r, **row} for (m, r), row in displacements.items()],
    )
    return exports


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    setup_plot_style()
    root, out = args.source_root, args.output_dir
    region = operating_region(root / "controller" / "operating_region.csv")
    portfolio = activation(root)
    curves, stats = runtimes(root / "controller")
    exports = {
        "operating_region": plot_rq2(region, out),
        "portfolio_activation": plot_rq3(portfolio, out),
        "runtime": plot_rq4(curves, stats, out),
        "network_displacement": plot_rq5(
            root / "network" / "per_run_metrics.csv", root / "network" / "clustered_ci.csv", out
        ),
    }
    for name, data in [
        ("figure_index", exports),
        ("figure_inputs", dict(region=region, activation=portfolio, runtime=stats)),
    ]:
        (out / (name + ".json")).write_text(
            json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(exports, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
