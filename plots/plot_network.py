"""Plot paired packet-queue measurements from the network replay."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from style import (
    INK,
    MID_GRAY,
    TEAL,
    setup_ieee_style,
)


METHODS = ("bcvf", "sgcc", "progress", "csdc")
METHOD_LABELS = {
    "bcvf": "BCVF",
    "sgcc": "SGCC",
    "progress": "Progress",
    "csdc": "CSDC-CDBB",
}
METHOD_COLORS = {"bcvf": INK, "sgcc": MID_GRAY, "csdc": TEAL}
REGIMES = ("adequate", "delayed_scarce", "bursty_bottleneck")
REGIME_LABELS = {
    "adequate": "Adeq.",
    "delayed_scarce": "Delay",
    "bursty_bottleneck": "Burst",
}
REGIME_MARKERS = {
    "adequate": "o",
    "delayed_scarce": "s",
    "bursty_bottleneck": "^",
}
ON_TIME_GATES = {
    "adequate": 0.85,
    "delayed_scarce": 0.80,
    "bursty_bottleneck": 0.75,
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def ci_index(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], dict[str, str]]:
    return {
        (row["method"], row["regime"], row["metric"]): row
        for row in rows
    }


def aggregate(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, float]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["regime"])].append(row)
    output: dict[tuple[str, str], dict[str, float]] = {}
    for key, group in grouped.items():
        output[key] = {
            "traffic_bytes": float(np.mean([f(row, "traffic_bytes") for row in group])),
            "p95_latency_ms": float(
                np.mean([f(row, "p95_latency_ms") for row in group])
            ),
            "shared_queue_mean": float(
                np.mean([f(row, "shared_queue_mean") for row in group])
            ),
            "on_time_ratio": 1.0
            - float(np.mean([f(row, "deadline_miss_ratio") for row in group])),
        }
    return output


def paired_displacement(
    rows: list[dict[str, str]],
    method: str,
    regime: str,
    seed: int,
) -> dict[str, float]:
    selected = [row for row in rows if row["regime"] == regime]
    by_method = {
        name: {int(row["seed"]): row for row in selected if row["method"] == name}
        for name in ("progress", method)
    }
    common = sorted(set(by_method["progress"]) & set(by_method[method]))
    if len(common) != 30:
        raise ValueError(f"expected 30 paired seeds for {method}/{regime}")

    progress_traffic = np.asarray(
        [f(by_method["progress"][item], "traffic_bytes") for item in common]
    )
    method_traffic = np.asarray(
        [f(by_method[method][item], "traffic_bytes") for item in common]
    )
    progress_queue = np.asarray(
        [f(by_method["progress"][item], "shared_queue_mean") for item in common]
    )
    method_queue = np.asarray(
        [f(by_method[method][item], "shared_queue_mean") for item in common]
    )
    progress_latency = np.asarray(
        [f(by_method["progress"][item], "p95_latency_ms") for item in common]
    )
    method_latency = np.asarray(
        [f(by_method[method][item], "p95_latency_ms") for item in common]
    )
    progress_miss = np.asarray(
        [f(by_method["progress"][item], "deadline_miss_ratio") for item in common]
    )
    method_miss = np.asarray(
        [f(by_method[method][item], "deadline_miss_ratio") for item in common]
    )

    def ratio_reduction(reference: np.ndarray, candidate: np.ndarray) -> float:
        return 100.0 * (float(reference.mean()) - float(candidate.mean())) / float(
            reference.mean()
        )

    point = {
        "traffic_reduction_pct": ratio_reduction(
            progress_traffic, method_traffic
        ),
        "queue_reduction_pct": ratio_reduction(progress_queue, method_queue),
        "latency_improvement_ms": float(
            (progress_latency - method_latency).mean()
        ),
        "on_time_gain_pp": 100.0 * float((progress_miss - method_miss).mean()),
    }
    generator = np.random.default_rng(seed)
    bootstrap = generator.integers(0, len(common), size=(10000, len(common)))
    traffic_reference = progress_traffic[bootstrap].mean(axis=1)
    traffic_candidate = method_traffic[bootstrap].mean(axis=1)
    queue_reference = progress_queue[bootstrap].mean(axis=1)
    queue_candidate = method_queue[bootstrap].mean(axis=1)
    traffic_samples = 100.0 * (
        traffic_reference - traffic_candidate
    ) / traffic_reference
    queue_samples = 100.0 * (queue_reference - queue_candidate) / queue_reference
    point["traffic_ci_low"], point["traffic_ci_high"] = np.quantile(
        traffic_samples, [0.025, 0.975]
    )
    point["queue_ci_low"], point["queue_ci_high"] = np.quantile(
        queue_samples, [0.025, 0.975]
    )
    return {key: float(value) for key, value in point.items()}


def plot_network(per_run_path: Path, ci_path: Path, output_dir: Path) -> list[str]:
    """Keep the single-figure CLI on the same renderer as the paper figure set."""
    from plot_results import plot_rq5

    output_dir.mkdir(parents=True, exist_ok=True)
    exports = plot_rq5(per_run_path, ci_path, output_dir)
    rows = read_csv(per_run_path)
    means = aggregate(rows)
    summary = {
        "comparison": "paired displacement relative to Progress",
        "bootstrap_samples": 10000,
        "input_rows": len(rows),
        "methods": list(METHODS),
        "regimes": list(REGIMES),
        "all_on_time_gates_pass": all(
            means[m, r]["on_time_ratio"] >= ON_TIME_GATES[r] for m in METHODS for r in REGIMES
        ),
        "exports": exports,
    }
    (output_dir / "network_figure_index.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return exports


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    setup_ieee_style()
    plot_network(
        args.source_dir / "per_run_metrics.csv",
        args.source_dir / "clustered_ci.csv",
        args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
