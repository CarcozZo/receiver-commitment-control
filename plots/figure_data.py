"""Compute the plotted quantities from the public controller and portfolio records."""

from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from plot_network import read_csv

PROPOSED = "CSDC-CDBB"
REQUESTS = {"balanced": 60, "delayed_verification": 50, "network_scarcity": 72}


def operating_region(path: Path):
    """Compare before averaging: practical dominance must hold in every regime."""
    records = read_csv(path)
    rows = {(r["label"], r["scenario"]): r for r in records}
    labels = list(dict.fromkeys(r["label"] for r in records))
    if (
        len(labels) != 16
        or len(rows) != len(records)
        or set(rows) != {(k, s) for k in labels for s in REQUESTS}
    ):
        raise ValueError("Expected 16 controllers measured in all three primary regimes")

    # Values cycle through 8, 10 and 12, with an incomplete cycle for 50 requests.
    task_margin = {
        s: 0.02 * sum((8, 10, 12)[i % 3] for i in range(n)) / n for s, n in REQUESTS.items()
    }

    def delta(a, b, s, metric):
        return float(rows[a, s][metric]) - float(rows[b, s][metric])

    def dominates(a, b):
        margins = []
        for s in REQUESTS:
            margins.extend(
                [
                    delta(a, b, s, "task_per_source") / task_margin[s],
                    delta(b, a, s, "unsafe_per_request") / 0.02,
                ]
            )
        return min(margins) >= -1 and max(margins) > 1

    result = {}
    for k in labels:
        rates = [float(rows[k, s]["service_valid_fraction"]) for s in REQUESTS]
        result[k] = dict(
            service_min=min(rates),
            service_max=max(rates),
            qualified=min(rates) >= 0.8,
            task_gain=float(
                np.mean([delta(k, "Progress", s, "task_per_source") for s in REQUESTS])
            ),
            unsafe_reduction=float(
                np.mean([delta("Progress", k, s, "unsafe_per_request") for s in REQUESTS])
            ),
        )
    eligible = [k for k, v in result.items() if v["qualified"]]
    for k, v in result.items():
        v["frontier"] = v["qualified"] and not any(dominates(other, k) for other in eligible)
    return result


def records(path: Path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def natural_comparison(root: Path):
    """Compare both choices under the joint objective, matching by state ID."""
    decisions = records(root / "paired" / "authorization_states.jsonl")
    additive = records(root / "portfolio" / "natural_comparison.jsonl")
    acts = {row["sid"]: sorted(a[0] for a in row["acts"]) for row in decisions}
    if not (
        len(acts) == len(decisions) == len(additive) == 378
        and acts.keys() == {r["sid"] for r in additive}
    ):
        raise ValueError("Expected one additive comparison per recorded decision")
    return dict(
        n=len(acts),
        count=sum(r["count_residual"] > 1e-9 for r in additive),
        value=sum(r["value_residual"] > 1e-9 for r in additive),
        changed=sum(acts[r["sid"]] != sorted(r["additive_acts"]) for r in additive),
        regret=float(np.mean([r["joint_score"] - r["additive_rescored"] for r in additive])),
    )


def activation(root: Path):
    """Pool the three candidate counts after checking all 18 cells."""
    summary = json.loads((root / "portfolio" / "summary.json").read_text(encoding="utf-8"))
    raw = records(root / "portfolio" / "raw_records.jsonl")
    if not (
        len(raw) == summary["completed_instances"] == 360 and summary["all_oracle_audits_pass"]
    ):
        raise ValueError("Incomplete portfolio audit")
    groups = defaultdict(list)
    for row in raw:
        i = row["instance"]
        groups[i["headroom"], i["debt"]].append(row)
    values = {}
    for (headroom, obligation), rows in groups.items():
        by_m = []
        for m in (3, 8, 12):
            sample = [x["paired_oracle"] for x in rows if x["instance"]["option_count"] == m]
            cell = f"{headroom}__m{m:02d}__{obligation}"
            ref = summary["cells"][cell]
            changed = sum(x["act_set_disagreement"] for x in sample)
            if (
                len(sample) != 20
                or ref["instances"] != len(sample)
                or changed != ref["act_set_disagreements"]
                or not np.isclose(
                    np.mean([x["true_objective_regret"] for x in sample]),
                    ref["mean_true_objective_regret"],
                    rtol=1e-10,
                    atol=1e-12,
                )
            ):
                raise ValueError(f"Portfolio cell mismatch: {cell}")
            by_m.append(changed)
        loss = [float(x["paired_oracle"]["true_objective_regret"]) for x in rows]
        values[headroom + "_" + obligation] = dict(
            n=len(rows),
            changed=sum(by_m),
            by_m=by_m,
            regret=float(np.mean(loss)),
            minimum=min(loss),
            maximum=max(loss),
        )
    if len(groups) != 6:
        raise ValueError("Expected three headroom levels and two obligation levels")
    return dict(natural=natural_comparison(root), stress=values)


def runtimes(directory: Path):
    rows = read_csv(directory / "runtime_rows.csv")
    exact = json.loads((directory / "solver_exactness.json").read_text(encoding="utf-8"))
    curves = defaultdict(list)
    proposed = defaultdict(list)
    for row in rows:
        v = float(row["max_controller_seconds"])
        curves[row["label"]].append(v)
        if row["label"] == PROPOSED:
            proposed[row["scenario"]].append(v)
    if len(curves) != 16 or any(len(y) != 300 for y in curves.values()):
        raise ValueError("Expected 300 episode maxima for each of 16 methods")
    if proposed.keys() != REQUESTS.keys() or any(len(v) != 100 for v in proposed.values()):
        raise ValueError("Expected 100 CSDC maxima in each primary regime")
    # The empirical inverse CDF picks the 95th ordered value, without interpolation.
    p95 = {k: float(np.quantile(v, 0.95, method="inverted_cdf")) for k, v in proposed.items()}
    reference = {
        r["scenario"]: float(r["p95_episode_max_controller_seconds"])
        for r in read_csv(directory / "operating_region.csv")
        if r["label"] == PROPOSED
    }
    if p95 != reference:
        raise ValueError("Episode maxima disagree with the reported empirical percentiles")
    total = exact["oracle_compared_calls"]
    stats = dict(
        p95=p95,
        matches=total - exact["mismatch_count"],
        total=total,
        maxima={k: max(v) for k, v in curves.items()},
    )
    return curves, stats
