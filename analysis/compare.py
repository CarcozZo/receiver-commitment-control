"""Paired controller comparison and fixed-state portfolio sensitivity."""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np


def summarize_pairs(path, provenance):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    table = {(r["regime"], int(r["seed"]), r["method"]): r for r in rows}
    assert len(table) == len(rows) == 900
    groups = {}
    for regime in sorted({k[0] for k in table}):
        paired = []
        for seed in range(106000, 106100):
            a, b, ref = (table[regime, seed, m] for m in ("CSDC", "CSEC", "Progress"))
            assert len({r["input_digest"] for r in (a, b, ref)}) == 1
            n = int(ref["requests"])
            assert n > 0 and all(int(r["requests"]) == n for r in (a, b))
            def passes(r):
                return int(all(float(r[c]) + 1e-12 >= .8 * float(ref[c]) for c in ("scr", "wscr")))
            paired.append([passes(a), passes(b), (float(a["task"])-float(b["task"]))/n,
                           (int(a["unsafe"])-int(b["unsafe"]))/n])
        x = np.array(paired)
        counts = x[:, :2].sum(axis=0).astype(int).tolist()
        assert counts == [provenance["archived_service_counts"][m][regime] for m in ("CSDC", "CSEC")]
        diff = np.column_stack((x[:, 0] - x[:, 1], x[:, 2:]))
        idx = np.random.default_rng(20261209).integers(0, len(x), (20000, len(x)))
        boot = diff[idx].mean(axis=1)
        groups[regime] = {"passes_csdc_csec": counts,
                          "paired_means":diff.mean(axis=0).tolist(),
                          "paired_ci95":np.quantile(boot, [.025, .975], axis=0).T.tolist()}
    return groups


def successes(items, bits, floor):
    return (sum(bits) >= floor[0] - 1e-12 and
            sum(b * v for b, (_, _, v, _) in zip(bits, items)) >= floor[1] - 1e-12)


def coverage(items, floor, bias, mix):
    p = [max(0., item[1] - bias) for item in items]
    iid = sum(math.prod(q if b else 1.-q for b, q in zip(bits, p))
              for bits in itertools.product((0, 1), repeat=len(items))
              if successes(items, bits, floor))
    cuts = sorted({0., 1., *p})
    shared = sum(hi - lo for lo, hi in zip(cuts, cuts[1:])
                 if successes(items, [int((lo+hi)/2 < q) for q in p], floor))
    return (1 - mix) * iid + mix * shared


def summarize_states(path):
    with path.open() as f:
        states = [json.loads(l) for l in f]
    assert len({s["sid"] for s in states}) == len(states) == 378
    informative = [s for s in states if max(s["certificate"]) > 0]
    def observed(s):
        return int(successes(s["pending"], [i[3] for i in s["pending"]], s["certificate"]))
    unique = {}
    for s in states:
        assert s["candidate_count"] <= s["candidate_upper"] <= 32
        for identity, prob, _, outcome in s["acts"] + s["pending"]:
            k = (s["regime"], s["seed"], identity)
            assert unique.setdefault(k, (prob, outcome)) == (prob, outcome)
        assert coverage(s["pending"], s["certificate"], 0., 0.) >= .8-1e-10
    assert math.isclose(coverage([["a", .7, 1, 0], ["b", .7, 1, 0]], [1, 1], 0, 0), .91)
    assert math.isclose(coverage([["a", .7, 1, 0], ["b", .7, 1, 0]], [1, 1], 0, 1), .70)
    pq = np.array(list(unique.values()))
    bins = np.minimum(9, (10*pq[:,0]).astype(int))
    ece = sum(abs((pq[bins==i,0] - pq[bins==i,1]).sum()) for i in set(bins)) / len(pq)
    stress = []
    for bias in (0., .05, .10):
        for mix in (0., .5, 1.):
            v = [coverage(s["pending"], s["certificate"], bias, mix) for s in informative]
            stress.append(dict(downward_probability_shift=bias, shared_draw_fraction=mix,
                               mean_joint_coverage=float(np.mean(v)), below_target=sum(x<.8-1e-10 for x in v)))
    caps = {}
    for cap in ("4", "8", "12", "32"):
        gaps = [s["cap_gap"][cap] for s in states]
        feasible = [g for g in gaps if g is not None]
        caps[cap] = dict(infeasible=len(states)-len(feasible), lower_score=sum(g>1e-8 for g in feasible),
                         mean_gap_feasible=float(np.mean(feasible)), worst_gap_feasible=max(feasible))
    return {"states":len(states), "nonzero_certificate_states":len(informative),
            "observed_joint_pass":sum(map(observed, informative)), "all_states_pass":sum(map(observed, states)),
            "unique_acted_identities":len(unique), "brier":float(np.mean((pq[:,0]-pq[:,1])**2)), "ece_10_bins":ece,
            "nonzero_certificate_conditioned_stress":stress, "cap_sensitivity":caps,
            "largest_prescreen_upper_bound": max(s["candidate_upper"] for s in states)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/paired"))
    parser.add_argument("--output", type=Path)
    a = parser.parse_args()
    provenance = json.loads((a.data / "provenance.json").read_text())
    report = {"paired": summarize_pairs(a.data / "paired_episodes.csv", provenance),
              "portfolio": summarize_states(a.data / "authorization_states.jsonl")}
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if a.output:
        a.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
