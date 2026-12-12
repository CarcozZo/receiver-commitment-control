"""Fixed-state screening test with an independent two-action exhaustive oracle."""
import argparse
import itertools
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from controller import r7b_baselines as b
from controller.r7b_milp_audit import ScenarioServiceFloor
from controller.r7b_model import (CandidateOption, DecisionAction, ObligationKind,
    ObligationTemplate, RequestSpec, RequestState, Resource, ResourceCapacities, RuntimeConfig)


def credit(items, weights):
    mass = {}
    for bits in itertools.product((0, 1), repeat=len(items)):
        w = sum(bit * v for bit, v in zip(bits, weights))
        prob = math.prod(q if bit else 1-q for bit, q in zip(bits, items))
        mass[w] = mass.get(w, 0.) + prob
    lower = max(k for k in mass if sum(v for x, v in mass.items() if x < k) <= .1)
    return min(lower, sum(q*v for q, v in zip(items, weights)))


def trial(seed):
    rng = random.Random(seed)
    n = 36
    req, opt, p, value = [], [], [], []
    for i in range(n):
        pi, vi, deadline = rng.uniform(.55, .98), rng.choice((8, 10, 12)), rng.randint(2, 7)
        key = f"i{i:02d}"
        spec = RequestSpec(key, key, 1, 0, deadline, 10, 12, 14, vi, 12., 0., pi)
        req.append(RequestState(spec))
        job = ObligationTemplate(Resource.NETWORK, ObligationKind.CLOSURE_PACKET, 1, 1, 2)
        opt.append(CandidateOption(key, key, DecisionAction.ACT, 10*pi*vi, 1, (job,), pi, 1., pi, pi*vi))
        p.append(pi); value.append(vi)
    bank = [[int(rng.random() < q) for q in p] for _ in range(32)]
    # Distinct lineages, two action units and two packet units suffice for every pair.
    leaves = []
    for size in (1, 2):
        for ix in itertools.combinations(range(n), size):
            probs = [p[i] for i in ix]; weights = [value[i] for i in ix]
            if sum(probs) < .5 or sum(q*v for q, v in zip(probs, weights)) < 3.:
                continue
            violations = sum(not any(z[i] for i in ix) for z in bank)
            gc, gv = min(2., credit(probs, [1]*size)), min(2.5, credit(probs, weights)/12.)
            j = sum(opt[i].score for i in ix)/12. + 2.*gc - gc*gc/2 + 2.5*gv - gv*gv/2
            leaves.append((j, ix, violations))
    budget = max(6, min(v for _, _, v in leaves))
    leaves = [(j, ix) for j, ix, v in leaves if v <= budget]
    state = {r.spec.request_id:r for r in req}
    ret = {}
    for order in ("deadline", "utility", "identity"):
        scores = {}
        for cap in (20, 24, 32, 36):
            if order == "deadline":
                opts = b._represent_cdbb_options(tuple(opt), request_states=state, maximum_option_count=cap)
            else:
                rank = sorted(opt, key=(lambda o: (-o.score / o.action_units, o.request_id))
                              if order == "utility" else (lambda o: o.request_id))
                kept = {o.request_id for o in rank[:cap]}
                opts = tuple(o for o in opt if o.request_id in kept)
            ix = [int(o.request_id[1:]) for o in opts]
            kept = set(ix)
            oracle, winner = max((j, z) for j, z in leaves if set(z) <= kept)
            scenarios = tuple(ScenarioServiceFloor(tuple(z[i] for i in ix),
                              tuple(z[i]*value[i] for i in ix), 1., 1.) for z in bank)
            sol = b._certificate_frontier_set_credit_select(opts, requests=tuple(req),
                  pending_before=b._exact_pending_service_certificate((), reliability=.8),
                  credit_reliability=.8, utility_weight=1., debt_count=2., normalized_debt_value=2.5,
                  value_scale=12., scenarios=scenarios, maximum_violations=budget, minimum_safe_count=.5,
                  minimum_safe_value=3., existing_obligations=(), open_lineages=frozenset(), current_slot=0,
                  config=RuntimeConfig(16, ResourceCapacities(2, 1, 2, 1)), maximum_option_count=cap)
            if {o.request_id for o in sol.selected} != {opt[i].request_id for i in winner} or abs(oracle-sol.drift_objective)>1e-9:
                raise AssertionError((seed, order, cap, oracle, sol.drift_objective, winner))
            scores[cap] = oracle
        ret[order] = {k:scores[36]-v for k,v in scores.items()}
    return {"seed":seed, "full_score":scores[36], "gap_by_order":ret}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = [trial(seed) for seed in range(24000, 24024)]
    result = {"design":"36 visible candidates, two ACT units, distinct lineages, fixed scenario bank and floors",
              "instances":len(rows), "oracle_checks":12*len(rows),
              "cap32":{order:{"strict_losses":sum(r["gap_by_order"][order][32]>1e-8 for r in rows),
                              "mean_gap":sum(r["gap_by_order"][order][32] for r in rows)/len(rows),
                              "max_gap":max(r["gap_by_order"][order][32] for r in rows)}
                       for order in ("deadline", "utility", "identity")},
              "rows":rows}
    payload = json.dumps(result, sort_keys=True, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(payload+"\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
