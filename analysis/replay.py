"""Check the portable state table against the original public histories and solver."""
import gzip
import hashlib
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from controller import r7b_baselines as b, r7b_model as m
from controller.r7b_milp_audit import ScenarioServiceFloor
from controller.r7b_scenarios import frozen_scenarios, generate_episode


def decode(x):
    if not isinstance(x, dict):
        return x
    k = x["__kind__"]
    if k == "mapping":
        return {key:decode(value) for key,value in x["items"]}
    if k in ("tuple", "frozenset"):
        return (tuple if k == "tuple" else frozenset)(decode(v) for v in x["items"])
    types = {c.__name__:c for c in (b._PendingServiceCertificate, ScenarioServiceFloor, m.CandidateOption,
             m.CertificateState, m.ControllerConfig, m.DecisionAction, m.Obligation, m.ObligationKind,
             m.ObligationState, m.ObligationTemplate, m.RequestSpec, m.RequestState, m.RequestStatus,
             m.Resource, m.ResourceCapacities, m.RuntimeConfig, m.ServiceClass)}
    cls = types[x["type"].rsplit(":", 1)[1]]
    if k == "enum":
        return cls[x["name"]]
    if k == "dataclass":
        return cls(**{key:decode(value) for key,value in x["fields"].items()})
    raise ValueError(k)


def run(data):
    with (data/"authorization_states.jsonl").open() as f:
        projected = {s["sid"]:s for s in map(json.loads, f)}
    specs = {s.name:s for s in frozen_scenarios()}
    episodes, seen = {}, set()
    h = hashlib.sha256()
    with gzip.open(data/"selector_states.jsonl.gz", "rb") as f:
        for line in f:
            h.update(line)
            s = json.loads(line)
            sid = s["snapshot_id"]
            out = projected[sid]
            assert sid not in seen
            seen.add(sid)
            opts, kw = decode(s["options"]), decode(s["selector_kwargs"])
            req = {r.spec.request_id:r for r in kw["requests"]}
            reg, seed = out["regime"], out["seed"]
            if (reg, seed) not in episodes:
                episodes[reg, seed] = generate_episode(specs[reg], seed=seed)
            ep = episodes[reg, seed]
            ctx = s["context"]
            assert (reg, seed, out["slot"]) == (ctx["scenario"], ctx["seed"], ctx["current_slot"])
            assert ep.digest_sha256 == ctx["episode_digest_sha256"]
            chosen = {i for i,_ in s["selector_result"]["selected_key"]}
            items = b._pending_service_items(kw["requests"])
            assert {i.request_id for i in items} == {r[0] for r in out["pending"]}
            assert chosen == {r[0] for r in out["acts"]}
            assert [kw["pending_before"].backed_count, kw["pending_before"].backed_value] == out["certificate"]
            pending = {z.request_id:z.probability for z in items}
            proposals = {o.request_id:o.predicted_validity for o in opts}
            for field in ("pending","acts"):
                for identity, prob, value, label in out[field]:
                    r = req[identity]
                    t = r.acted_slot if field == "pending" else kw["current_slot"]
                    assert prob == (pending if field == "pending" else proposals)[identity]
                    assert value == r.spec.value and label == int(ep.hidden_world.valid_at(identity,t))
            upper = sum(r.status is m.RequestStatus.PENDING and out["slot"]<=r.spec.latest_act_slot for r in req.values())
            assert len(opts) == out["candidate_count"] and upper == out["candidate_upper"] <= 32
            for cap in (4, 8, 12, 32):
                limited = b._represent_cdbb_options(opts, request_states=req, maximum_option_count=cap)
                keep = {o.request_id for o in limited}
                idx = [j for j,o in enumerate(opts) if o.request_id in keep]
                bank = tuple(replace(sc, option_safe_count=tuple(sc.option_safe_count[j] for j in idx),
                                          option_safe_value=tuple(sc.option_safe_value[j] for j in idx))
                             for sc in kw["scenarios"])
                expected = out["cap_gap"][str(cap)]
                try:
                    sol = b._certificate_frontier_set_credit_select(limited, **{**kw, "scenarios":bank})
                except RuntimeError as e:
                    if str(e) != "certificate-frontier solver found no admissible set" or expected is not None:
                        raise
                    continue
                assert expected is not None
                assert math.isclose(s["selector_result"]["drift_objective"] - sol.drift_objective, expected, abs_tol=1e-8)
                if cap == 32:
                    assert {o.request_id for o in sol.selected} == chosen
    meta = json.loads((data/"provenance.json").read_text())
    assert h.hexdigest() == meta["upstream_sha256"]["selector_states.jsonl"]
    assert seen == set(projected) and len(seen) == 378 and len(episodes) == 60
    print(f"{len(episodes)} episode digests, {len(seen)} original decisions, {len(seen)*4} prefix checks passed")


if __name__ == "__main__":
    run(Path("data/paired"))
