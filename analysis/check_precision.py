"""Replay the recorded CDBB calls at three precision settings."""
import argparse
import ast
import gzip
import hashlib
import inspect
import json
from pathlib import Path
from unittest.mock import patch

from replay import b, decode


SETTINGS = (("1e-15", "1e-10"), ("0.0", "1e-12"), ("1e-12", "1e-8"))
CONVOLUTIONS = ("_sparse_bernoulli_distribution", "_append_sparse_bernoulli")
SELECTOR = "_certificate_frontier_set_credit_select"


def assignment(tree, name):
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
             and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
             and n.targets[0].id == name]
    if len(nodes) != 1:
        raise ValueError(f"Expected exactly one assignment to {name}")
    return nodes[0]


def kernel_variant(name, pool, tolerance):
    # Instrument copies of the frozen kernels, not the released controller files.
    kernel = getattr(b, name)
    tree = ast.parse(inspect.getsource(kernel))
    if name == SELECTOR:
        target = assignment(tree, "tolerance").value
        if not isinstance(target, ast.Constant) or target.value != 1e-10:
            raise ValueError("Unexpected selector tolerance")
        target.value = float(tolerance)
    else:
        filters = [n for n in ast.walk(tree) if isinstance(n, ast.Compare)
                   and isinstance(n.left, ast.Name) and n.left.id == "mass"
                   and len(n.comparators) == 1 and isinstance(n.comparators[0], ast.Constant)
                   and n.comparators[0].value == 1e-15]
        if len(filters) != 2 or {type(n.ops[0]) for n in filters} != {ast.Gt, ast.LtE}:
            raise ValueError("Unexpected probability mass filters")
        for test in filters:
            test.comparators[0].value = float(pool)
        discarded = assignment(tree, "discarded_mass")
        discarded.value = ast.Call(func=ast.Name(id="_observe_pooled_mass", ctx=ast.Load()),
                                   args=[discarded.value], keywords=[])
    result = {}
    exec(compile(ast.fix_missing_locations(tree), "<precision-replay>", "exec"), vars(b), result)
    return result[name]


def replay_setting(data, metadata, pool, tolerance):
    stats = dict(pool=pool, tolerance=tolerance, states=0, changed_sets=0,
                 max_score_difference=0., convolution_steps=0, max_mass_pooled_per_step=0.)

    def observe(mass):
        stats["convolution_steps"] += 1
        stats["max_mass_pooled_per_step"] = max(stats["max_mass_pooled_per_step"], mass)
        return mass

    variants = {n: kernel_variant(n, pool, tolerance) for n in (*CONVOLUTIONS, SELECTOR)}
    variants["_observe_pooled_mass"] = observe
    digest = hashlib.sha256()
    seen = set()
    with patch.dict(vars(b), variants), gzip.open(data / "selector_states.jsonl.gz", "rb") as rows:
        for line in rows:
            digest.update(line)
            s = json.loads(line)
            sid = s["snapshot_id"]
            if sid in seen:
                raise ValueError(f"Duplicate snapshot: {sid}")
            seen.add(sid)
            options, kw = decode(s["options"]), decode(s["selector_kwargs"])
            kw["pending_before"] = b._exact_pending_service_certificate(
                b._pending_service_items(kw["requests"]), reliability=kw["credit_reliability"])
            sol = b._certificate_frontier_set_credit_select(options, **kw)
            expected = s["selector_result"]
            stats["changed_sets"] += sorted(o.request_id for o in sol.selected) != sorted(
                i for i, _ in expected["selected_key"])
            stats["max_score_difference"] = max(
                stats["max_score_difference"], abs(sol.drift_objective - expected["drift_objective"]))
    if (digest.hexdigest() != metadata["upstream_sha256"]["selector_states.jsonl"]
            or len(seen) != metadata["snapshot_count"]):
        raise ValueError("Selector snapshots do not match the recorded input")
    stats["states"] = len(seen)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/paired"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    metadata = json.loads((args.data / "provenance.json").read_text(encoding="utf-8"))
    if hashlib.sha256(Path(b.__file__).read_bytes()).hexdigest() != metadata["upstream_sha256"]["r7b_baselines.py"]:
        raise ValueError("This audit requires the archived controller revision")
    report = [replay_setting(args.data, metadata, pool, tol) for pool, tol in SETTINGS]
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
