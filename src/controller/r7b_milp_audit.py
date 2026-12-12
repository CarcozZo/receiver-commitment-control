"""Independent time-indexed MILP audit for static R7B admission."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, inf, isfinite

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .r7b_model import (
    CandidateOption,
    DecisionAction,
    Obligation,
    Resource,
    RuntimeConfig,
    ServiceClass,
)


_ACTION_ORDER = {
    DecisionAction.ACT: 0,
    DecisionAction.VERIFY: 1,
}

_MILP_OPTION_INTEGRALITY_TOLERANCE = 1e-6
_MILP_RELATIVE_NUMERICAL_GAP_TOLERANCE = 1e-7
_MILP_ABSOLUTE_NUMERICAL_GAP_FACTOR = 1e-7


class MilpInfeasibleError(RuntimeError):
    """A frozen MILP is provably infeasible under its current bounds."""


def _empty_solver_certificate_audit() -> dict[str, object]:
    return {
        "attempt_count": 0,
        "accepted_count": 0,
        "failure_count": 0,
        "status_code_counts": {},
        "max_reported_relative_gap": 0.0,
        "max_absolute_primal_dual_gap": 0.0,
        "max_absolute_gap_allowance": 0.0,
        "max_absolute_gap_fraction_of_allowance": 0.0,
        "max_integrality_deviation": 0.0,
        "max_integrality_allowance": 0.0,
        "lexicographic_probe_attempt_count": 0,
        "lexicographic_probe_feasible_count": 0,
        "lexicographic_probe_infeasible_count": 0,
        "lexicographic_probe_failure_count": 0,
        "lexicographic_probe_failure_examples": [],
        "failure_examples": [],
    }


_SOLVER_CERTIFICATE_AUDIT = _empty_solver_certificate_audit()


def reset_solver_certificate_audit() -> None:
    """Reset the process-local audit before one comparison run."""

    global _SOLVER_CERTIFICATE_AUDIT
    _SOLVER_CERTIFICATE_AUDIT = _empty_solver_certificate_audit()


def solver_certificate_audit_snapshot() -> dict[str, object]:
    """Return a JSON-safe copy of the current solver-certificate audit."""

    return {
        **_SOLVER_CERTIFICATE_AUDIT,
        "status_code_counts": dict(
            sorted(
                _SOLVER_CERTIFICATE_AUDIT["status_code_counts"].items()
            )
        ),
        "failure_examples": list(
            _SOLVER_CERTIFICATE_AUDIT["failure_examples"]
        ),
        "lexicographic_probe_failure_examples": list(
            _SOLVER_CERTIFICATE_AUDIT[
                "lexicographic_probe_failure_examples"
            ]
        ),
        "relative_gap_tolerance": (
            _MILP_RELATIVE_NUMERICAL_GAP_TOLERANCE
        ),
        "absolute_gap_factor": _MILP_ABSOLUTE_NUMERICAL_GAP_FACTOR,
        "integrality_tolerance": _MILP_OPTION_INTEGRALITY_TOLERANCE,
    }


def _record_solver_certificate(
    result: object,
    *,
    context: str,
    accepted: bool,
    relative_gap: float | None = None,
    absolute_gap: float | None = None,
    absolute_allowance: float | None = None,
    integrality_deviation: float | None = None,
    integrality_allowance: float | None = None,
    failure_reason: str | None = None,
) -> None:
    audit = _SOLVER_CERTIFICATE_AUDIT
    audit["attempt_count"] = int(audit["attempt_count"]) + 1
    status = getattr(result, "status", None)
    status_key = "MISSING" if status is None else str(status)
    status_counts = audit["status_code_counts"]
    if not isinstance(status_counts, dict):
        raise RuntimeError("solver audit status counter is corrupted")
    status_counts[status_key] = int(status_counts.get(status_key, 0)) + 1
    if accepted:
        audit["accepted_count"] = int(audit["accepted_count"]) + 1
    else:
        audit["failure_count"] = int(audit["failure_count"]) + 1
        examples = audit["failure_examples"]
        if not isinstance(examples, list):
            raise RuntimeError("solver audit failure list is corrupted")
        if len(examples) < 20:
            examples.append(
                {
                    "context": context,
                    "status": status,
                    "reason": failure_reason or "unknown solver failure",
                }
            )
    if relative_gap is not None and isfinite(relative_gap):
        audit["max_reported_relative_gap"] = max(
            float(audit["max_reported_relative_gap"]),
            relative_gap,
        )
    if absolute_gap is not None and isfinite(absolute_gap):
        audit["max_absolute_primal_dual_gap"] = max(
            float(audit["max_absolute_primal_dual_gap"]),
            absolute_gap,
        )
    if absolute_allowance is not None and isfinite(absolute_allowance):
        audit["max_absolute_gap_allowance"] = max(
            float(audit["max_absolute_gap_allowance"]),
            absolute_allowance,
        )
        if absolute_gap is not None and absolute_allowance > 0.0:
            audit["max_absolute_gap_fraction_of_allowance"] = max(
                float(audit["max_absolute_gap_fraction_of_allowance"]),
                absolute_gap / absolute_allowance,
            )
    if (
        integrality_deviation is not None
        and isfinite(integrality_deviation)
    ):
        audit["max_integrality_deviation"] = max(
            float(audit["max_integrality_deviation"]),
            integrality_deviation,
        )
    if integrality_allowance is not None and isfinite(integrality_allowance):
        audit["max_integrality_allowance"] = max(
            float(audit["max_integrality_allowance"]),
            integrality_allowance,
        )


def _record_lexicographic_probe(
    *,
    outcome: str,
    failure_reason: str | None = None,
) -> None:
    audit = _SOLVER_CERTIFICATE_AUDIT
    audit["lexicographic_probe_attempt_count"] = (
        int(audit["lexicographic_probe_attempt_count"]) + 1
    )
    field = {
        "feasible": "lexicographic_probe_feasible_count",
        "infeasible": "lexicographic_probe_infeasible_count",
        "failure": "lexicographic_probe_failure_count",
    }.get(outcome)
    if field is None:
        raise ValueError(f"unknown probe outcome: {outcome}")
    audit[field] = int(audit[field]) + 1
    if outcome == "failure":
        examples = audit["lexicographic_probe_failure_examples"]
        if not isinstance(examples, list):
            raise RuntimeError("solver probe failure list is corrupted")
        if len(examples) < 20:
            examples.append(failure_reason or "unknown probe failure")


def _validate_integral_vector(
    values: np.ndarray,
    integrality: np.ndarray,
) -> tuple[float, float]:
    """Fail closed when an integer variable exceeds solver tolerance."""

    if values.shape != integrality.shape:
        raise RuntimeError("solver vector and integrality mask disagree")
    if not np.all(np.isfinite(values)):
        raise RuntimeError("solver returned a nonfinite solution vector")
    integral_values = values[np.asarray(integrality, dtype=bool)]
    scale = max(
        1.0,
        float(np.max(np.abs(integral_values), initial=0.0)),
    )
    allowance = (
        _MILP_OPTION_INTEGRALITY_TOLERANCE
        + 8.0 * np.finfo(float).eps * scale
    )
    maximum_deviation = float(
        np.max(
            np.abs(integral_values - np.rint(integral_values)),
            initial=0.0,
        )
    )
    if maximum_deviation > allowance:
        raise RuntimeError(
            "chance MILP integer variables are not sufficiently integral: "
            f"max_deviation={maximum_deviation:.17g}, "
            f"allowance={allowance:.17g}"
        )
    return maximum_deviation, allowance


def _validate_reported_mip_gap(
    result: object,
    *,
    context: str,
) -> tuple[float, float, float]:
    """Accept only solver-optimal gaps within a frozen numerical envelope."""

    if getattr(result, "status", None) != 0:
        raise RuntimeError(f"{context} did not report solver status 0")
    if getattr(result, "success", None) is not True:
        raise RuntimeError(f"{context} did not report solver success")
    gap_object = getattr(result, "mip_gap", None)
    if gap_object is None:
        raise RuntimeError(f"{context} did not report a MIP gap")
    gap = float(gap_object)
    objective_object = getattr(result, "fun", None)
    dual_object = getattr(result, "mip_dual_bound", None)
    if (
        not isfinite(gap)
        or gap < 0.0
        or objective_object is None
        or dual_object is None
    ):
        raise RuntimeError(
            f"{context} has an invalid MIP optimality certificate"
        )
    objective = float(objective_object)
    dual = float(dual_object)
    if not isfinite(objective) or not isfinite(dual):
        raise RuntimeError(
            f"{context} has a nonfinite primal or dual objective"
        )
    absolute_gap = abs(objective - dual)
    scale = max(1.0, abs(objective), abs(dual))
    absolute_allowance = _MILP_ABSOLUTE_NUMERICAL_GAP_FACTOR * scale
    if (
        gap > _MILP_RELATIVE_NUMERICAL_GAP_TOLERANCE
        or absolute_gap > absolute_allowance
    ):
        raise RuntimeError(
            f"{context} exceeds the frozen numerical MIP-gap envelope: "
            f"relative={gap:.17g}, "
            f"relative_allowance="
            f"{_MILP_RELATIVE_NUMERICAL_GAP_TOLERANCE:.17g}, "
            f"absolute={absolute_gap:.17g}, "
            f"absolute_allowance={absolute_allowance:.17g}"
        )
    return gap, absolute_gap, absolute_allowance


def _audit_solver_result(
    result: object,
    integrality: np.ndarray,
    *,
    context: str,
    record_certificate: bool,
) -> np.ndarray:
    """Validate one optimization result and optionally add it to the audit."""

    try:
        vector_object = getattr(result, "x", None)
        if vector_object is None:
            raise RuntimeError(f"{context} did not return a solution vector")
        vector = np.asarray(vector_object, dtype=float)
        relative_gap, absolute_gap, absolute_allowance = (
            _validate_reported_mip_gap(result, context=context)
        )
        integrality_deviation, integrality_allowance = (
            _validate_integral_vector(vector, integrality)
        )
    except Exception as error:
        if record_certificate:
            _record_solver_certificate(
                result,
                context=context,
                accepted=False,
                failure_reason=str(error),
            )
        raise
    if record_certificate:
        _record_solver_certificate(
            result,
            context=context,
            accepted=True,
            relative_gap=relative_gap,
            absolute_gap=absolute_gap,
            absolute_allowance=absolute_allowance,
            integrality_deviation=integrality_deviation,
            integrality_allowance=integrality_allowance,
        )
    return vector


def _rounded_objective_tolerance(
    scores: np.ndarray,
    option_values: np.ndarray,
    *,
    selected_objective: float,
    solver_objective: float,
) -> float:
    """Bound the objective change induced by rounding near-integral options."""

    rounded = np.rint(option_values)
    continuous_objective = fsum(
        float(score * value)
        for score, value in zip(scores, option_values, strict=True)
    )
    rounded_objective = fsum(
        float(score * value)
        for score, value in zip(scores, rounded, strict=True)
    )
    nonzero_count = int(np.count_nonzero(scores))
    operation_count = 2 * nonzero_count + 8
    epsilon = np.finfo(float).eps
    gamma = (
        operation_count * epsilon
        / (1.0 - operation_count * epsilon)
    )
    floating_scale = max(
        1.0,
        abs(solver_objective),
        fsum(
            abs(float(score * value))
            for score, value in zip(scores, option_values, strict=True)
        ),
        fsum(
            abs(float(score * value))
            for score, value in zip(scores, rounded, strict=True)
        ),
    )
    floating_allowance = gamma * floating_scale
    if abs(solver_objective - continuous_objective) > floating_allowance:
        raise RuntimeError(
            "chance MILP reported objective disagrees with its solution: "
            f"reported={solver_objective:.17g}, "
            f"reconstructed={continuous_objective:.17g}, "
            f"allowance={floating_allowance:.17g}"
        )
    if abs(selected_objective - rounded_objective) > floating_allowance:
        raise RuntimeError(
            "thresholded options disagree with rounded MILP variables: "
            f"selected={selected_objective:.17g}, "
            f"rounded={rounded_objective:.17g}, "
            f"allowance={floating_allowance:.17g}"
        )
    rounding_bound = fsum(
        abs(float(score)) * abs(float(value - rounded_value))
        for score, value, rounded_value in zip(
            scores,
            option_values,
            rounded,
            strict=True,
        )
    )
    return rounding_bound + floating_allowance


@dataclass(frozen=True, slots=True)
class MilpAuditResult:
    objective: float
    selected: tuple[CandidateOption, ...]
    solver_status: str


@dataclass(frozen=True, slots=True)
class ScenarioServiceFloor:
    """One public joint count/value service scenario."""

    option_safe_count: tuple[float, ...]
    option_safe_value: tuple[float, ...]
    required_count: float
    required_value: float

    def __post_init__(self) -> None:
        values = (
            *self.option_safe_count,
            *self.option_safe_value,
            self.required_count,
            self.required_value,
        )
        if any(not isfinite(value) for value in values):
            raise ValueError("scenario service values must be finite")
        if any(value < 0.0 for value in self.option_safe_count):
            raise ValueError("scenario safe counts must be nonnegative")
        if any(value < 0.0 for value in self.option_safe_value):
            raise ValueError("scenario safe values must be nonnegative")
        if self.required_count < 0.0 or self.required_value < 0.0:
            raise ValueError("scenario service floors must be nonnegative")


@dataclass(frozen=True, slots=True)
class ChanceMilpAuditResult:
    """Lexicographic exact result for a finite public scenario model."""

    objective: float
    selected: tuple[CandidateOption, ...]
    solver_status: str
    scenario_count: int
    required_passes: int
    attained_passes: int
    minimum_violations: int
    violated_scenarios: tuple[int, ...]
    intervention_distance: int | None = None
    selected_commitment_work: float | None = None
    escrow_cvar_confidence: float | None = None
    escrow_cvar_optimum: float | None = None
    escrow_cvar_selected: float | None = None
    escrow_cvar_eta: float | None = None
    escrow_scenario_losses: tuple[float, ...] | None = None
    escrow_tail_excesses: tuple[float, ...] | None = None
    utility_optimum: float | None = None
    escrow_cvar_enforced_cap: float | None = None
    escrow_cvar_external_cap: float | None = None


@dataclass(frozen=True, slots=True)
class _ServiceJob:
    resource: Resource
    units: int
    release_slot: int
    deadline_slot: int
    option_index: int | None


def _option_key(option: CandidateOption) -> tuple[str, int]:
    return option.request_id, _ACTION_ORDER[option.action]


def _guaranteed_jobs(
    options: tuple[CandidateOption, ...],
    existing_obligations: tuple[Obligation, ...],
    *,
    include_recourse_witness: bool = False,
) -> tuple[_ServiceJob, ...]:
    jobs = [
        _ServiceJob(
            resource=obligation.resource,
            units=obligation.units_remaining,
            release_slot=obligation.release_slot,
            deadline_slot=obligation.deadline_slot,
            option_index=None,
        )
        for obligation in existing_obligations
        if (
            obligation.outstanding
            and obligation.service_class is ServiceClass.GUARANTEED
        )
    ]
    for option_index, option in enumerate(options):
        templates = option.templates
        if include_recourse_witness:
            templates += option.recourse_templates
        jobs.extend(
            _ServiceJob(
                resource=template.resource,
                units=template.units,
                release_slot=template.release_slot,
                deadline_slot=template.deadline_slot,
                option_index=option_index,
            )
            for template in templates
            if template.service_class is ServiceClass.GUARANTEED
        )
    return tuple(jobs)


def time_indexed_milp_audit(
    options: tuple[CandidateOption, ...],
    *,
    existing_obligations: tuple[Obligation, ...],
    open_lineages: frozenset[str],
    current_slot: int,
    config: RuntimeConfig,
    minimum_safe_count: float | None = None,
    minimum_safe_value: float | None = None,
    allow_nonpositive_options: bool = False,
    fixed_option_decisions: tuple[bool | None, ...] | None = None,
    record_certificate: bool = True,
) -> MilpAuditResult:
    """Solve the exact static option-and-service admission problem.

    Option variables and per-job, per-slot service variables are integral.
    Existing guaranteed obligations have fixed demand. Candidate guaranteed
    templates are activated only when their corresponding option is selected.
    """

    if not 0 <= current_slot < config.horizon:
        raise ValueError("current_slot must lie inside the horizon")
    if minimum_safe_count is not None and minimum_safe_count < 0:
        raise ValueError("minimum safe count must be nonnegative")
    if minimum_safe_value is not None and minimum_safe_value < 0:
        raise ValueError("minimum safe value must be nonnegative")

    option_count = len(options)
    if (
        fixed_option_decisions is not None
        and len(fixed_option_decisions) != option_count
    ):
        raise ValueError("fixed option decisions must match option count")
    jobs = _guaranteed_jobs(options, existing_obligations)
    service_variables: dict[tuple[int, int], int] = {}
    next_variable = option_count
    for job_index, job in enumerate(jobs):
        first_slot = max(current_slot, job.release_slot)
        last_slot = min(config.horizon - 1, job.deadline_slot)
        for slot in range(first_slot, last_slot + 1):
            service_variables[(job_index, slot)] = next_variable
            next_variable += 1

    variable_count = next_variable
    if variable_count == 0:
        return MilpAuditResult(
            objective=0.0,
            selected=(),
            solver_status="NO_OPTIONS_OR_GUARANTEED_WORK",
        )

    objective = np.zeros(variable_count, dtype=float)
    objective[:option_count] = -np.asarray(
        [option.score for option in options],
        dtype=float,
    )
    lower_bounds = np.zeros(variable_count, dtype=float)
    upper_bounds = np.ones(variable_count, dtype=float)
    integrality = np.ones(variable_count, dtype=np.uint8)
    for option_index, option in enumerate(options):
        if option.score <= 0 and not allow_nonpositive_options:
            upper_bounds[option_index] = 0.0
    if fixed_option_decisions is not None:
        for option_index, decision in enumerate(fixed_option_decisions):
            if decision is None:
                continue
            if (
                decision
                and options[option_index].score <= 0
                and not allow_nonpositive_options
            ):
                raise ValueError(
                    "cannot force a nonpositive option without explicit "
                    "permission"
                )
            bound = 1.0 if decision else 0.0
            lower_bounds[option_index] = bound
            upper_bounds[option_index] = bound
    for (job_index, _), variable_index in service_variables.items():
        upper_bounds[variable_index] = float(jobs[job_index].units)

    row_indices: list[int] = []
    column_indices: list[int] = []
    coefficients: list[float] = []
    constraint_lower: list[float] = []
    constraint_upper: list[float] = []

    def add_constraint(
        entries: dict[int, float],
        *,
        lower: float = -inf,
        upper: float = inf,
    ) -> None:
        row_index = len(constraint_lower)
        for column_index, coefficient in entries.items():
            if coefficient:
                row_indices.append(row_index)
                column_indices.append(column_index)
                coefficients.append(float(coefficient))
        constraint_lower.append(float(lower))
        constraint_upper.append(float(upper))

    for request_id in sorted({option.request_id for option in options}):
        add_constraint(
            {
                index: 1.0
                for index, option in enumerate(options)
                if option.request_id == request_id
            },
            upper=1.0,
        )

    action_lineages = sorted(
        {
            option.lineage_id
            for option in options
            if option.action is DecisionAction.ACT
        }
    )
    for lineage_id in action_lineages:
        add_constraint(
            {
                index: 1.0
                for index, option in enumerate(options)
                if (
                    option.action is DecisionAction.ACT
                    and option.lineage_id == lineage_id
                )
            },
            upper=0.0 if lineage_id in open_lineages else 1.0,
        )

    add_constraint(
        {
            index: float(option.action_units)
            for index, option in enumerate(options)
            if option.action is DecisionAction.ACT
        },
        upper=float(config.capacities.action_per_slot),
    )

    if minimum_safe_count is not None:
        add_constraint(
            {
                index: option.expected_safe_count
                for index, option in enumerate(options)
            },
            lower=minimum_safe_count,
        )
    if minimum_safe_value is not None:
        add_constraint(
            {
                index: option.expected_safe_value
                for index, option in enumerate(options)
            },
            lower=minimum_safe_value,
        )

    for job_index, job in enumerate(jobs):
        entries = {
            variable_index: 1.0
            for (row_job, _), variable_index in (
                service_variables.items()
            )
            if row_job == job_index
        }
        if job.option_index is None:
            demand = float(job.units)
            add_constraint(entries, lower=demand, upper=demand)
        else:
            entries[job.option_index] = -float(job.units)
            add_constraint(entries, lower=0.0, upper=0.0)

    for resource in Resource:
        capacity = float(config.capacities.for_resource(resource))
        for slot in range(current_slot, config.horizon):
            entries = {
                variable_index: 1.0
                for (job_index, row_slot), variable_index in (
                    service_variables.items()
                )
                if (
                    row_slot == slot
                    and jobs[job_index].resource is resource
                )
            }
            if entries:
                add_constraint(entries, upper=capacity)

    matrix = coo_matrix(
        (coefficients, (row_indices, column_indices)),
        shape=(len(constraint_lower), variable_count),
        dtype=float,
    ).tocsr()
    result = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(lower_bounds, upper_bounds),
        constraints=LinearConstraint(
            matrix,
            np.asarray(constraint_lower, dtype=float),
            np.asarray(constraint_upper, dtype=float),
        ),
        options={"presolve": False, "mip_rel_gap": 0.0},
    )
    if getattr(result, "status", None) == 2:
        if record_certificate:
            _record_solver_certificate(
                result,
                context="time-indexed MILP",
                accepted=False,
                failure_reason=(
                    "infeasible under the frozen constraints"
                ),
            )
        else:
            _record_lexicographic_probe(outcome="infeasible")
        raise MilpInfeasibleError(
            "time-indexed MILP is infeasible under the frozen constraints"
        )
    if not result.success or result.x is None or result.fun is None:
        if record_certificate:
            _record_solver_certificate(
                result,
                context="time-indexed MILP",
                accepted=False,
                failure_reason=(
                    f"status={result.status}, message={result.message}"
                ),
            )
        else:
            _record_lexicographic_probe(
                outcome="failure",
                failure_reason=(
                    f"status={result.status}, message={result.message}"
                ),
            )
        raise RuntimeError(
            "time-indexed MILP audit failed: "
            f"status={result.status}, message={result.message}"
        )
    try:
        solution = _audit_solver_result(
            result,
            integrality,
            context="time-indexed MILP",
            record_certificate=record_certificate,
        )
    except Exception as error:
        if not record_certificate:
            _record_lexicographic_probe(
                outcome="failure",
                failure_reason=str(error),
            )
        raise
    if not record_certificate:
        _record_lexicographic_probe(outcome="feasible")

    selected = tuple(
        sorted(
            (
                option
                for index, option in enumerate(options)
                if solution[index] > 0.5
            ),
            key=_option_key,
        )
    )
    selected_objective = float(fsum(row.score for row in selected))
    solver_objective = float(-result.fun)
    if not allow_nonpositive_options:
        solver_objective = max(0.0, solver_objective)
    option_scores = np.asarray(
        [option.score for option in options],
        dtype=float,
    )
    tolerance = _rounded_objective_tolerance(
        option_scores,
        solution[:option_count],
        selected_objective=selected_objective,
        solver_objective=solver_objective,
    )
    if abs(selected_objective - solver_objective) > tolerance:
        raise RuntimeError(
            "selected options disagree with the MILP objective: "
            f"selected={selected_objective:.17g}, "
            f"solver={solver_objective:.17g}, "
            f"difference={abs(selected_objective - solver_objective):.17g}, "
            f"tolerance={tolerance:.17g}"
        )
    return MilpAuditResult(
        objective=selected_objective,
        selected=selected,
        solver_status=str(result.message),
    )


def time_indexed_chance_milp_audit(
    options: tuple[CandidateOption, ...],
    *,
    existing_obligations: tuple[Obligation, ...],
    open_lineages: frozenset[str],
    current_slot: int,
    config: RuntimeConfig,
    scenarios: tuple[ScenarioServiceFloor, ...],
    required_passes: int,
    minimum_safe_count: float | None = None,
    minimum_safe_value: float | None = None,
    allow_nonpositive_options: bool = False,
    nominal_selected_requests: frozenset[str] | None = None,
    invalid_liability_coefficients: tuple[float, ...] | None = None,
    maximum_invalid_liability: float | None = None,
    include_recourse_witness: bool = False,
    final_commitment_tiebreak: bool = False,
    escrow_cvar_confidence: float | None = None,
    escrow_shortfall_count_scale: float | None = None,
    escrow_shortfall_value_scale: float | None = None,
    escrow_cvar_external_cap: float | None = None,
) -> ChanceMilpAuditResult:
    """Solve either chance qualification or escrow-CVaR control exactly.

    A single binary violation variable is shared by the count and value floor
    of each scenario. The first solve finds the minimum attainable violation
    count. If the requested reliability is feasible, the second solve
    maximizes utility within that reliability region; otherwise it maximizes
    utility among minimum-violation selections. Both solves use the same
    time-indexed resource envelope as ordinary admission. In escrow-CVaR mode,
    violation count is diagnostic: the controller instead minimizes the
    normalized joint count/value insolvency CVaR, maximizes utility inside the
    optimal CVaR region, and finally minimizes commitment work.
    """

    if not 0 <= current_slot < config.horizon:
        raise ValueError("current_slot must lie inside the horizon")
    scenario_count = len(scenarios)
    if not 0 <= required_passes <= scenario_count:
        raise ValueError("required passes must lie in [0, scenario_count]")
    if minimum_safe_count is not None and minimum_safe_count < 0:
        raise ValueError("minimum safe count must be nonnegative")
    if minimum_safe_value is not None and minimum_safe_value < 0:
        raise ValueError("minimum safe value must be nonnegative")
    if escrow_cvar_confidence is not None:
        if not 0.0 < escrow_cvar_confidence < 1.0:
            raise ValueError(
                "escrow CVaR confidence must lie in (0, 1)"
            )
        if not scenarios:
            raise ValueError("escrow CVaR requires public scenarios")
        if (
            escrow_shortfall_count_scale is None
            or not isfinite(escrow_shortfall_count_scale)
            or escrow_shortfall_count_scale <= 0.0
        ):
            raise ValueError(
                "escrow count normalizer must be finite and positive"
            )
        if (
            escrow_shortfall_value_scale is None
            or not isfinite(escrow_shortfall_value_scale)
            or escrow_shortfall_value_scale <= 0.0
        ):
            raise ValueError(
                "escrow value normalizer must be finite and positive"
            )
    elif (
        escrow_shortfall_count_scale is not None
        or escrow_shortfall_value_scale is not None
    ):
        raise ValueError(
            "escrow normalizers require the CVaR mode"
        )
    if escrow_cvar_external_cap is not None:
        if escrow_cvar_confidence is None:
            raise ValueError(
                "an external CVaR cap requires the escrow CVaR mode"
            )
        if (
            not isfinite(escrow_cvar_external_cap)
            or escrow_cvar_external_cap < 0.0
        ):
            raise ValueError(
                "external escrow CVaR cap must be finite and nonnegative"
            )
    option_count = len(options)
    if (invalid_liability_coefficients is None) != (
        maximum_invalid_liability is None
    ):
        raise ValueError(
            "invalid-liability coefficients and cap must be specified "
            "together"
        )
    if invalid_liability_coefficients is not None:
        if len(invalid_liability_coefficients) != option_count:
            raise ValueError(
                "invalid-liability coefficients do not match options"
            )
        if any(
            not isfinite(value) or value < 0.0
            for value in invalid_liability_coefficients
        ):
            raise ValueError(
                "invalid-liability coefficients must be finite and "
                "nonnegative"
            )
        if (
            maximum_invalid_liability is None
            or not isfinite(maximum_invalid_liability)
            or maximum_invalid_liability < 0.0
        ):
            raise ValueError(
                "maximum invalid liability must be finite and nonnegative"
            )
    for scenario in scenarios:
        if len(scenario.option_safe_count) != option_count:
            raise ValueError("scenario count coefficients do not match options")
        if len(scenario.option_safe_value) != option_count:
            raise ValueError("scenario value coefficients do not match options")
    option_requests = frozenset(option.request_id for option in options)
    if (
        nominal_selected_requests is not None
        and not nominal_selected_requests <= option_requests
    ):
        raise ValueError("nominal selection contains an unknown request")
    if nominal_selected_requests is not None:
        if len(option_requests) != option_count:
            raise ValueError(
                "nominal intervention audit requires one option per request"
            )
        if any(
            option.action is not DecisionAction.ACT for option in options
        ):
            raise ValueError(
                "nominal intervention audit accepts ACT options only"
            )
    if include_recourse_witness and any(
        option.action is DecisionAction.VERIFY
        and (
            option.recourse_act_slot is None
            or not option.recourse_templates
        )
        for option in options
    ):
        raise ValueError(
            "joint VERIFY admission requires an explicit ACT recourse witness"
        )

    jobs = _guaranteed_jobs(
        options,
        existing_obligations,
        include_recourse_witness=include_recourse_witness,
    )
    service_variables: dict[tuple[int, int], int] = {}
    next_variable = option_count
    for job_index, job in enumerate(jobs):
        first_slot = max(current_slot, job.release_slot)
        last_slot = min(config.horizon - 1, job.deadline_slot)
        for slot in range(first_slot, last_slot + 1):
            service_variables[(job_index, slot)] = next_variable
            next_variable += 1
    violation_offset = next_variable
    next_variable = violation_offset + scenario_count
    loss_offset: int | None = None
    eta_index: int | None = None
    excess_offset: int | None = None
    if escrow_cvar_confidence is not None:
        loss_offset = next_variable
        next_variable += scenario_count
        eta_index = next_variable
        next_variable += 1
        excess_offset = next_variable
        next_variable += scenario_count
    variable_count = next_variable

    if variable_count == 0:
        return ChanceMilpAuditResult(
            objective=0.0,
            selected=(),
            solver_status="NO_OPTIONS_WORK_OR_SCENARIOS",
            scenario_count=0,
            required_passes=0,
            attained_passes=0,
            minimum_violations=0,
            violated_scenarios=(),
        )

    lower_bounds = np.zeros(variable_count, dtype=float)
    upper_bounds = np.ones(variable_count, dtype=float)
    integrality = np.ones(variable_count, dtype=np.uint8)
    for option_index, option in enumerate(options):
        if option.score <= 0 and not allow_nonpositive_options:
            upper_bounds[option_index] = 0.0
    for (job_index, _), variable_index in service_variables.items():
        upper_bounds[variable_index] = float(jobs[job_index].units)
    if escrow_cvar_confidence is not None:
        if (
            loss_offset is None
            or eta_index is None
            or excess_offset is None
        ):
            raise RuntimeError("escrow CVaR variable layout is incomplete")
        integrality[loss_offset : loss_offset + scenario_count] = 0
        integrality[eta_index] = 0
        integrality[excess_offset : excess_offset + scenario_count] = 0

    base_rows: list[tuple[dict[int, float], float, float]] = []

    def add_base_constraint(
        entries: dict[int, float],
        *,
        lower: float = -inf,
        upper: float = inf,
    ) -> None:
        base_rows.append((entries, float(lower), float(upper)))

    for request_id in sorted({option.request_id for option in options}):
        add_base_constraint(
            {
                index: 1.0
                for index, option in enumerate(options)
                if option.request_id == request_id
            },
            upper=1.0,
        )

    action_lineages = sorted(
        {
            option.lineage_id
            for option in options
            if (
                option.action is DecisionAction.ACT
                or (
                    include_recourse_witness
                    and option.action is DecisionAction.VERIFY
                )
            )
        }
    )
    for lineage_id in action_lineages:
        add_base_constraint(
            {
                index: 1.0
                for index, option in enumerate(options)
                if (
                    (
                        option.action is DecisionAction.ACT
                        or (
                            include_recourse_witness
                            and option.action is DecisionAction.VERIFY
                        )
                    )
                    and option.lineage_id == lineage_id
                )
            },
            upper=0.0 if lineage_id in open_lineages else 1.0,
        )

    add_base_constraint(
        {
            index: float(option.action_units)
            for index, option in enumerate(options)
            if option.action is DecisionAction.ACT
        },
        upper=float(config.capacities.action_per_slot),
    )
    if include_recourse_witness:
        recourse_slots = sorted(
            {
                option.recourse_act_slot
                for option in options
                if option.action is DecisionAction.VERIFY
                and option.recourse_act_slot is not None
            }
        )
        for recourse_slot in recourse_slots:
            add_base_constraint(
                {
                    index: float(option.recourse_action_units)
                    for index, option in enumerate(options)
                    if (
                        option.action is DecisionAction.VERIFY
                        and option.recourse_act_slot == recourse_slot
                    )
                },
                upper=float(config.capacities.action_per_slot),
            )

    if minimum_safe_count is not None:
        add_base_constraint(
            {
                index: option.expected_safe_count
                for index, option in enumerate(options)
            },
            lower=minimum_safe_count,
        )
    if minimum_safe_value is not None:
        add_base_constraint(
            {
                index: option.expected_safe_value
                for index, option in enumerate(options)
            },
            lower=minimum_safe_value,
        )
    if invalid_liability_coefficients is not None:
        add_base_constraint(
            {
                index: coefficient
                for index, coefficient in enumerate(
                    invalid_liability_coefficients
                )
                if coefficient
            },
            upper=float(maximum_invalid_liability),
        )

    for job_index, job in enumerate(jobs):
        entries = {
            variable_index: 1.0
            for (row_job, _), variable_index in service_variables.items()
            if row_job == job_index
        }
        if job.option_index is None:
            demand = float(job.units)
            add_base_constraint(entries, lower=demand, upper=demand)
        else:
            entries[job.option_index] = -float(job.units)
            add_base_constraint(entries, lower=0.0, upper=0.0)

    for resource in Resource:
        capacity = float(config.capacities.for_resource(resource))
        for slot in range(current_slot, config.horizon):
            entries = {
                variable_index: 1.0
                for (job_index, row_slot), variable_index in (
                    service_variables.items()
                )
                if (
                    row_slot == slot
                    and jobs[job_index].resource is resource
                )
            }
            if entries:
                add_base_constraint(entries, upper=capacity)

    for scenario_index, scenario in enumerate(scenarios):
        violation_index = violation_offset + scenario_index
        count_entries = {
            index: coefficient
            for index, coefficient in enumerate(
                scenario.option_safe_count
            )
            if coefficient
        }
        count_entries[violation_index] = max(
            0.0,
            scenario.required_count,
        )
        add_base_constraint(
            count_entries,
            lower=scenario.required_count,
        )
        value_entries = {
            index: coefficient
            for index, coefficient in enumerate(
                scenario.option_safe_value
            )
            if coefficient
        }
        value_entries[violation_index] = max(
            0.0,
            scenario.required_value,
        )
        add_base_constraint(
            value_entries,
            lower=scenario.required_value,
        )
        if escrow_cvar_confidence is not None:
            if (
                loss_offset is None
                or eta_index is None
                or excess_offset is None
                or escrow_shortfall_count_scale is None
                or escrow_shortfall_value_scale is None
            ):
                raise RuntimeError(
                    "escrow CVaR constraint state is incomplete"
                )
            loss_index = loss_offset + scenario_index
            if scenario.required_count > 0.0:
                normalized_count_entries = {
                    index: (
                        coefficient / escrow_shortfall_count_scale
                    )
                    for index, coefficient in enumerate(
                        scenario.option_safe_count
                    )
                    if coefficient
                }
                normalized_count_entries[loss_index] = 1.0
                add_base_constraint(
                    normalized_count_entries,
                    lower=(
                        scenario.required_count
                        / escrow_shortfall_count_scale
                    ),
                )
            if scenario.required_value > 0.0:
                normalized_value_entries = {
                    index: (
                        coefficient / escrow_shortfall_value_scale
                    )
                    for index, coefficient in enumerate(
                        scenario.option_safe_value
                    )
                    if coefficient
                }
                normalized_value_entries[loss_index] = 1.0
                add_base_constraint(
                    normalized_value_entries,
                    lower=(
                        scenario.required_value
                        / escrow_shortfall_value_scale
                    ),
                )
            add_base_constraint(
                {
                    excess_offset + scenario_index: 1.0,
                    loss_index: -1.0,
                    eta_index: 1.0,
                },
                lower=0.0,
            )

    def solve(
        objective: np.ndarray,
        *,
        stage: str,
        maximum_violations: int | None,
        maximum_edit_expression: float | None = None,
        maximum_commitment_work: float | None = None,
        minimum_utility: float | None = None,
        maximum_escrow_cvar: float | None = None,
    ):
        rows = list(base_rows)
        if maximum_violations is not None and scenario_count:
            rows.append(
                (
                    {
                        violation_offset + index: 1.0
                        for index in range(scenario_count)
                    },
                    -inf,
                    float(maximum_violations),
                )
            )
        if maximum_edit_expression is not None:
            if nominal_selected_requests is None:
                raise RuntimeError("edit constraint requires a nominal set")
            rows.append(
                (
                    {
                        index: (
                            -1.0
                            if option.request_id
                            in nominal_selected_requests
                            else 1.0
                        )
                        for index, option in enumerate(options)
                    },
                    -inf,
                    maximum_edit_expression,
                )
            )
        if maximum_commitment_work is not None:
            rows.append(
                (
                    {
                        index: option.expected_commitment_work
                        for index, option in enumerate(options)
                        if option.expected_commitment_work
                    },
                    -inf,
                    maximum_commitment_work,
                )
            )
        if minimum_utility is not None:
            rows.append(
                (
                    {
                        index: option.score
                        for index, option in enumerate(options)
                        if option.score
                    },
                    minimum_utility,
                    inf,
                )
            )
        if maximum_escrow_cvar is not None:
            if (
                escrow_cvar_confidence is None
                or eta_index is None
                or excess_offset is None
            ):
                raise RuntimeError(
                    "CVaR bound requires the escrow CVaR mode"
                )
            tail_weight = 1.0 / (
                (1.0 - escrow_cvar_confidence) * scenario_count
            )
            rows.append(
                (
                    {
                        eta_index: 1.0,
                        **{
                            excess_offset + index: tail_weight
                            for index in range(scenario_count)
                        },
                    },
                    -inf,
                    maximum_escrow_cvar,
                )
            )
        row_indices: list[int] = []
        column_indices: list[int] = []
        coefficients: list[float] = []
        constraint_lower: list[float] = []
        constraint_upper: list[float] = []
        for row_index, (entries, lower, upper) in enumerate(rows):
            for column_index, coefficient in entries.items():
                if coefficient:
                    row_indices.append(row_index)
                    column_indices.append(column_index)
                    coefficients.append(float(coefficient))
            constraint_lower.append(lower)
            constraint_upper.append(upper)
        matrix = coo_matrix(
            (coefficients, (row_indices, column_indices)),
            shape=(len(rows), variable_count),
            dtype=float,
        ).tocsr()
        result = milp(
            c=objective,
            integrality=integrality,
            bounds=Bounds(lower_bounds, upper_bounds),
            constraints=LinearConstraint(
                matrix,
                np.asarray(constraint_lower, dtype=float),
                np.asarray(constraint_upper, dtype=float),
            ),
            options={"presolve": False, "mip_rel_gap": 0.0},
        )
        if not result.success or result.x is None or result.fun is None:
            _record_solver_certificate(
                result,
                context=f"time-indexed chance MILP at {stage}",
                accepted=False,
                failure_reason=(
                    f"status={result.status}, message={result.message}"
                ),
            )
            raise RuntimeError(
                f"time-indexed chance MILP failed at {stage}: "
                f"status={result.status}, message={result.message}"
            )
        _audit_solver_result(
            result,
            integrality,
            context=f"time-indexed chance MILP at {stage}",
            record_certificate=True,
        )
        return result

    violation_objective = np.zeros(variable_count, dtype=float)
    if scenario_count:
        violation_objective[
            violation_offset : violation_offset + scenario_count
        ] = 1.0
    first = solve(
        violation_objective,
        stage="MIN_VIOLATIONS",
        maximum_violations=None,
    )
    minimum_violations = int(
        round(
            sum(
                first.x[violation_offset + index]
                for index in range(scenario_count)
            )
        )
    )
    allowed_violations = scenario_count - required_passes
    enforced_violations = max(allowed_violations, minimum_violations)

    minimum_edit: int | None = None
    minimum_commitment_work: float | None = None
    maximum_edit_expression: float | None = None
    if nominal_selected_requests is not None:
        nominal_count = len(nominal_selected_requests)
        edit_objective = np.zeros(variable_count, dtype=float)
        edit_objective[:option_count] = np.asarray(
            [
                (
                    -1.0
                    if option.request_id in nominal_selected_requests
                    else 1.0
                )
                for option in options
            ],
            dtype=float,
        )
        edit_result = solve(
            edit_objective,
            stage="MIN_EDIT",
            maximum_violations=enforced_violations,
        )
        minimum_edit = int(round(nominal_count + edit_result.fun))
        maximum_edit_expression = float(minimum_edit - nominal_count)

        commitment_objective = np.zeros(variable_count, dtype=float)
        commitment_objective[:option_count] = np.asarray(
            [option.expected_commitment_work for option in options],
            dtype=float,
        )
        commitment_result = solve(
            commitment_objective,
            stage="MIN_COMMITMENT_BEFORE_UTILITY",
            maximum_violations=enforced_violations,
            maximum_edit_expression=maximum_edit_expression,
        )
        minimum_commitment_work = float(commitment_result.fun)

    escrow_cvar_optimum: float | None = None
    escrow_cvar_tolerance: float | None = None
    maximum_escrow_cvar: float | None = None
    if escrow_cvar_confidence is not None:
        if eta_index is None or excess_offset is None:
            raise RuntimeError("escrow CVaR objective layout is incomplete")
        cvar_objective = np.zeros(variable_count, dtype=float)
        cvar_objective[eta_index] = 1.0
        tail_weight = 1.0 / (
            (1.0 - escrow_cvar_confidence) * scenario_count
        )
        cvar_objective[
            excess_offset : excess_offset + scenario_count
        ] = tail_weight
        cvar_result = solve(
            cvar_objective,
            stage="MIN_ESCROW_CVAR",
            maximum_violations=None,
            maximum_edit_expression=maximum_edit_expression,
            maximum_commitment_work=(
                None
                if minimum_commitment_work is None
                else minimum_commitment_work + 1e-7
            ),
        )
        escrow_cvar_optimum = float(cvar_result.fun)
        escrow_cvar_tolerance = 1e-7 * max(
            1.0,
            abs(escrow_cvar_optimum),
        )
        maximum_escrow_cvar = max(
            escrow_cvar_optimum + escrow_cvar_tolerance,
            (
                escrow_cvar_external_cap
                if escrow_cvar_external_cap is not None
                else escrow_cvar_optimum
            ),
        )

    utility_objective = np.zeros(variable_count, dtype=float)
    utility_objective[:option_count] = -np.asarray(
        [option.score for option in options],
        dtype=float,
    )
    utility_result = solve(
        utility_objective,
        stage="MAX_UTILITY",
        maximum_violations=(
            None
            if escrow_cvar_confidence is not None
            else enforced_violations
        ),
        maximum_edit_expression=maximum_edit_expression,
        maximum_commitment_work=(
            None
            if minimum_commitment_work is None
            else minimum_commitment_work + 1e-7
        ),
        maximum_escrow_cvar=maximum_escrow_cvar,
    )
    utility_scores = np.asarray(
        [option.score for option in options],
        dtype=float,
    )
    best_utility = float(
        fsum(
            option.score
            for index, option in enumerate(options)
            if utility_result.x[index] > 0.5
        )
    )
    utility_solver_objective = float(
        fsum(
            float(score * value)
            for score, value in zip(
                utility_scores,
                utility_result.x[:option_count],
                strict=True,
            )
        )
    )
    utility_tolerance = _rounded_objective_tolerance(
        utility_scores,
        utility_result.x[:option_count],
        selected_objective=best_utility,
        solver_objective=utility_solver_objective,
    )
    final_result = utility_result
    if final_commitment_tiebreak:
        commitment_objective = np.zeros(variable_count, dtype=float)
        commitment_objective[:option_count] = np.asarray(
            [option.expected_commitment_work for option in options],
            dtype=float,
        )
        final_result = solve(
            commitment_objective,
            stage="FINAL_MIN_COMMITMENT",
            maximum_violations=(
                None
                if escrow_cvar_confidence is not None
                else enforced_violations
            ),
            maximum_edit_expression=maximum_edit_expression,
            maximum_commitment_work=(
                None
                if minimum_commitment_work is None
                else minimum_commitment_work + 1e-7
            ),
            minimum_utility=best_utility - utility_tolerance,
            maximum_escrow_cvar=maximum_escrow_cvar,
        )
    selected_indices = tuple(
        index
        for index in range(option_count)
        if final_result.x[index] > 0.5
    )
    selected = tuple(
        sorted(
            (options[index] for index in selected_indices),
            key=_option_key,
        )
    )
    selected_objective = float(fsum(row.score for row in selected))
    option_scores = np.asarray(
        [option.score for option in options],
        dtype=float,
    )
    solver_objective = float(
        fsum(
            float(score * value)
            for score, value in zip(
                option_scores,
                final_result.x[:option_count],
                strict=True,
            )
        )
    )
    tolerance = _rounded_objective_tolerance(
        option_scores,
        final_result.x[:option_count],
        selected_objective=selected_objective,
        solver_objective=solver_objective,
    )
    if abs(selected_objective - solver_objective) > tolerance:
        raise RuntimeError(
            "selected options disagree with the chance MILP objective: "
            f"selected={selected_objective:.17g}, "
            f"solver={solver_objective:.17g}, "
            f"difference={abs(selected_objective - solver_objective):.17g}, "
            f"tolerance={tolerance:.17g}"
        )
    if selected_objective + tolerance < best_utility - utility_tolerance:
        raise RuntimeError(
            "commitment tie-break regressed the optimal utility region: "
            f"selected={selected_objective:.17g}, "
            f"best={best_utility:.17g}, "
            f"allowance={utility_tolerance + tolerance:.17g}"
        )

    violated = []
    for scenario_index, scenario in enumerate(scenarios):
        count = sum(
            scenario.option_safe_count[index]
            for index in selected_indices
        )
        value = sum(
            scenario.option_safe_value[index]
            for index in selected_indices
        )
        if (
            count + 1e-7 < scenario.required_count
            or value + 1e-7 < scenario.required_value
        ):
            violated.append(scenario_index)
    if (
        escrow_cvar_confidence is None
        and len(violated) > enforced_violations
    ):
        raise RuntimeError(
            "chance MILP selection exceeds its violation allowance"
        )
    if len(violated) < minimum_violations:
        raise RuntimeError(
            "chance MILP first stage did not minimize violations"
        )
    selected_requests = frozenset(
        options[index].request_id for index in selected_indices
    )
    actual_edit = (
        None
        if nominal_selected_requests is None
        else len(selected_requests ^ nominal_selected_requests)
    )
    if minimum_edit is not None and actual_edit != minimum_edit:
        raise RuntimeError("chance MILP did not preserve minimum intervention")
    selected_commitment_work = sum(
        options[index].expected_commitment_work
        for index in selected_indices
    )
    if (
        minimum_commitment_work is not None
        and selected_commitment_work > minimum_commitment_work + 1e-6
    ):
        raise RuntimeError("chance MILP did not preserve minimum commitment")
    if invalid_liability_coefficients is not None:
        selected_invalid_liability = sum(
            invalid_liability_coefficients[index]
            for index in selected_indices
        )
        if (
            maximum_invalid_liability is None
            or selected_invalid_liability
            > maximum_invalid_liability + 1e-7
        ):
            raise RuntimeError(
                "chance MILP violates the invalid-liability cap"
            )

    selected_cvar: float | None = None
    selected_eta: float | None = None
    selected_losses: tuple[float, ...] | None = None
    selected_tail_excesses: tuple[float, ...] | None = None
    if escrow_cvar_confidence is not None:
        if (
            escrow_cvar_optimum is None
            or escrow_cvar_tolerance is None
            or escrow_shortfall_count_scale is None
            or escrow_shortfall_value_scale is None
            or eta_index is None
            or excess_offset is None
        ):
            raise RuntimeError(
                "escrow CVaR result state is incomplete"
            )
        selected_losses = tuple(
            max(
                0.0,
                (
                    scenario.required_count
                    - sum(
                        scenario.option_safe_count[index]
                        for index in selected_indices
                    )
                )
                / escrow_shortfall_count_scale,
                (
                    scenario.required_value
                    - sum(
                        scenario.option_safe_value[index]
                        for index in selected_indices
                    )
                )
                / escrow_shortfall_value_scale,
            )
            for scenario in scenarios
        )
        tail_weight = 1.0 / (
            (1.0 - escrow_cvar_confidence) * scenario_count
        )
        eta_candidates = (0.0, *selected_losses)
        selected_eta, selected_cvar = min(
            (
                (
                    eta,
                    eta
                    + tail_weight
                    * sum(
                        max(0.0, loss - eta)
                        for loss in selected_losses
                    ),
                )
                for eta in eta_candidates
            ),
            key=lambda row: (row[1], row[0]),
        )
        selected_tail_excesses = tuple(
            max(0.0, loss - selected_eta)
            for loss in selected_losses
        )
        solver_selected_cvar = float(
            final_result.x[eta_index]
            + tail_weight
            * sum(
                final_result.x[excess_offset + index]
                for index in range(scenario_count)
            )
        )
        if selected_cvar > solver_selected_cvar + 1e-6:
            raise RuntimeError(
                "selected escrow losses exceed the solver certificate"
            )
        if (
            maximum_escrow_cvar is None
            or selected_cvar > maximum_escrow_cvar + 1e-7
        ):
            raise RuntimeError(
                "qualified selection exceeds the enforced escrow CVaR cap"
            )

    return ChanceMilpAuditResult(
        objective=selected_objective,
        selected=selected,
        solver_status=(
            (
                f"ESCROW_CVAR={escrow_cvar_optimum}; "
                if escrow_cvar_confidence is not None
                else f"MIN_VIOLATIONS={minimum_violations}; "
            )
            +
            f"UTILITY={utility_result.message}; "
            f"FINAL={'COMMITMENT' if final_commitment_tiebreak else 'UTILITY'}"
        ),
        scenario_count=scenario_count,
        required_passes=required_passes,
        attained_passes=scenario_count - len(violated),
        minimum_violations=minimum_violations,
        violated_scenarios=tuple(violated),
        intervention_distance=actual_edit,
        selected_commitment_work=selected_commitment_work,
        escrow_cvar_confidence=escrow_cvar_confidence,
        escrow_cvar_optimum=escrow_cvar_optimum,
        escrow_cvar_selected=selected_cvar,
        escrow_cvar_eta=selected_eta,
        escrow_scenario_losses=selected_losses,
        escrow_tail_excesses=selected_tail_excesses,
        utility_optimum=best_utility,
        escrow_cvar_enforced_cap=maximum_escrow_cvar,
        escrow_cvar_external_cap=escrow_cvar_external_cap,
    )
