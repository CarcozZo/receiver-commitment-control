"""Exact finite-horizon viability audit for receiver-side ACT admission."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, inf, isfinite

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .r7b_milp_audit import (
    _audit_solver_result,
    _guaranteed_jobs,
    _rounded_objective_tolerance,
)
from .r7b_model import (
    CandidateOption,
    DecisionAction,
    Obligation,
    Resource,
    RuntimeConfig,
)


@dataclass(frozen=True, slots=True)
class ScheduledActOption:
    """One public ACT candidate at a current or future admission slot."""

    act_slot: int
    option: CandidateOption

    def __post_init__(self) -> None:
        if self.act_slot < 0:
            raise ValueError("scheduled ACT slot must be nonnegative")
        if self.option.action is not DecisionAction.ACT:
            raise ValueError("scheduled viability options must be ACT")


@dataclass(frozen=True, slots=True)
class DeadlineServiceFloor:
    """One cumulative count/value floor at a receiver-side deadline."""

    deadline_slot: int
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
        if self.deadline_slot < 0:
            raise ValueError("service deadline must be nonnegative")
        if any(not isfinite(value) for value in values):
            raise ValueError("deadline service values must be finite")
        if any(value < 0.0 for value in self.option_safe_count):
            raise ValueError("safe-count coefficients must be nonnegative")
        if any(value < 0.0 for value in self.option_safe_value):
            raise ValueError("safe-value coefficients must be nonnegative")
        if self.required_count < 0.0 or self.required_value < 0.0:
            raise ValueError("deadline service floors must be nonnegative")


@dataclass(frozen=True, slots=True)
class TrajectoryServiceScenario:
    """All cumulative deadline floors for one public reliability scenario."""

    floors: tuple[DeadlineServiceFloor, ...]
    historically_violated: bool = False

    def __post_init__(self) -> None:
        deadlines = tuple(floor.deadline_slot for floor in self.floors)
        if deadlines != tuple(sorted(set(deadlines))):
            raise ValueError(
                "scenario deadline floors must be unique and ordered"
            )


@dataclass(frozen=True, slots=True)
class TrajectoryViabilityResult:
    """Lexicographic finite-horizon viability and current-action result."""

    selected_current: tuple[CandidateOption, ...]
    selected_schedule: tuple[tuple[str, int], ...]
    scenario_count: int
    required_passes: int
    attained_passes: int
    minimum_violations: int
    violated_scenarios: tuple[int, ...]
    intervention_distance: int | None
    current_commitment_work: float
    current_utility: float
    solver_status: str

    @property
    def contract_attainable(self) -> bool:
        return (
            self.minimum_violations
            <= self.scenario_count - self.required_passes
        )


def time_indexed_trajectory_viability_audit(
    options: tuple[ScheduledActOption, ...],
    *,
    existing_obligations: tuple[Obligation, ...],
    open_lineages: frozenset[str],
    current_slot: int,
    config: RuntimeConfig,
    scenarios: tuple[TrajectoryServiceScenario, ...],
    required_passes: int,
    fixed_current_requests: frozenset[str] | None = None,
    nominal_current_requests: frozenset[str] | None = None,
    viability_only: bool = False,
) -> TrajectoryViabilityResult:
    """Solve a public-state backward-viability admission problem.

    The first stage computes the minimum number of scenario trajectories that
    must violate at least one cumulative deadline floor. If the requested
    reliability is attainable, the remaining stages minimize current ACT
    edits, current-slot commitment work, and then maximize current nominal
    utility. Future ACT variables are feasibility witnesses only and are
    recomputed at the next slot.
    """

    if not 0 <= current_slot < config.horizon:
        raise ValueError("current_slot must lie inside the horizon")
    scenario_count = len(scenarios)
    if not 0 <= required_passes <= scenario_count:
        raise ValueError("required passes must lie in [0, scenario_count]")
    option_count = len(options)
    candidates = tuple(row.option for row in options)
    for row in options:
        if not current_slot <= row.act_slot < config.horizon:
            raise ValueError("scheduled option lies outside the horizon")
    for scenario in scenarios:
        for floor in scenario.floors:
            if len(floor.option_safe_count) != option_count:
                raise ValueError("scenario count coefficients do not match")
            if len(floor.option_safe_value) != option_count:
                raise ValueError("scenario value coefficients do not match")

    current_indices = tuple(
        index
        for index, row in enumerate(options)
        if row.act_slot == current_slot
    )
    current_requests = frozenset(
        options[index].option.request_id for index in current_indices
    )
    if len(current_requests) != len(current_indices):
        raise ValueError("current slot must have one ACT option per request")
    for named_set, label in (
        (fixed_current_requests, "fixed"),
        (nominal_current_requests, "nominal"),
    ):
        if named_set is not None and not named_set <= current_requests:
            raise ValueError(f"{label} current set contains unknown request")

    jobs = _guaranteed_jobs(candidates, existing_obligations)
    service_variables: dict[tuple[int, int], int] = {}
    next_variable = option_count
    for job_index, job in enumerate(jobs):
        first_slot = max(current_slot, job.release_slot)
        last_slot = min(config.horizon - 1, job.deadline_slot)
        for slot in range(first_slot, last_slot + 1):
            service_variables[(job_index, slot)] = next_variable
            next_variable += 1
    violation_offset = next_variable
    variable_count = violation_offset + scenario_count

    lower_bounds = np.zeros(variable_count, dtype=float)
    upper_bounds = np.ones(variable_count, dtype=float)
    integrality = np.ones(variable_count, dtype=np.uint8)
    for scenario_index, scenario in enumerate(scenarios):
        if scenario.historically_violated:
            lower_bounds[violation_offset + scenario_index] = 1.0
    for (job_index, _), variable_index in service_variables.items():
        upper_bounds[variable_index] = float(jobs[job_index].units)
    if fixed_current_requests is not None:
        for index in current_indices:
            selected = (
                options[index].option.request_id
                in fixed_current_requests
            )
            lower_bounds[index] = float(selected)
            upper_bounds[index] = float(selected)

    base_rows: list[tuple[dict[int, float], float, float]] = []
    presolve_fallback_stages: list[str] = []

    def add_base_constraint(
        entries: dict[int, float],
        *,
        lower: float = -inf,
        upper: float = inf,
    ) -> None:
        base_rows.append((entries, float(lower), float(upper)))

    for request_id in sorted(
        {row.option.request_id for row in options}
    ):
        add_base_constraint(
            {
                index: 1.0
                for index, row in enumerate(options)
                if row.option.request_id == request_id
            },
            upper=1.0,
        )

    for lineage_id in sorted(
        {row.option.lineage_id for row in options}
    ):
        add_base_constraint(
            {
                index: 1.0
                for index, row in enumerate(options)
                if row.option.lineage_id == lineage_id
            },
            upper=0.0 if lineage_id in open_lineages else 1.0,
        )

    for slot in range(current_slot, config.horizon):
        add_base_constraint(
            {
                index: float(row.option.action_units)
                for index, row in enumerate(options)
                if row.act_slot == slot
            },
            upper=float(config.capacities.action_per_slot),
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
        for floor in scenario.floors:
            count_entries = {
                index: coefficient
                for index, coefficient in enumerate(
                    floor.option_safe_count
                )
                if coefficient
            }
            count_entries[violation_index] = max(
                0.0,
                floor.required_count,
            )
            add_base_constraint(
                count_entries,
                lower=floor.required_count,
            )
            value_entries = {
                index: coefficient
                for index, coefficient in enumerate(
                    floor.option_safe_value
                )
                if coefficient
            }
            value_entries[violation_index] = max(
                0.0,
                floor.required_value,
            )
            add_base_constraint(
                value_entries,
                lower=floor.required_value,
            )

    def solve(
        objective: np.ndarray,
        *,
        stage: str,
        maximum_violations: int | None,
        maximum_edit_expression: float | None = None,
        maximum_current_commitment_work: float | None = None,
        minimum_current_utility: float | None = None,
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
            if nominal_current_requests is None:
                raise RuntimeError("edit bound requires a nominal set")
            rows.append(
                (
                    {
                        index: (
                            -1.0
                            if options[index].option.request_id
                            in nominal_current_requests
                            else 1.0
                        )
                        for index in current_indices
                    },
                    -inf,
                    maximum_edit_expression,
                )
            )
        if maximum_current_commitment_work is not None:
            rows.append(
                (
                    {
                        index: options[index].option.expected_commitment_work
                        for index in current_indices
                        if options[index].option.expected_commitment_work
                    },
                    -inf,
                    maximum_current_commitment_work,
                )
            )
        if minimum_current_utility is not None:
            rows.append(
                (
                    {
                        index: options[index].option.score
                        for index in current_indices
                        if options[index].option.score
                    },
                    minimum_current_utility,
                    inf,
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
            result = milp(
                c=objective,
                integrality=integrality,
                bounds=Bounds(lower_bounds, upper_bounds),
                constraints=LinearConstraint(
                    matrix,
                    np.asarray(constraint_lower, dtype=float),
                    np.asarray(constraint_upper, dtype=float),
                ),
                options={"presolve": True, "mip_rel_gap": 0.0},
            )
            if result.success and result.x is not None and result.fun is not None:
                presolve_fallback_stages.append(stage)
        if not result.success or result.x is None or result.fun is None:
            raise RuntimeError(
                f"trajectory viability MILP failed at {stage}: "
                f"maximum_violations={maximum_violations}, "
                f"maximum_edit_expression={maximum_edit_expression}, "
                "maximum_current_commitment_work="
                f"{maximum_current_commitment_work}, "
                f"minimum_current_utility={minimum_current_utility}, "
                f"status={result.status}, message={result.message}"
            )
        solution = _audit_solver_result(
            result,
            integrality,
            context=f"trajectory viability MILP at {stage}",
            record_certificate=True,
        )
        return result, solution

    def rounded_objective(
        objective: np.ndarray,
        result: object,
        solution: np.ndarray,
        *,
        stage: str,
        solver_multiplier: float = 1.0,
    ) -> tuple[float, float]:
        selected = float(
            fsum(
                float(coefficient * value)
                for coefficient, value in zip(
                    objective,
                    np.rint(solution),
                    strict=True,
                )
            )
        )
        solver = solver_multiplier * float(getattr(result, "fun"))
        tolerance = _rounded_objective_tolerance(
            objective,
            solution,
            selected_objective=selected,
            solver_objective=solver,
        )
        if abs(selected - solver) > tolerance:
            raise RuntimeError(
                f"trajectory viability objective changed at {stage}: "
                f"selected={selected:.17g}, "
                f"solver={solver:.17g}, "
                f"difference={abs(selected - solver):.17g}, "
                f"tolerance={tolerance:.17g}"
            )
        return selected, tolerance

    violation_objective = np.zeros(variable_count, dtype=float)
    if scenario_count:
        violation_objective[
            violation_offset : violation_offset + scenario_count
        ] = 1.0
    first, first_solution = solve(
        violation_objective,
        stage="minimum_violations",
        maximum_violations=None,
    )
    minimum_violation_objective, _ = rounded_objective(
        violation_objective,
        first,
        first_solution,
        stage="minimum_violations",
    )
    minimum_violations = int(
        round(minimum_violation_objective)
    )
    allowed_violations = scenario_count - required_passes
    enforced_violations = max(allowed_violations, minimum_violations)

    minimum_edit: int | None = None
    if viability_only:
        final = first
        final_solution = first_solution
        minimum_current_commitment_work = float(
            fsum(
                options[index].option.expected_commitment_work
                for index in current_indices
                if first_solution[index] > 0.5
            )
        )
        maximum_current_utility = float(
            fsum(
                options[index].option.score
                for index in current_indices
                if first_solution[index] > 0.5
            )
        )
    else:
        maximum_edit_expression: float | None = None
        if nominal_current_requests is not None:
            nominal_count = len(nominal_current_requests)
            edit_objective = np.zeros(variable_count, dtype=float)
            for index in current_indices:
                edit_objective[index] = (
                    -1.0
                    if options[index].option.request_id
                    in nominal_current_requests
                    else 1.0
                )
            edit_result, edit_solution = solve(
                edit_objective,
                stage="minimum_current_edit",
                maximum_violations=enforced_violations,
            )
            minimum_edit_expression, _ = rounded_objective(
                edit_objective,
                edit_result,
                edit_solution,
                stage="minimum_current_edit",
            )
            minimum_edit = int(
                round(nominal_count + minimum_edit_expression)
            )
            maximum_edit_expression = float(
                minimum_edit - nominal_count
            )

        commitment_objective = np.zeros(variable_count, dtype=float)
        for index in current_indices:
            commitment_objective[index] = (
                options[index].option.expected_commitment_work
            )
        commitment_result, commitment_solution = solve(
            commitment_objective,
            stage="minimum_current_commitment",
            maximum_violations=enforced_violations,
            maximum_edit_expression=maximum_edit_expression,
        )
        (
            minimum_current_commitment_work,
            commitment_tolerance,
        ) = rounded_objective(
            commitment_objective,
            commitment_result,
            commitment_solution,
            stage="minimum_current_commitment",
        )

        utility_objective = np.zeros(variable_count, dtype=float)
        for index in current_indices:
            utility_objective[index] = -options[index].option.score
        utility_result, utility_solution = solve(
            utility_objective,
            stage="maximum_current_utility",
            maximum_violations=enforced_violations,
            maximum_edit_expression=maximum_edit_expression,
            maximum_current_commitment_work=(
                minimum_current_commitment_work + commitment_tolerance
            ),
        )
        utility_scores = -utility_objective
        (
            maximum_current_utility,
            utility_tolerance,
        ) = rounded_objective(
            utility_scores,
            utility_result,
            utility_solution,
            stage="maximum_current_utility",
            solver_multiplier=-1.0,
        )

        canonical_objective = np.zeros(variable_count, dtype=float)
        canonical_objective[:option_count] = np.arange(
            1,
            option_count + 1,
            dtype=float,
        )
        final, final_solution = solve(
            canonical_objective,
            stage="canonical_schedule",
            maximum_violations=enforced_violations,
            maximum_edit_expression=maximum_edit_expression,
            maximum_current_commitment_work=(
                minimum_current_commitment_work + commitment_tolerance
            ),
            minimum_current_utility=(
                maximum_current_utility - utility_tolerance
            ),
        )

    selected_indices = tuple(
        index
        for index in range(option_count)
        if final_solution[index] > 0.5
    )
    selected_schedule = tuple(
        sorted(
            (
                options[index].option.request_id,
                options[index].act_slot,
            )
            for index in selected_indices
        )
    )
    selected_current = tuple(
        sorted(
            (
                options[index].option
                for index in selected_indices
                if options[index].act_slot == current_slot
            ),
            key=lambda option: option.request_id,
        )
    )
    selected_current_requests = frozenset(
        option.request_id for option in selected_current
    )
    intervention_distance = (
        None
        if nominal_current_requests is None
        else len(
            selected_current_requests ^ nominal_current_requests
        )
    )
    if (
        minimum_edit is not None
        and intervention_distance != minimum_edit
    ):
        raise RuntimeError("trajectory MILP changed the minimum edit")

    violated = []
    selected_index_set = set(selected_indices)
    for scenario_index, scenario in enumerate(scenarios):
        scenario_failed = scenario.historically_violated
        for floor in scenario.floors:
            count = sum(
                floor.option_safe_count[index]
                for index in selected_index_set
            )
            value = sum(
                floor.option_safe_value[index]
                for index in selected_index_set
            )
            if (
                count + 1e-7 < floor.required_count
                or value + 1e-7 < floor.required_value
            ):
                scenario_failed = True
                break
        if scenario_failed:
            violated.append(scenario_index)
    if len(violated) > enforced_violations:
        raise RuntimeError(
            "trajectory selection exceeds its violation allowance"
        )
    if len(violated) < minimum_violations:
        raise RuntimeError("minimum-violation stage is inconsistent")

    current_commitment_work = sum(
        options[index].option.expected_commitment_work
        for index in current_indices
        if index in selected_index_set
    )
    if (
        not viability_only
        and current_commitment_work
        > minimum_current_commitment_work
        + commitment_tolerance
        + 1e-7
    ):
        raise RuntimeError(
            "trajectory MILP changed minimum current commitment"
        )
    current_utility = sum(option.score for option in selected_current)
    if (
        not viability_only
        and current_utility + utility_tolerance + 1e-7
        < maximum_current_utility
    ):
        raise RuntimeError(
            "trajectory MILP changed maximum utility: "
            f"selected={current_utility:.17g}, "
            f"certified={maximum_current_utility:.17g}, "
            f"gap={maximum_current_utility - current_utility:.17g}"
        )

    return TrajectoryViabilityResult(
        selected_current=selected_current,
        selected_schedule=selected_schedule,
        scenario_count=scenario_count,
        required_passes=required_passes,
        attained_passes=scenario_count - len(violated),
        minimum_violations=minimum_violations,
        violated_scenarios=tuple(violated),
        intervention_distance=intervention_distance,
        current_commitment_work=current_commitment_work,
        current_utility=current_utility,
        solver_status=(
            f"MIN_VIOLATIONS={minimum_violations}; "
            "PRESOLVE_FALLBACKS="
            f"{','.join(presolve_fallback_stages) or 'NONE'}; "
            f"CANONICAL={final.message}"
        ),
    )
