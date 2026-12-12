"""LP surrogate, feasible projection, and exact static audit oracle."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np
from scipy.optimize import linprog

from .r7b_ledger import envelope_feasible, instantiate_templates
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


@dataclass(frozen=True, slots=True)
class SelectionResult:
    selected: tuple[CandidateOption, ...]
    objective: float
    lp_upper_bound: float
    lp_surrogate_gap: float
    static_objective: float | None
    static_gap: float | None
    solve_seconds: float
    lp_status: str
    service_anchor_count: float | None = None
    service_anchor_value: float | None = None
    service_floor_count: float | None = None
    service_floor_value: float | None = None
    selected_expected_safe_count: float | None = None
    selected_expected_safe_value: float | None = None
    service_target_count: float | None = None
    service_target_value: float | None = None
    service_debt_count_before: float | None = None
    service_debt_count_after: float | None = None
    service_debt_value_before: float | None = None
    service_debt_value_after: float | None = None
    service_value_scale: float | None = None
    anticipated_unsafe_debt: float | None = None
    reliability_scenario_count: int | None = None
    reliability_required_passes: int | None = None
    reliability_attained_passes: int | None = None
    reliability_minimum_violations: int | None = None
    reliability_violated_scenarios: tuple[int, ...] | None = None
    reliability_changed_act_selection: bool | None = None
    reliability_contract_attainable: bool | None = None
    reliability_nominal_qualified: bool | None = None
    reliability_nominal_attained_passes: int | None = None
    reliability_nominal_violated_scenarios: tuple[int, ...] | None = None
    reliability_intervention_distance: int | None = None
    reliability_due_reference_count: int | None = None
    reliability_unconstrained_act_requests: tuple[str, ...] | None = None
    reliability_required_count_by_scenario: tuple[float, ...] | None = None
    reliability_required_value_by_scenario: tuple[float, ...] | None = None
    reliability_selected_count_by_scenario: tuple[float, ...] | None = None
    reliability_selected_value_by_scenario: tuple[float, ...] | None = None
    reliability_nominal_count_by_scenario: tuple[float, ...] | None = None
    reliability_nominal_value_by_scenario: tuple[float, ...] | None = None
    nominal_expected_safe_count: float | None = None
    nominal_expected_safe_value: float | None = None
    nominal_expected_invalid_liability: float | None = None
    selected_expected_invalid_liability: float | None = None
    viability_mode: str | None = None
    viability_nominal_minimum_violations: int | None = None
    viability_selected_schedule: tuple[tuple[str, int], ...] | None = None
    viability_future_option_count: int | None = None
    viability_deadline_count: int | None = None
    viability_historical_violations: tuple[int, ...] | None = None
    service_escrow_mode: str | None = None
    service_reference_count_before: float | None = None
    service_reference_value_before: float | None = None
    service_reference_count_after: float | None = None
    service_reference_value_after: float | None = None
    service_reference_increment_count: float | None = None
    service_reference_increment_value: float | None = None
    service_repayment_anchor_count: float | None = None
    service_repayment_anchor_value: float | None = None
    service_realized_safe_count: float | None = None
    service_realized_safe_value: float | None = None
    service_pending_credit_count: float | None = None
    service_pending_credit_value: float | None = None
    service_pending_mean_count: float | None = None
    service_pending_mean_value: float | None = None
    service_pending_variance_count: float | None = None
    service_pending_variance_value: float | None = None
    service_pending_backed_count: float | None = None
    service_pending_backed_value: float | None = None
    service_pending_item_count: int | None = None
    service_credit_mode: str | None = None
    service_credit_reliability: float | None = None
    service_credit_tail_budget: float | None = None
    service_solvency_price_gain: float | None = None
    service_solvency_deficit_count: float | None = None
    service_solvency_deficit_value: float | None = None
    service_solvency_selected_bonus: float | None = None
    service_set_drift_utility_weight: float | None = None
    service_set_drift_active: bool | None = None
    service_set_drift_objective: float | None = None
    service_set_drift_reward: float | None = None
    service_set_credit_gain_count: float | None = None
    service_set_credit_gain_value: float | None = None
    service_set_drift_enumerated_subsets: int | None = None
    service_set_drift_resource_feasible_subsets: int | None = None
    service_set_drift_admissible_subsets: int | None = None
    service_set_drift_solver_mode: str | None = None
    service_set_drift_explored_nodes: int | None = None
    service_set_drift_bound_pruned_nodes: int | None = None
    service_set_drift_feasibility_pruned_nodes: int | None = None
    service_set_drift_dominance_pruned_nodes: int | None = None
    service_set_drift_certificate_evaluations: int | None = None
    service_headroom_count_before: float | None = None
    service_headroom_value_before: float | None = None
    service_headroom_count_after: float | None = None
    service_headroom_value_after: float | None = None
    service_requested_floor_count: float | None = None
    service_requested_floor_value: float | None = None
    service_action_certificate_reliability: float | None = None
    service_action_backed_count: float | None = None
    service_action_backed_value: float | None = None
    service_action_requested_joint_probability: float | None = None
    service_action_certified_joint_probability: float | None = None
    service_action_numerical_mass_error: float | None = None
    service_action_certificate_qualified: bool | None = None
    service_action_service_scale: float | None = None
    service_unattainable_deficit_count: float | None = None
    service_unattainable_deficit_value: float | None = None
    service_action_enumerated_subsets: int | None = None
    service_action_resource_feasible_subsets: int | None = None
    service_residual_insolvency_count: float | None = None
    service_residual_insolvency_value: float | None = None
    service_negative_correction_count: float | None = None
    service_negative_correction_value: float | None = None
    service_escrow_scenario_mode: str | None = None
    service_escrow_shortfall_normalizer_count: float | None = None
    service_escrow_shortfall_normalizer_value: float | None = None
    service_escrow_cvar_confidence: float | None = None
    service_escrow_cvar_optimum: float | None = None
    service_escrow_cvar_selected: float | None = None
    service_escrow_cvar_enforced_cap: float | None = None
    service_escrow_cvar_eta: float | None = None
    service_escrow_scenario_losses: tuple[float, ...] | None = None
    service_escrow_tail_excesses: tuple[float, ...] | None = None
    service_escrow_utility_optimum: float | None = None
    service_escrow_postclosure_end_slot: int | None = None
    service_escrow_postclosure_pending_count: int | None = None
    service_escrow_postclosure_target_count: float | None = None
    service_escrow_postclosure_target_value: float | None = None
    service_escrow_hidden_truth_used: bool | None = None
    service_escrow_future_arrivals_simulated: bool | None = None
    service_escrow_anchor_cvar: float | None = None
    service_escrow_anchor_utility: float | None = None
    service_escrow_anchor_floor_count: float | None = None
    service_escrow_anchor_floor_value: float | None = None
    service_anchor_chance_qualified: bool | None = None
    service_anchor_attained_passes: int | None = None
    service_anchor_minimum_violations: int | None = None
    residual_verify_preserved_act: bool | None = None


def _option_key(option: CandidateOption) -> tuple[str, int]:
    return option.request_id, _ACTION_ORDER[option.action]


def _candidate_obligations(
    options: tuple[CandidateOption, ...],
) -> tuple[Obligation, ...]:
    rows = []
    for option in options:
        rows.extend(
            instantiate_templates(
                request_id=option.request_id,
                action_tag=option.action.value,
                templates=option.templates,
            )
        )
    return tuple(rows)


def selection_feasible(
    selected: tuple[CandidateOption, ...],
    *,
    existing_obligations: tuple[Obligation, ...],
    open_lineages: frozenset[str],
    current_slot: int,
    config: RuntimeConfig,
) -> bool:
    if len({row.request_id for row in selected}) != len(selected):
        return False
    action_rows = tuple(
        row for row in selected if row.action is DecisionAction.ACT
    )
    if sum(row.action_units for row in action_rows) > (
        config.capacities.action_per_slot
    ):
        return False
    action_lineages = tuple(row.lineage_id for row in action_rows)
    if len(set(action_lineages)) != len(action_lineages):
        return False
    if any(lineage in open_lineages for lineage in action_lineages):
        return False
    return envelope_feasible(
        existing_obligations + _candidate_obligations(selected),
        capacities=config.capacities,
        current_slot=current_slot,
        horizon=config.horizon,
    )


def _build_lp(
    options: tuple[CandidateOption, ...],
    *,
    existing_obligations: tuple[Obligation, ...],
    open_lineages: frozenset[str],
    current_slot: int,
    config: RuntimeConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: list[list[float]] = []
    bounds: list[float] = []

    request_ids = sorted({row.request_id for row in options})
    for request_id in request_ids:
        rows.append(
            [
                float(option.request_id == request_id)
                for option in options
            ]
        )
        bounds.append(1.0)

    lineages = sorted(
        {
            row.lineage_id
            for row in options
            if row.action is DecisionAction.ACT
        }
    )
    for lineage in lineages:
        rows.append(
            [
                float(
                    option.action is DecisionAction.ACT
                    and option.lineage_id == lineage
                )
                for option in options
            ]
        )
        bounds.append(0.0 if lineage in open_lineages else 1.0)

    rows.append(
        [
            float(
                option.action_units
                if option.action is DecisionAction.ACT
                else 0
            )
            for option in options
        ]
    )
    bounds.append(float(config.capacities.action_per_slot))

    for resource in Resource:
        capacity = config.capacities.for_resource(resource)
        existing = tuple(
            row
            for row in existing_obligations
            if row.outstanding
            and row.resource is resource
            and row.service_class is ServiceClass.GUARANTEED
        )
        for deadline in range(current_slot, config.horizon):
            constant = sum(
                row.units_remaining
                for row in existing
                if row.deadline_slot <= deadline
            )
            available = capacity * (deadline - current_slot + 1)
            rows.append(
                [
                    float(
                        sum(
                            template.units
                            for template in option.templates
                            if (
                                template.resource is resource
                                and template.service_class
                                is ServiceClass.GUARANTEED
                                and template.deadline_slot <= deadline
                            )
                        )
                    )
                    for option in options
                ]
            )
            bounds.append(float(available - constant))

    matrix = np.asarray(rows, dtype=float)
    rhs = np.asarray(bounds, dtype=float)
    objective = -np.asarray(
        [option.score for option in options],
        dtype=float,
    )
    return objective, matrix, rhs


def _normalized_load(
    option: CandidateOption,
    config: RuntimeConfig,
) -> float:
    load = (
        option.action_units / config.capacities.action_per_slot
        if option.action is DecisionAction.ACT
        else 0.0
    )
    for template in option.templates:
        slots = template.deadline_slot - template.release_slot + 1
        load += template.units / (
            config.capacities.for_resource(template.resource) * slots
        )
    return load


def _feasible_round(
    options: tuple[CandidateOption, ...],
    lp_x: np.ndarray,
    *,
    existing_obligations: tuple[Obligation, ...],
    open_lineages: frozenset[str],
    current_slot: int,
    config: RuntimeConfig,
) -> tuple[CandidateOption, ...]:
    adjusted_mass = np.asarray(lp_x, dtype=float).copy()
    by_request: dict[str, list[int]] = {}
    for index, option in enumerate(options):
        by_request.setdefault(option.request_id, []).append(index)
    for indices in by_request.values():
        for left in indices:
            equivalent = [
                right
                for right in indices
                if abs(options[right].score - options[left].score) <= 1e-12
            ]
            if len(equivalent) <= 1:
                continue
            preferred = min(
                equivalent,
                key=lambda index: _ACTION_ORDER[options[index].action],
            )
            masses = sorted(adjusted_mass[index] for index in equivalent)
            adjusted_mass[preferred] = masses[-1]
            for index, mass in zip(
                sorted(
                    (
                        index
                        for index in equivalent
                        if index != preferred
                    ),
                    key=lambda index: _ACTION_ORDER[
                        options[index].action
                    ],
                ),
                masses[:-1],
                strict=True,
            ):
                adjusted_mass[index] = mass

    ranked = sorted(
        zip(options, adjusted_mass, strict=True),
        key=lambda row: (
            -row[1],
            -(
                row[0].score
                / max(_normalized_load(row[0], config), 1e-12)
            ),
            -row[0].score,
            _option_key(row[0]),
        ),
    )
    selected: tuple[CandidateOption, ...] = ()
    selected_requests: set[str] = set()
    for option, _ in ranked:
        if option.score <= 0 or option.request_id in selected_requests:
            continue
        candidate = selected + (option,)
        if selection_feasible(
            candidate,
            existing_obligations=existing_obligations,
            open_lineages=open_lineages,
            current_slot=current_slot,
            config=config,
        ):
            selected = candidate
            selected_requests.add(option.request_id)

    for option in sorted(
        options,
        key=lambda row: (
            -(
                row.score
                / max(_normalized_load(row, config), 1e-12)
            ),
            -row.score,
            _option_key(row),
        ),
    ):
        if option.score <= 0 or option.request_id in selected_requests:
            continue
        candidate = selected + (option,)
        if selection_feasible(
            candidate,
            existing_obligations=existing_obligations,
            open_lineages=open_lineages,
            current_slot=current_slot,
            config=config,
        ):
            selected = candidate
            selected_requests.add(option.request_id)
    return tuple(sorted(selected, key=_option_key))


def exact_enumeration(
    options: tuple[CandidateOption, ...],
    *,
    existing_obligations: tuple[Obligation, ...],
    open_lineages: frozenset[str],
    current_slot: int,
    config: RuntimeConfig,
    max_requests: int = 10,
) -> tuple[float, tuple[CandidateOption, ...]]:
    grouped: dict[str, list[CandidateOption]] = {}
    for option in options:
        grouped.setdefault(option.request_id, []).append(option)
    if len(grouped) > max_requests:
        raise RuntimeError("exact enumeration request limit exceeded")

    request_ids = tuple(sorted(grouped))
    domains = [
        (None, *sorted(grouped[request_id], key=_option_key))
        for request_id in request_ids
    ]
    best_score = 0.0
    best: tuple[CandidateOption, ...] = ()
    for choices in product(*domains):
        selected = tuple(
            option for option in choices if option is not None
        )
        score = sum(option.score for option in selected)
        if score <= best_score + 1e-12:
            continue
        if selection_feasible(
            selected,
            existing_obligations=existing_obligations,
            open_lineages=open_lineages,
            current_slot=current_slot,
            config=config,
        ):
            best_score = score
            best = tuple(sorted(selected, key=_option_key))
    return best_score, best


def select_options(
    options: tuple[CandidateOption, ...],
    *,
    existing_obligations: tuple[Obligation, ...],
    open_lineages: frozenset[str],
    current_slot: int,
    config: RuntimeConfig,
    exact_max_requests: int = 10,
) -> SelectionResult:
    start = perf_counter()
    positive = tuple(row for row in options if row.score > 0)
    if not positive:
        elapsed = perf_counter() - start
        return SelectionResult(
            selected=(),
            objective=0.0,
            lp_upper_bound=0.0,
            lp_surrogate_gap=0.0,
            static_objective=0.0,
            static_gap=0.0,
            solve_seconds=elapsed,
            lp_status="NO_POSITIVE_OPTION",
        )

    objective, matrix, rhs = _build_lp(
        positive,
        existing_obligations=existing_obligations,
        open_lineages=open_lineages,
        current_slot=current_slot,
        config=config,
    )
    if np.any(rhs < -1e-9):
        raise RuntimeError("existing guaranteed envelope is infeasible")
    result = linprog(
        objective,
        A_ub=matrix,
        b_ub=rhs,
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"LP relaxation failed: {result.message}")
    lp_upper = max(0.0, float(-result.fun))
    selected = _feasible_round(
        positive,
        np.asarray(result.x, dtype=float),
        existing_obligations=existing_obligations,
        open_lineages=open_lineages,
        current_slot=current_slot,
        config=config,
    )
    realized = sum(row.score for row in selected)
    if realized > lp_upper + 1e-7:
        raise RuntimeError("rounded objective exceeds LP upper bound")

    static_objective: float | None = None
    static_gap: float | None = None
    if len({row.request_id for row in positive}) <= exact_max_requests:
        static_objective, _ = exact_enumeration(
            positive,
            existing_obligations=existing_obligations,
            open_lineages=open_lineages,
            current_slot=current_slot,
            config=config,
            max_requests=exact_max_requests,
        )
        static_gap = max(0.0, static_objective - realized)
        if static_objective > lp_upper + 1e-7:
            raise RuntimeError("static objective exceeds LP upper bound")

    elapsed = perf_counter() - start
    return SelectionResult(
        selected=selected,
        objective=realized,
        lp_upper_bound=lp_upper,
        lp_surrogate_gap=max(0.0, lp_upper - realized),
        static_objective=static_objective,
        static_gap=static_gap,
        solve_seconds=elapsed,
        lp_status=str(result.message),
    )
