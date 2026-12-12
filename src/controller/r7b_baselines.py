"""Fair policy hooks for R7B development comparisons.

Every policy consumes the same public request state, candidate resource
templates, guaranteed-obligation ledger, and runtime service order.  The
policies differ only in public-state scoring/filtering or in the static
selector used to admit candidates.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import chain, combinations
from math import ceil, exp, isfinite
from statistics import fmean
from time import perf_counter
from typing import TYPE_CHECKING, Callable

from .r7b_controller import (
    _act_score,
    _act_structurally_available,
    _act_templates,
    _verify_templates,
    build_candidates,
    queue_prices,
    recourse_act_feasible,
)
from .r7b_ledger import (
    consume_allocations,
    current_service_plan,
    envelope_feasible,
    instantiate_templates,
)
from .r7b_milp_audit import (
    ChanceMilpAuditResult,
    MilpInfeasibleError,
    ScenarioServiceFloor,
    time_indexed_chance_milp_audit,
    time_indexed_milp_audit,
)
from .r7b_model import (
    CandidateOption,
    CertificateState,
    DecisionAction,
    LiabilityResolutionMode,
    Obligation,
    ObligationKind,
    ObligationState,
    RequestState,
    RequestStatus,
    RuntimeConfig,
    ServiceClass,
)
from .r7b_optimizer import (
    SelectionResult,
    select_options,
    selection_feasible,
)
from .r7b_viability_audit import (
    DeadlineServiceFloor,
    ScheduledActOption,
    TrajectoryServiceScenario,
    time_indexed_trajectory_viability_audit,
)

if TYPE_CHECKING:
    from .r7b_runtime import CandidateBuilder, OptionSelector


@dataclass(frozen=True, slots=True)
class ControllerHooks:
    """Per-episode controller callables."""

    candidate_builder: CandidateBuilder
    option_selector: OptionSelector


@dataclass(frozen=True, slots=True)
class BaselineMethod:
    """Stable baseline registration accepted by ``run_episode``."""

    name: str
    candidate_builder: CandidateBuilder
    option_selector: OptionSelector
    liability_mode: LiabilityResolutionMode = (
        LiabilityResolutionMode.CONDITIONAL_RELEASE
    )
    controller_factory: Callable[[], ControllerHooks] | None = None

    def episode_hooks(self) -> ControllerHooks:
        if self.controller_factory is not None:
            return self.controller_factory()
        return ControllerHooks(
            candidate_builder=self.candidate_builder,
            option_selector=self.option_selector,
        )


def r7b_default_builder(
    requests: tuple[RequestState, ...],
    obligations: tuple[Obligation, ...],
    *,
    slot: int,
    action_used: int,
    config: RuntimeConfig,
) -> tuple[CandidateOption, ...]:
    """Expose the unmodified R7B public-state candidate builder."""

    return build_candidates(
        requests,
        obligations,
        slot=slot,
        action_used=action_used,
        config=config,
    )


def r7b_default_selector(
    options: tuple[CandidateOption, ...],
    *,
    existing_obligations: tuple[Obligation, ...],
    open_lineages: frozenset[str],
    current_slot: int,
    config: RuntimeConfig,
    exact_max_requests: int,
) -> SelectionResult:
    """Expose the default LP-and-feasible-round R7B selector."""

    return select_options(
        options,
        existing_obligations=existing_obligations,
        open_lineages=open_lineages,
        current_slot=current_slot,
        config=config,
        exact_max_requests=exact_max_requests,
    )


def exact_milp_selector(
    options: tuple[CandidateOption, ...],
    *,
    existing_obligations: tuple[Obligation, ...],
    open_lineages: frozenset[str],
    current_slot: int,
    config: RuntimeConfig,
    exact_max_requests: int,
) -> SelectionResult:
    """Return the exact static MILP admission as a ``SelectionResult``.

    The default LP relaxation is evaluated only to retain the same upper-bound
    and gap semantics as the runtime selector.  ``static_objective`` is the
    exact time-indexed MILP objective, and ``static_gap`` is therefore zero.
    """

    del exact_max_requests
    start = perf_counter()
    positive = tuple(option for option in options if option.score > 0)
    if not positive:
        return SelectionResult(
            selected=(),
            objective=0.0,
            lp_upper_bound=0.0,
            lp_surrogate_gap=0.0,
            static_objective=0.0,
            static_gap=0.0,
            solve_seconds=perf_counter() - start,
            lp_status="NO_POSITIVE_OPTION; MILP_NOT_REQUIRED",
        )

    relaxation = select_options(
        positive,
        existing_obligations=existing_obligations,
        open_lineages=open_lineages,
        current_slot=current_slot,
        config=config,
        exact_max_requests=0,
    )
    audit = time_indexed_milp_audit(
        positive,
        existing_obligations=existing_obligations,
        open_lineages=open_lineages,
        current_slot=current_slot,
        config=config,
    )
    if not selection_feasible(
        audit.selected,
        existing_obligations=existing_obligations,
        open_lineages=open_lineages,
        current_slot=current_slot,
        config=config,
    ):
        raise RuntimeError("independent MILP returned an infeasible selection")
    tolerance = 1e-7 * max(1.0, abs(relaxation.lp_upper_bound))
    if audit.objective > relaxation.lp_upper_bound + tolerance:
        raise RuntimeError("MILP objective exceeds the LP upper bound")

    elapsed = perf_counter() - start
    return SelectionResult(
        selected=audit.selected,
        objective=audit.objective,
        lp_upper_bound=relaxation.lp_upper_bound,
        lp_surrogate_gap=max(
            0.0,
            relaxation.lp_upper_bound - audit.objective,
        ),
        static_objective=audit.objective,
        static_gap=0.0,
        solve_seconds=elapsed,
        lp_status=(
            f"EXACT_MILP: {audit.solver_status}; "
            f"LP_RELAXATION: {relaxation.lp_status}"
        ),
    )


def make_service_anchored_exact_selector(
    service_retention: float,
) -> OptionSelector:
    """Create the exact two-stage matched-service selector.

    Stage one maximizes expected safe value over ACT candidates. Stage two
    maximizes the public risk-aware score while retaining the requested
    fraction of both expected safe count and expected safe value from that
    same feasible reference.
    """

    if not 0.0 <= service_retention <= 1.0:
        raise ValueError("service retention must lie in [0, 1]")

    def selector(
        options: tuple[CandidateOption, ...],
        *,
        existing_obligations: tuple[Obligation, ...],
        open_lineages: frozenset[str],
        current_slot: int,
        config: RuntimeConfig,
        exact_max_requests: int,
    ) -> SelectionResult:
        del exact_max_requests
        start = perf_counter()
        act_options = tuple(
            option
            for option in options
            if option.action is DecisionAction.ACT
            and option.expected_safe_value > 0.0
        )
        common = {
            "existing_obligations": existing_obligations,
            "open_lineages": open_lineages,
            "current_slot": current_slot,
            "config": config,
        }
        if act_options:
            anchor_options = tuple(
                replace(option, score=option.expected_safe_value)
                for option in act_options
            )
            anchor = time_indexed_milp_audit(
                anchor_options,
                **common,
            )
            anchor_count = sum(
                option.expected_safe_count for option in anchor.selected
            )
            anchor_value = sum(
                option.expected_safe_value for option in anchor.selected
            )
        else:
            anchor_count = 0.0
            anchor_value = 0.0

        floor_count = service_retention * anchor_count
        floor_value = service_retention * anchor_value
        controlled = time_indexed_milp_audit(
            options,
            minimum_safe_count=floor_count,
            minimum_safe_value=floor_value,
            allow_nonpositive_options=True,
            **common,
        )
        selected_count = sum(
            option.expected_safe_count for option in controlled.selected
        )
        selected_value = sum(
            option.expected_safe_value for option in controlled.selected
        )
        tolerance = 1e-7 * max(
            1.0,
            anchor_count,
            anchor_value,
        )
        if selected_count + tolerance < floor_count:
            raise RuntimeError("selected ACTs violate the safe-count floor")
        if selected_value + tolerance < floor_value:
            raise RuntimeError("selected ACTs violate the safe-value floor")
        if not selection_feasible(
            controlled.selected,
            existing_obligations=existing_obligations,
            open_lineages=open_lineages,
            current_slot=current_slot,
            config=config,
        ):
            raise RuntimeError(
                "service-anchored MILP returned an infeasible selection"
            )

        elapsed = perf_counter() - start
        return SelectionResult(
            selected=controlled.selected,
            objective=controlled.objective,
            lp_upper_bound=controlled.objective,
            lp_surrogate_gap=0.0,
            static_objective=controlled.objective,
            static_gap=0.0,
            solve_seconds=elapsed,
            lp_status=(
                "SERVICE_ANCHORED_EXACT: "
                f"alpha={service_retention:.3f}; "
                f"{controlled.solver_status}"
            ),
            service_anchor_count=anchor_count,
            service_anchor_value=anchor_value,
            service_floor_count=floor_count,
            service_floor_value=floor_value,
            selected_expected_safe_count=selected_count,
            selected_expected_safe_value=selected_value,
        )

    selector.__name__ = (
        "service_anchored_exact_selector_"
        f"a{int(round(100 * service_retention)):03d}"
    )
    return selector


def act_only_builder(
    requests: tuple[RequestState, ...],
    obligations: tuple[Obligation, ...],
    *,
    slot: int,
    action_used: int,
    config: RuntimeConfig,
) -> tuple[CandidateOption, ...]:
    """Keep only R7B-scored ACT candidates."""

    return tuple(
        option
        for option in r7b_default_builder(
            requests,
            obligations,
            slot=slot,
            action_used=action_used,
            config=config,
        )
        if option.action is DecisionAction.ACT
    )


def expected_progress_builder(
    requests: tuple[RequestState, ...],
    obligations: tuple[Obligation, ...],
    *,
    slot: int,
    action_used: int,
    config: RuntimeConfig,
) -> tuple[CandidateOption, ...]:
    """Maximize expected safe progress while retaining exact feasibility.

    The score is public validity belief times request value. It ignores
    invalidity loss, verification value, queue prices, and hidden outcomes.
    The exact selector still enforces the shared action capacity, lineage
    exclusion, and guaranteed ledger.
    """

    by_request = {state.spec.request_id: state.spec for state in requests}
    return tuple(
        replace(
            option,
            score=(
                option.predicted_validity
                * by_request[option.request_id].value
            ),
        )
        for option in act_only_builder(
            requests,
            obligations,
            slot=slot,
            action_used=action_used,
            config=config,
        )
    )


def verify_first_builder(
    requests: tuple[RequestState, ...],
    obligations: tuple[Obligation, ...],
    *,
    slot: int,
    action_used: int,
    config: RuntimeConfig,
) -> tuple[CandidateOption, ...]:
    """Verification-heavy stress ablation, not an optimized strong baseline."""

    base = r7b_default_builder(
        requests,
        obligations,
        slot=slot,
        action_used=action_used,
        config=config,
    )
    by_request: dict[str, list[CandidateOption]] = {}
    for option in base:
        by_request.setdefault(option.request_id, []).append(option)
    request_values = {
        state.spec.request_id: state.spec.value for state in requests
    }

    selected: list[CandidateOption] = []
    for request_id in sorted(by_request):
        candidates = by_request[request_id]
        verify = tuple(
            option
            for option in candidates
            if option.action is DecisionAction.VERIFY
        )
        allowed = verify or tuple(
            option
            for option in candidates
            if option.action is DecisionAction.ACT
        )
        selected.extend(
            replace(
                option,
                score=request_values[request_id],
            )
            for option in allowed
        )
    return tuple(selected)


def aggregate_binding_builder(
    requests: tuple[RequestState, ...],
    obligations: tuple[Obligation, ...],
    *,
    slot: int,
    action_used: int,
    config: RuntimeConfig,
) -> tuple[CandidateOption, ...]:
    """Ablate per-lineage estimates with one public batch-level estimate.

    Pending requests receive copies of their original public specifications in
    which ``lineage_quality`` and ``hazard_per_slot`` are replaced by the
    pending-batch means.  Identifiers, certificate bindings, deadlines, values,
    and every resource footprint remain unchanged.
    """

    pending = tuple(
        state
        for state in requests
        if state.status is RequestStatus.PENDING
    )
    if not pending:
        return r7b_default_builder(
            requests,
            obligations,
            slot=slot,
            action_used=action_used,
            config=config,
        )

    aggregate_quality = fmean(
        state.spec.lineage_quality for state in pending
    )
    aggregate_hazard = fmean(
        state.spec.hazard_per_slot for state in pending
    )
    pending_ids = frozenset(
        state.spec.request_id for state in pending
    )
    aggregate_requests = tuple(
        replace(
            state,
            spec=replace(
                state.spec,
                lineage_quality=aggregate_quality,
                hazard_per_slot=aggregate_hazard,
            ),
        )
        if state.spec.request_id in pending_ids
        else state
        for state in requests
    )
    return build_candidates(
        aggregate_requests,
        obligations,
        slot=slot,
        action_used=action_used,
        config=config,
    )


RISK_WEIGHT_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
RISK_BUDGET_GRID = (0.05, 0.10, 0.15)
DUAL_GAIN_GRID = (0.05, 0.10, 0.20)
CHANCE_RISK_GRID = (0.10, 0.20, 0.30, 0.40)
FULL_VOI_RISK_GRID = (0.0, 0.25, 1.0)
FULL_VOI_DELAY_GRID = (0.0, 0.05, 0.10)
ADAPTIVE_RECOURSE_DELAY_GRID = (0.0, 0.05, 0.10)
ADAPTIVE_RECOURSE_L9_POINTS = (
    (0.05, 0.05, 0.00),
    (0.05, 0.10, 0.05),
    (0.05, 0.20, 0.10),
    (0.10, 0.05, 0.05),
    (0.10, 0.10, 0.10),
    (0.10, 0.20, 0.00),
    (0.15, 0.05, 0.10),
    (0.15, 0.10, 0.00),
    (0.15, 0.20, 0.05),
)


def _risk_scoring_config(
    config: RuntimeConfig,
    *,
    invalid_loss_weight: float,
) -> RuntimeConfig:
    return replace(
        config,
        controller=replace(
            config.controller,
            invalid_loss_weight=invalid_loss_weight,
        ),
    )


def make_risk_act_builder(invalid_loss_weight: float) -> CandidateBuilder:
    """Create a matched no-VERIFY controller for one frozen risk weight."""

    def builder(
        requests: tuple[RequestState, ...],
        obligations: tuple[Obligation, ...],
        *,
        slot: int,
        action_used: int,
        config: RuntimeConfig,
    ) -> tuple[CandidateOption, ...]:
        scoring_config = _risk_scoring_config(
            config,
            invalid_loss_weight=invalid_loss_weight,
        )
        return tuple(
            option
            for option in build_candidates(
                requests,
                obligations,
                slot=slot,
                action_used=action_used,
                config=scoring_config,
            )
            if option.action is DecisionAction.ACT
        )

    builder.__name__ = (
        f"risk_act_builder_{int(round(100 * invalid_loss_weight)):03d}"
    )
    return builder


def _retain_recourse_voi_options(
    base: tuple[CandidateOption, ...],
    requests: tuple[RequestState, ...],
    obligations: tuple[Obligation, ...],
    *,
    slot: int,
    config: RuntimeConfig,
    require_blocked_act: bool = False,
    unpriced_act_scores: dict[str, float] | None = None,
) -> tuple[CandidateOption, ...]:
    """Keep ACT and positive-VOI VERIFY options with feasible recourse."""

    by_request = {
        state.spec.request_id: state for state in requests
    }
    act_scores = {
        option.request_id: option.score
        for option in base
        if option.action is DecisionAction.ACT
    }
    commitment_kinds = {
        ObligationKind.CLOSURE_PACKET,
        ObligationKind.ROLLBACK_PACKET,
        ObligationKind.REPAIR_SERVICE,
    }
    open_lineages = frozenset(
        by_request[row.request_id].spec.lineage_id
        for row in obligations
        if row.outstanding
        and row.state
        in {
            ObligationState.ACTIVE,
            ObligationState.RESERVED,
        }
        and row.kind in commitment_kinds
        and row.request_id in by_request
    )
    selected = []
    for option in base:
        if option.action is DecisionAction.ACT:
            selected.append(option)
            continue
        if (
            option.diagnostic_voi is None
            or option.diagnostic_voi <= 1e-12
        ):
            continue
        if (
            require_blocked_act
            and act_scores.get(option.request_id, 0.0) > 1e-12
        ):
            continue
        if (
            unpriced_act_scores is not None
            and unpriced_act_scores.get(option.request_id, 0.0)
            <= 1e-12
        ):
            continue
        response = next(
            template
            for template in option.templates
            if template.kind
            is ObligationKind.VERIFY_RESPONSE_PACKET
        )
        observation_slot = response.deadline_slot + 1
        verification_jobs = instantiate_templates(
            request_id=option.request_id,
            action_tag=f"RFVOI_CHECK_{slot}",
            templates=option.templates,
        )
        if recourse_act_feasible(
            by_request[option.request_id],
            obligations + verification_jobs,
            decision_slot=slot,
            act_slot=observation_slot,
            open_lineages=open_lineages,
            config=config,
        ):
            selected.append(option)
    return tuple(selected)


def _instantiate_option_jobs(
    options: tuple[CandidateOption, ...],
    *,
    tag_prefix: str,
) -> tuple[Obligation, ...]:
    rows = []
    for option in options:
        rows.extend(
            instantiate_templates(
                request_id=option.request_id,
                action_tag=(
                    f"{tag_prefix}_{option.action.value}"
                ),
                templates=option.templates,
            )
        )
    return tuple(rows)


def _joint_recourse_feasible(
    selected: tuple[CandidateOption, ...],
    *,
    existing_obligations: tuple[Obligation, ...],
    open_lineages: frozenset[str],
    current_slot: int,
    config: RuntimeConfig,
) -> bool:
    """Check the joint all-valid continuation witness for selected VERIFY."""

    lineages = tuple(option.lineage_id for option in selected)
    if len(set(lineages)) != len(lineages):
        return False
    if any(lineage in open_lineages for lineage in lineages):
        return False

    recourse_by_slot: dict[int, int] = {}
    recourse_jobs = []
    for option in selected:
        if option.action is not DecisionAction.VERIFY:
            continue
        if option.recourse_act_slot is None:
            return False
        recourse_by_slot[option.recourse_act_slot] = (
            recourse_by_slot.get(option.recourse_act_slot, 0)
            + option.recourse_action_units
        )
        recourse_jobs.extend(
            instantiate_templates(
                request_id=option.request_id,
                action_tag=(
                    f"JOINT_RECOURSE_AT_{option.recourse_act_slot}"
                ),
                templates=option.recourse_templates,
            )
        )
    if any(
        units > config.capacities.action_per_slot
        for units in recourse_by_slot.values()
    ):
        return False

    actual_jobs = _instantiate_option_jobs(
        selected,
        tag_prefix=f"RESIDUAL_AT_{current_slot}",
    )
    return envelope_feasible(
        existing_obligations
        + actual_jobs
        + tuple(recourse_jobs),
        capacities=config.capacities,
        current_slot=current_slot,
        horizon=config.horizon,
    )


def residual_recourse_selector(
    options: tuple[CandidateOption, ...],
    *,
    existing_obligations: tuple[Obligation, ...],
    open_lineages: frozenset[str],
    current_slot: int,
    config: RuntimeConfig,
    exact_max_requests: int,
) -> SelectionResult:
    """Admit positive ACT first, then VERIFY from residual capacity."""

    start = perf_counter()
    act_options = tuple(
        option
        for option in options
        if option.action is DecisionAction.ACT
    )
    act_result = select_options(
        act_options,
        existing_obligations=existing_obligations,
        open_lineages=open_lineages,
        current_slot=current_slot,
        config=config,
        exact_max_requests=exact_max_requests,
    )
    act_jobs = _instantiate_option_jobs(
        act_result.selected,
        tag_prefix=f"ACT_STAGE_AT_{current_slot}",
    )
    act_lineages = frozenset(
        option.lineage_id for option in act_result.selected
    )
    verify_options = tuple(
        option
        for option in options
        if option.action is DecisionAction.VERIFY
        and option.score > 0.0
    )
    verify_relaxation = select_options(
        verify_options,
        existing_obligations=existing_obligations + act_jobs,
        open_lineages=open_lineages | act_lineages,
        current_slot=current_slot,
        config=config,
        exact_max_requests=0,
    )
    relaxed_keys = {
        (option.request_id, option.action)
        for option in verify_relaxation.selected
    }
    verify_order = sorted(
        verify_options,
        key=lambda option: (
            (
                0
                if (option.request_id, option.action) in relaxed_keys
                else 1
            ),
            -option.score,
            option.request_id,
        ),
    )

    selected = act_result.selected
    for option in verify_order:
        candidate = selected + (option,)
        if not selection_feasible(
            candidate,
            existing_obligations=existing_obligations,
            open_lineages=open_lineages,
            current_slot=current_slot,
            config=config,
        ):
            continue
        if not _joint_recourse_feasible(
            candidate,
            existing_obligations=existing_obligations,
            open_lineages=open_lineages,
            current_slot=current_slot,
            config=config,
        ):
            continue
        selected = candidate

    selected = tuple(
        sorted(
            selected,
            key=lambda option: (
                option.request_id,
                0 if option.action is DecisionAction.ACT else 1,
            ),
        )
    )
    objective = sum(option.score for option in selected)
    lp_upper_bound = (
        act_result.lp_upper_bound
        + verify_relaxation.lp_upper_bound
    )
    if objective > lp_upper_bound + 1e-7:
        raise RuntimeError(
            "residual recourse objective exceeds staged LP bound"
        )
    return SelectionResult(
        selected=selected,
        objective=objective,
        lp_upper_bound=lp_upper_bound,
        lp_surrogate_gap=max(0.0, lp_upper_bound - objective),
        static_objective=None,
        static_gap=None,
        solve_seconds=perf_counter() - start,
        lp_status=(
            f"ACT_STAGE: {act_result.lp_status}; "
            f"VERIFY_STAGE: {verify_relaxation.lp_status}"
        ),
    )


def make_recourse_voi_builder(
    invalid_loss_weight: float,
) -> CandidateBuilder:
    """Create the recourse-feasible positive-incremental-VOI rule."""

    def builder(
        requests: tuple[RequestState, ...],
        obligations: tuple[Obligation, ...],
        *,
        slot: int,
        action_used: int,
        config: RuntimeConfig,
    ) -> tuple[CandidateOption, ...]:
        scoring_config = _risk_scoring_config(
            config,
            invalid_loss_weight=invalid_loss_weight,
        )
        base = build_candidates(
            requests,
            obligations,
            slot=slot,
            action_used=action_used,
            config=scoring_config,
        )
        return _retain_recourse_voi_options(
            base,
            requests,
            obligations,
            slot=slot,
            config=scoring_config,
        )

    builder.__name__ = (
        "recourse_voi_builder_"
        f"{int(round(100 * invalid_loss_weight)):03d}"
    )
    return builder


def make_full_voi_builder(
    *,
    invalid_loss_weight: float,
    verification_delay_penalty: float,
) -> CandidateBuilder:
    """Create a full-public-state queue-price/VOI controller."""

    def builder(
        requests: tuple[RequestState, ...],
        obligations: tuple[Obligation, ...],
        *,
        slot: int,
        action_used: int,
        config: RuntimeConfig,
    ) -> tuple[CandidateOption, ...]:
        scoring_config = replace(
            config,
            controller=replace(
                config.controller,
                invalid_loss_weight=invalid_loss_weight,
                verification_delay_penalty=(
                    verification_delay_penalty
                ),
            ),
        )
        base = build_candidates(
            requests,
            obligations,
            slot=slot,
            action_used=action_used,
            config=scoring_config,
        )
        return _retain_recourse_voi_options(
            base,
            requests,
            obligations,
            slot=slot,
            config=scoring_config,
        )

    builder.__name__ = (
        "full_voi_builder_"
        f"w{int(round(100 * invalid_loss_weight)):03d}_"
        f"d{int(round(100 * verification_delay_penalty)):03d}"
    )
    return builder


def _adaptive_policy_requests(
    requests: tuple[RequestState, ...],
    *,
    state_mode: str,
) -> tuple[RequestState, ...]:
    """Return the public-state view used by an adaptive controller."""

    if state_mode not in {"full", "aggregate", "freshness_blind"}:
        raise ValueError("unknown adaptive public-state mode")
    if state_mode == "aggregate" and requests:
        quality_values = tuple(
            state.spec.lineage_quality for state in requests
        )
        hazard_values = tuple(
            state.spec.hazard_per_slot for state in requests
        )
        aggregate_quality = (
            quality_values[0]
            if len(set(quality_values)) == 1
            else fmean(quality_values)
        )
        aggregate_hazard = (
            hazard_values[0]
            if len(set(hazard_values)) == 1
            else fmean(hazard_values)
        )
        return tuple(
            replace(
                state,
                spec=replace(
                    state.spec,
                    lineage_quality=aggregate_quality,
                    hazard_per_slot=aggregate_hazard,
                ),
            )
            for state in requests
        )
    if state_mode == "freshness_blind":
        return tuple(
            replace(
                state,
                spec=replace(state.spec, hazard_per_slot=0.0),
            )
            for state in requests
        )
    return requests


def _adaptive_risk_debt(
    requests: tuple[RequestState, ...],
    *,
    risk_budget: float,
) -> float:
    """Compute anticipated cumulative excess risk from public outcomes."""

    observed_unsafe = sum(
        state.closure_valid is False for state in requests
    )
    unresolved_risk = sum(
        1.0
        - (
            state.acted_predicted_validity
            if state.acted_predicted_validity is not None
            else state.belief_valid(state.acted_slot)
        )
        for state in requests
        if state.acted_slot is not None
        and state.closure_valid is None
    )
    return max(
        0.0,
        observed_unsafe
        + unresolved_risk
        - risk_budget * len(requests),
    )


def _anticipated_safe_coverage(
    requests: tuple[RequestState, ...],
) -> tuple[float, float]:
    """Return public safe credit from closed and unresolved commitments."""

    count = 0.0
    value = 0.0
    for state in requests:
        if state.acted_slot is None:
            continue
        if state.closure_valid is True:
            probability = 1.0
        elif state.closure_valid is False:
            probability = 0.0
        else:
            probability = (
                state.acted_predicted_validity
                if state.acted_predicted_validity is not None
                else state.belief_valid(state.acted_slot)
            )
        count += probability
        value += probability * state.spec.value
    return count, value


def _service_coverage_components(
    requests: tuple[RequestState, ...],
) -> tuple[float, float, float, float]:
    """Split safely closed service from unresolved predicted service."""

    realized_count = 0.0
    realized_value = 0.0
    pending_count = 0.0
    pending_value = 0.0
    for state in requests:
        if state.acted_slot is None:
            continue
        if state.closure_valid is True:
            realized_count += 1.0
            realized_value += state.spec.value
        elif state.closure_valid is None:
            probability = (
                state.acted_predicted_validity
                if state.acted_predicted_validity is not None
                else state.belief_valid(state.acted_slot)
            )
            pending_count += probability
            pending_value += probability * state.spec.value
    return (
        realized_count,
        realized_value,
        pending_count,
        pending_value,
    )


@dataclass(frozen=True, slots=True)
class _PendingServiceItem:
    request_id: str
    probability: float
    value: float


@dataclass(frozen=True, slots=True)
class _PendingServiceCertificate:
    item_count: int
    mean_count: float
    mean_value: float
    variance_count: float
    variance_value: float
    backed_count: float
    backed_value: float
    count_quantile: float
    value_quantile: float
    reliability: float
    tail_budget_per_coordinate: float


@dataclass(frozen=True, slots=True)
class _ExactActionServiceAudit:
    selected: tuple[CandidateOption, ...]
    certificate: _PendingServiceCertificate
    service_anchor_count: float
    service_anchor_value: float
    requested_joint_probability: float
    certified_joint_probability: float
    numerical_mass_error: float
    requested_floor_count: float
    requested_floor_value: float
    applied_floor_count: float
    applied_floor_value: float
    unattainable_deficit_count: float
    unattainable_deficit_value: float
    service_scale: float
    qualified: bool
    enumerated_subsets: int
    resource_feasible_subsets: int


def _joint_bernoulli_service_distribution(
    items: tuple[_PendingServiceItem, ...],
) -> tuple[dict[tuple[int, float], float], float]:
    """Return the exact joint count/value law on 12-decimal value support."""

    distribution: dict[tuple[int, float], float] = {(0, 0.0): 1.0}
    for item in items:
        if not 0.0 <= item.probability <= 1.0:
            raise ValueError(
                "action service probability must lie in [0, 1]"
            )
        next_distribution: dict[tuple[int, float], float] = {}
        for (count, value), mass in distribution.items():
            failed = (count, round(value, 12))
            safe = (count + 1, round(value + item.value, 12))
            next_distribution[failed] = (
                next_distribution.get(failed, 0.0)
                + mass * (1.0 - item.probability)
            )
            next_distribution[safe] = (
                next_distribution.get(safe, 0.0)
                + mass * item.probability
            )
        distribution = next_distribution
    total_mass = sum(distribution.values())
    mass_error = abs(total_mass - 1.0)
    if mass_error > 1e-12:
        raise RuntimeError(
            "joint action service distribution lost probability mass"
        )
    return distribution, mass_error


def _joint_service_probability(
    distribution: dict[tuple[int, float], float],
    *,
    floor_count: float,
    floor_value: float,
) -> float:
    if floor_count < 0.0 or floor_value < 0.0:
        raise ValueError("joint service floors must be nonnegative")
    return sum(
        mass
        for (count, value), mass in distribution.items()
        if count + 1e-12 >= floor_count
        and value + 1e-12 >= floor_value
    )


def _joint_service_scale_quantile(
    distribution: dict[tuple[int, float], float],
    *,
    requested_floor_count: float,
    requested_floor_value: float,
    reliability: float,
) -> float:
    """Return the largest common floor scale certified at reliability."""

    if not 0.0 < reliability <= 1.0:
        raise ValueError("joint service reliability must lie in (0, 1]")
    if requested_floor_count < 0.0 or requested_floor_value < 0.0:
        raise ValueError("requested joint service floors must be nonnegative")
    if (
        requested_floor_count <= 1e-12
        and requested_floor_value <= 1e-12
    ):
        return 1.0
    candidates = {0.0, 1.0}
    for count, value in distribution:
        ratios = []
        if requested_floor_count > 1e-12:
            ratios.append(count / requested_floor_count)
        if requested_floor_value > 1e-12:
            ratios.append(value / requested_floor_value)
        candidates.add(min(1.0, max(0.0, min(ratios))))
    certified = 0.0
    for scale in sorted(candidates):
        probability = _joint_service_probability(
            distribution,
            floor_count=requested_floor_count * scale,
            floor_value=requested_floor_value * scale,
        )
        if probability + 1e-12 >= reliability:
            certified = scale
    return certified


def _pending_service_items(
    requests: tuple[RequestState, ...],
    *,
    additional_act_options: tuple[CandidateOption, ...] = (),
) -> tuple[_PendingServiceItem, ...]:
    """Return each unresolved identity-bound commitment exactly once."""

    request_states = {
        state.spec.request_id: state for state in requests
    }
    items: list[_PendingServiceItem] = []
    represented: set[str] = set()
    for state in requests:
        if state.acted_slot is None or state.closure_valid is not None:
            continue
        probability = (
            state.acted_predicted_validity
            if state.acted_predicted_validity is not None
            else state.belief_valid(state.acted_slot)
        )
        request_id = state.spec.request_id
        if request_id in represented:
            raise RuntimeError(
                "pending service credit contains a duplicate identity"
            )
        represented.add(request_id)
        items.append(
            _PendingServiceItem(
                request_id=request_id,
                probability=probability,
                value=state.spec.value,
            )
        )
    for option in additional_act_options:
        if option.action is not DecisionAction.ACT:
            continue
        request_id = option.request_id
        if request_id in represented:
            raise RuntimeError(
                "selected ACT attempts to spend pending credit twice"
            )
        state = request_states.get(request_id)
        if state is None:
            raise RuntimeError(
                "selected ACT lacks a public request state"
            )
        represented.add(request_id)
        items.append(
            _PendingServiceItem(
                request_id=request_id,
                probability=option.predicted_validity,
                value=state.spec.value,
            )
        )
    return tuple(items)


def _sparse_bernoulli_distribution(
    items: tuple[_PendingServiceItem, ...],
    *,
    weighted: bool,
) -> dict[float, float]:
    """Convolve the public Bernoulli outcomes over their sparse support."""

    distribution = {0.0: 1.0}
    for item in items:
        probability = item.probability
        if not 0.0 <= probability <= 1.0:
            raise ValueError(
                "pending service probability must lie in [0, 1]"
            )
        if weighted:
            integer_tick = round(item.value)
            if (
                item.value < 0.0
                or abs(item.value - integer_tick) > 1e-12
            ):
                raise ValueError(
                    "pending service value must use nonnegative "
                    "integer ticks"
                )
            increment = float(integer_tick)
        else:
            increment = 1.0
        next_distribution: dict[float, float] = {}
        for support, mass in distribution.items():
            failed_support = support
            safe_support = support + increment
            next_distribution[failed_support] = (
                next_distribution.get(failed_support, 0.0)
                + mass * (1.0 - probability)
            )
            next_distribution[safe_support] = (
                next_distribution.get(safe_support, 0.0)
                + mass * probability
            )
        retained = {
            support: mass
            for support, mass in next_distribution.items()
            if mass > 1e-15
        }
        discarded_mass = sum(
            mass
            for mass in next_distribution.values()
            if mass <= 1e-15
        )
        if discarded_mass > 0.0:
            retained[0.0] = retained.get(0.0, 0.0) + discarded_mass
        distribution = retained
    total_mass = sum(distribution.values())
    if abs(total_mass - 1.0) > 1e-10:
        raise RuntimeError(
            "pending service distribution lost probability mass"
        )
    return {
        support: mass / total_mass
        for support, mass in distribution.items()
    }


def _lower_tail_service_quantile(
    distribution: dict[float, float],
    *,
    tail_budget: float,
) -> float:
    """Return max q with Pr[S < q] no larger than the tail budget."""

    if not 0.0 <= tail_budget < 1.0:
        raise ValueError("tail budget must lie in [0, 1)")
    if not distribution:
        raise ValueError("service distribution must not be empty")
    cumulative_below = 0.0
    quantile = min(distribution)
    for support in sorted(distribution):
        if cumulative_below <= tail_budget + 1e-12:
            quantile = support
        cumulative_below += distribution[support]
    return quantile


def _pending_service_certificate_from_distributions(
    *,
    item_count: int,
    mean_count: float,
    mean_value: float,
    variance_count: float,
    variance_value: float,
    count_distribution: dict[float, float],
    value_distribution: dict[float, float],
    reliability: float,
) -> _PendingServiceCertificate:
    """Build a certificate from the canonical sparse service laws."""

    if not 0.0 < reliability <= 1.0:
        raise ValueError("credit reliability must lie in (0, 1]")
    if item_count < 0:
        raise ValueError("pending service item count must be nonnegative")
    tail_budget = (1.0 - reliability) / 2.0
    count_quantile = _lower_tail_service_quantile(
        count_distribution,
        tail_budget=tail_budget,
    )
    value_quantile = _lower_tail_service_quantile(
        value_distribution,
        tail_budget=tail_budget,
    )
    return _PendingServiceCertificate(
        item_count=item_count,
        mean_count=mean_count,
        mean_value=mean_value,
        variance_count=variance_count,
        variance_value=variance_value,
        backed_count=min(mean_count, count_quantile),
        backed_value=min(mean_value, value_quantile),
        count_quantile=count_quantile,
        value_quantile=value_quantile,
        reliability=reliability,
        tail_budget_per_coordinate=tail_budget,
    )


def _exact_pending_service_certificate(
    items: tuple[_PendingServiceItem, ...],
    *,
    reliability: float,
) -> _PendingServiceCertificate:
    """Certify jointly spendable count/value credit from public beliefs."""

    mean_count = sum(item.probability for item in items)
    mean_value = sum(
        item.probability * item.value for item in items
    )
    variance_count = sum(
        item.probability * (1.0 - item.probability)
        for item in items
    )
    variance_value = sum(
        item.value * item.value
        * item.probability
        * (1.0 - item.probability)
        for item in items
    )
    return _pending_service_certificate_from_distributions(
        item_count=len(items),
        mean_count=mean_count,
        mean_value=mean_value,
        variance_count=variance_count,
        variance_value=variance_value,
        count_distribution=_sparse_bernoulli_distribution(
            items,
            weighted=False,
        ),
        value_distribution=_sparse_bernoulli_distribution(
            items,
            weighted=True,
        ),
        reliability=reliability,
    )


def _exact_action_service_select(
    options: tuple[CandidateOption, ...],
    *,
    requests: tuple[RequestState, ...],
    reliability: float,
    requested_floor_count: float,
    requested_floor_value: float,
    existing_obligations: tuple[Obligation, ...],
    open_lineages: frozenset[str],
    current_slot: int,
    config: RuntimeConfig,
    maximum_option_count: int = 18,
) -> _ExactActionServiceAudit:
    """Select the highest-utility set under an exact action-side certificate.

    Every resource-feasible ACT subset is audited under the public independent
    Bernoulli belief model.  If the requested count/value floor is attainable,
    utility is maximized over all certified subsets.  Otherwise the selector
    maximizes the common certified fraction of both coordinates and records the
    remaining deficit explicitly.
    """

    if not 0.0 < reliability <= 1.0:
        raise ValueError("action reliability must lie in (0, 1]")
    if requested_floor_count < 0.0 or requested_floor_value < 0.0:
        raise ValueError("requested action floors must be nonnegative")
    if any(option.action is not DecisionAction.ACT for option in options):
        raise ValueError("exact action certificate accepts ACT options only")
    if len({option.request_id for option in options}) != len(options):
        raise ValueError("exact action certificate requires unique identities")
    if len(options) > maximum_option_count:
        raise RuntimeError(
            "exact action certificate option bound exceeded: "
            f"{len(options)} > {maximum_option_count}"
        )
    if any(option.action_units <= 0 for option in options):
        raise ValueError("exact action certificate requires positive ACT units")

    request_states = {
        state.spec.request_id: state for state in requests
    }
    if any(option.request_id not in request_states for option in options):
        raise ValueError("exact action certificate lacks a request state")
    max_selected = min(
        len(options),
        (
            config.capacities.action_per_slot
            // min(option.action_units for option in options)
        )
        if options
        else 0,
    )
    common = {
        "existing_obligations": existing_obligations,
        "open_lineages": open_lineages,
        "current_slot": current_slot,
        "config": config,
    }
    tolerance = 1e-10
    enumerated_subsets = 0
    resource_feasible_subsets = 0
    feasible_anchor_rows: list[
        tuple[float, float, tuple[str, ...]]
    ] = []
    best: _ExactActionServiceAudit | None = None
    best_score = float("-inf")
    best_work = float("inf")
    best_key: tuple[str, ...] | None = None

    for size in range(max_selected + 1):
        for indices in combinations(range(len(options)), size):
            enumerated_subsets += 1
            selected = tuple(options[index] for index in indices)
            if sum(option.action_units for option in selected) > (
                config.capacities.action_per_slot
            ):
                continue
            if not selection_feasible(selected, **common):
                continue
            resource_feasible_subsets += 1
            feasible_anchor_rows.append(
                (
                    sum(
                        option.expected_safe_value
                        for option in selected
                    ),
                    sum(
                        option.expected_safe_count
                        for option in selected
                    ),
                    tuple(option.request_id for option in selected),
                )
            )
            items = tuple(
                _PendingServiceItem(
                    request_id=option.request_id,
                    probability=option.predicted_validity,
                    value=request_states[option.request_id].spec.value,
                )
                for option in selected
            )
            distribution, mass_error = (
                _joint_bernoulli_service_distribution(items)
            )
            requested_joint_probability = _joint_service_probability(
                distribution,
                floor_count=requested_floor_count,
                floor_value=requested_floor_value,
            )
            service_scale = _joint_service_scale_quantile(
                distribution,
                requested_floor_count=requested_floor_count,
                requested_floor_value=requested_floor_value,
                reliability=reliability,
            )
            qualified = (
                requested_joint_probability + 1e-12 >= reliability
            )
            applied_floor_count = (
                requested_floor_count * service_scale
            )
            applied_floor_value = (
                requested_floor_value * service_scale
            )
            certified_joint_probability = _joint_service_probability(
                distribution,
                floor_count=applied_floor_count,
                floor_value=applied_floor_value,
            )
            score = sum(option.score for option in selected)
            work = sum(
                option.expected_commitment_work for option in selected
            )
            selected_key = tuple(option.request_id for option in selected)
            if best is None:
                better = True
            elif qualified != best.qualified:
                better = qualified
            elif not qualified and (
                service_scale > best.service_scale + tolerance
            ):
                better = True
            elif not qualified and (
                service_scale + tolerance < best.service_scale
            ):
                better = False
            elif score > best_score + tolerance:
                better = True
            elif score + tolerance < best_score:
                better = False
            elif work + tolerance < best_work:
                better = True
            elif work > best_work + tolerance:
                better = False
            else:
                better = best_key is None or selected_key < best_key
            if better:
                best = _ExactActionServiceAudit(
                    selected=selected,
                    certificate=_exact_pending_service_certificate(
                        items,
                        reliability=reliability,
                    ),
                    service_anchor_count=0.0,
                    service_anchor_value=0.0,
                    requested_joint_probability=(
                        requested_joint_probability
                    ),
                    certified_joint_probability=(
                        certified_joint_probability
                    ),
                    numerical_mass_error=mass_error,
                    requested_floor_count=requested_floor_count,
                    requested_floor_value=requested_floor_value,
                    applied_floor_count=applied_floor_count,
                    applied_floor_value=applied_floor_value,
                    unattainable_deficit_count=max(
                        0.0,
                        requested_floor_count - applied_floor_count,
                    ),
                    unattainable_deficit_value=max(
                        0.0,
                        requested_floor_value - applied_floor_value,
                    ),
                    service_scale=service_scale,
                    qualified=qualified,
                    enumerated_subsets=enumerated_subsets,
                    resource_feasible_subsets=resource_feasible_subsets,
                )
                best_score = score
                best_work = work
                best_key = selected_key

    if best is None:
        raise RuntimeError(
            "exact action certificate found no resource-feasible subset"
        )
    optimum_anchor_value = max(
        value for value, _, _ in feasible_anchor_rows
    )
    anchor_value_tolerance = 1e-9 * max(
        1.0,
        abs(optimum_anchor_value),
    )
    optimum_anchor_count = max(
        count
        for value, count, _ in feasible_anchor_rows
        if value + anchor_value_tolerance >= optimum_anchor_value
    )
    anchor_count_tolerance = 1e-9 * max(
        1.0,
        abs(optimum_anchor_count),
    )
    anchor_value, anchor_count, _ = min(
        (
            row
            for row in feasible_anchor_rows
            if row[0] + anchor_value_tolerance >= optimum_anchor_value
            and row[1] + anchor_count_tolerance >= optimum_anchor_count
        ),
        key=lambda row: (-row[0], -row[1], row[2]),
    )
    return replace(
        best,
        service_anchor_count=anchor_count,
        service_anchor_value=anchor_value,
        enumerated_subsets=enumerated_subsets,
        resource_feasible_subsets=resource_feasible_subsets,
    )


def _certified_service_headroom(
    *,
    realized: float,
    pending: float,
    reference: float,
    retention: float,
) -> float:
    """Return signed headroom without making pending surplus spendable."""

    target = retention * reference
    return max(0.0, realized - target) - max(
        0.0,
        target - realized - pending,
    )


def _solvency_service_bonus(
    option: CandidateOption,
    *,
    gain: float,
    count_deficit: float,
    normalized_value_deficit: float,
    value_scale: float,
) -> float:
    """Return the one-step service-debt drift reward for one ACT."""

    if gain < 0.0:
        raise ValueError("solvency price gain must be nonnegative")
    if count_deficit < 0.0 or normalized_value_deficit < 0.0:
        raise ValueError("solvency deficits must be nonnegative")
    if value_scale <= 0.0:
        raise ValueError("service value scale must be positive")
    if option.action is not DecisionAction.ACT:
        return 0.0
    return gain * (
        count_deficit * option.expected_safe_count
        + normalized_value_deficit
        * option.expected_safe_value
        / value_scale
    )


def _nonbankable_quadratic_drift_reward(
    *,
    debt_count: float,
    normalized_debt_value: float,
    credit_gain_count: float,
    normalized_credit_gain_value: float,
) -> tuple[float, float, float]:
    """Return exact quadratic-potential reduction under capped credit."""

    values = (
        debt_count,
        normalized_debt_value,
        credit_gain_count,
        normalized_credit_gain_value,
    )
    if any(not isfinite(value) or value < 0.0 for value in values):
        raise ValueError(
            "solvency debt and set-credit gains must be finite and nonnegative"
        )
    applied_count = min(debt_count, credit_gain_count)
    applied_value = min(
        normalized_debt_value,
        normalized_credit_gain_value,
    )
    reward = (
        debt_count * applied_count
        - 0.5 * applied_count**2
        + normalized_debt_value * applied_value
        - 0.5 * applied_value**2
    )
    return reward, applied_count, applied_value


@dataclass(frozen=True, slots=True)
class _ExactSetDriftAudit:
    selected: tuple[CandidateOption, ...]
    drift_objective: float
    normalized_utility: float
    drift_reward: float
    credit_gain_count: float
    credit_gain_value: float
    applied_credit_count: float
    applied_credit_value: float
    violated_scenarios: tuple[int, ...]
    enumerated_subsets: int
    resource_feasible_subsets: int
    admissible_subsets: int
    solver_mode: str = "EXACT_ENUMERATION"
    explored_nodes: int = 0
    bound_pruned_nodes: int = 0
    feasibility_pruned_nodes: int = 0
    dominance_pruned_nodes: int = 0
    certificate_evaluations: int = 0


@dataclass(frozen=True, slots=True)
class _CertificateFrontierState:
    utility_score: float
    commitment_work: float
    expected_safe_count: float
    expected_safe_value: float
    certificate_mean_count: float
    certificate_mean_value: float
    scenario_counts: tuple[float, ...]
    scenario_values: tuple[float, ...]
    count_distribution: dict[float, float]
    value_distribution: dict[float, float]


def _exact_set_credit_drift_select(
    options: tuple[CandidateOption, ...],
    *,
    requests: tuple[RequestState, ...],
    pending_before: _PendingServiceCertificate,
    credit_reliability: float,
    utility_weight: float,
    debt_count: float,
    normalized_debt_value: float,
    value_scale: float,
    scenarios: tuple[ScenarioServiceFloor, ...],
    maximum_violations: int,
    minimum_safe_count: float | None,
    minimum_safe_value: float | None,
    existing_obligations: tuple[Obligation, ...],
    open_lineages: frozenset[str],
    current_slot: int,
    config: RuntimeConfig,
    maximum_option_count: int = 18,
    nonbankable_quadratic: bool = False,
) -> _ExactSetDriftAudit:
    """Exactly optimize non-additive backed-credit drift for bounded ACT sets."""

    if utility_weight <= 0.0 or not isfinite(utility_weight):
        raise ValueError("set-drift utility weight must be finite and positive")
    if debt_count < 0.0 or normalized_debt_value < 0.0:
        raise ValueError("set-drift debts must be nonnegative")
    if value_scale <= 0.0:
        raise ValueError("set-drift value scale must be positive")
    if not 0 <= maximum_violations <= len(scenarios):
        raise ValueError("invalid set-drift scenario violation budget")
    if any(option.action is not DecisionAction.ACT for option in options):
        raise ValueError("exact set-drift selection accepts ACT options only")
    if len({option.request_id for option in options}) != len(options):
        raise ValueError("exact set-drift options must have unique identities")
    if len(options) > maximum_option_count:
        raise RuntimeError(
            "exact set-drift option bound exceeded: "
            f"{len(options)} > {maximum_option_count}"
        )
    if any(option.action_units <= 0 for option in options):
        raise ValueError("exact set-drift ACT units must be positive")
    if any(
        len(scenario.option_safe_count) != len(options)
        or len(scenario.option_safe_value) != len(options)
        for scenario in scenarios
    ):
        raise ValueError("set-drift scenarios do not match ACT options")

    max_selected = min(
        len(options),
        config.capacities.action_per_slot
        // min(option.action_units for option in options)
        if options
        else 0,
    )
    common = {
        "existing_obligations": existing_obligations,
        "open_lineages": open_lineages,
        "current_slot": current_slot,
        "config": config,
    }
    enumerated_subsets = 0
    resource_feasible_subsets = 0
    admissible_subsets = 0
    best: _ExactSetDriftAudit | None = None
    best_key: tuple[tuple[str, str], ...] | None = None
    tolerance = 1e-10

    for size in range(max_selected + 1):
        for indices in combinations(range(len(options)), size):
            enumerated_subsets += 1
            selected = tuple(options[index] for index in indices)
            if sum(option.action_units for option in selected) > (
                config.capacities.action_per_slot
            ):
                continue
            selected_safe_count = sum(
                option.expected_safe_count for option in selected
            )
            selected_safe_value = sum(
                option.expected_safe_value for option in selected
            )
            if (
                minimum_safe_count is not None
                and selected_safe_count + 1e-9 < minimum_safe_count
            ):
                continue
            if (
                minimum_safe_value is not None
                and selected_safe_value + 1e-9 < minimum_safe_value
            ):
                continue
            if not selection_feasible(selected, **common):
                continue
            resource_feasible_subsets += 1

            violated = tuple(
                scenario_index
                for scenario_index, scenario in enumerate(scenarios)
                if (
                    sum(
                        scenario.option_safe_count[index]
                        for index in indices
                    )
                    + 1e-9
                    < scenario.required_count
                    or sum(
                        scenario.option_safe_value[index]
                        for index in indices
                    )
                    + 1e-9
                    < scenario.required_value
                )
            )
            if len(violated) > maximum_violations:
                continue
            admissible_subsets += 1

            pending_after = _exact_pending_service_certificate(
                _pending_service_items(
                    requests,
                    additional_act_options=selected,
                ),
                reliability=credit_reliability,
            )
            credit_gain_count = max(
                0.0,
                pending_after.backed_count - pending_before.backed_count,
            )
            credit_gain_value = max(
                0.0,
                pending_after.backed_value - pending_before.backed_value,
            )
            normalized_credit_gain_value = credit_gain_value / value_scale
            if nonbankable_quadratic:
                (
                    drift_reward,
                    applied_credit_count,
                    applied_credit_value_normalized,
                ) = _nonbankable_quadratic_drift_reward(
                    debt_count=debt_count,
                    normalized_debt_value=normalized_debt_value,
                    credit_gain_count=credit_gain_count,
                    normalized_credit_gain_value=(
                        normalized_credit_gain_value
                    ),
                )
                applied_credit_value = (
                    applied_credit_value_normalized * value_scale
                )
            else:
                applied_credit_count = credit_gain_count
                applied_credit_value = credit_gain_value
                drift_reward = (
                    debt_count * credit_gain_count
                    + normalized_debt_value
                    * normalized_credit_gain_value
                )
            normalized_utility = (
                sum(option.score for option in selected) / value_scale
            )
            drift_objective = (
                utility_weight * normalized_utility + drift_reward
            )
            commitment_work = sum(
                option.expected_commitment_work for option in selected
            )
            selected_key = tuple(
                (option.request_id, option.action.value)
                for option in selected
            )
            candidate = _ExactSetDriftAudit(
                selected=selected,
                drift_objective=drift_objective,
                normalized_utility=normalized_utility,
                drift_reward=drift_reward,
                credit_gain_count=credit_gain_count,
                credit_gain_value=credit_gain_value,
                applied_credit_count=applied_credit_count,
                applied_credit_value=applied_credit_value,
                violated_scenarios=violated,
                enumerated_subsets=enumerated_subsets,
                resource_feasible_subsets=resource_feasible_subsets,
                admissible_subsets=admissible_subsets,
            )
            if best is None:
                best = candidate
                best_key = selected_key
                continue
            better = drift_objective > best.drift_objective + tolerance
            tied = abs(drift_objective - best.drift_objective) <= tolerance
            if tied:
                better = (
                    normalized_utility
                    > best.normalized_utility + tolerance
                )
                utility_tied = (
                    abs(
                        normalized_utility - best.normalized_utility
                    )
                    <= tolerance
                )
                if utility_tied:
                    best_work = sum(
                        option.expected_commitment_work
                        for option in best.selected
                    )
                    better = commitment_work < best_work - tolerance
                    if (
                        abs(commitment_work - best_work) <= tolerance
                        and best_key is not None
                    ):
                        better = selected_key < best_key
            if better:
                best = candidate
                best_key = selected_key

    if best is None:
        raise RuntimeError("exact set-drift selector found no admissible set")
    return replace(
        best,
        enumerated_subsets=enumerated_subsets,
        resource_feasible_subsets=resource_feasible_subsets,
        admissible_subsets=admissible_subsets,
    )


def _append_sparse_bernoulli(
    distribution: dict[float, float],
    *,
    probability: float,
    increment: float,
) -> dict[float, float]:
    """Convolve one Bernoulli service item into a sparse marginal law."""

    if not 0.0 <= probability <= 1.0:
        raise ValueError("service probability must lie in [0, 1]")
    if increment < 0.0 or not isfinite(increment):
        raise ValueError("service increment must be finite and nonnegative")
    next_distribution: dict[float, float] = {}
    for support, mass in distribution.items():
        failed_support = support
        safe_support = support + increment
        next_distribution[failed_support] = (
            next_distribution.get(failed_support, 0.0)
            + mass * (1.0 - probability)
        )
        next_distribution[safe_support] = (
            next_distribution.get(safe_support, 0.0)
            + mass * probability
        )
    retained = {
        support: mass
        for support, mass in next_distribution.items()
        if mass > 1e-15
    }
    discarded_mass = sum(
        mass
        for mass in next_distribution.values()
        if mass <= 1e-15
    )
    if discarded_mass > 0.0:
        retained[0.0] = retained.get(0.0, 0.0) + discarded_mass
    total_mass = sum(retained.values())
    if abs(total_mass - 1.0) > 1e-10:
        raise RuntimeError(
            "incremental service distribution lost probability mass"
        )
    return {
        support: mass / total_mass
        for support, mass in retained.items()
    }


def _same_certificate_state(
    lhs: _CertificateFrontierState,
    rhs: _CertificateFrontierState,
) -> bool:
    """Return whether two prefixes induce the same exact certificate state."""

    return (
        lhs.certificate_mean_count == rhs.certificate_mean_count
        and lhs.certificate_mean_value == rhs.certificate_mean_value
        and lhs.count_distribution == rhs.count_distribution
        and lhs.value_distribution == rhs.value_distribution
    )


def _partial_resource_signature(
    selected: tuple[CandidateOption, ...],
) -> tuple[int, tuple[tuple[str, int, int, int], ...]]:
    """Return the exact guaranteed-work signature relevant to future EDF."""

    loads: dict[tuple[str, int, int], int] = {}
    for option in selected:
        for template in option.templates:
            if template.service_class is not ServiceClass.GUARANTEED:
                continue
            key = (
                template.resource.value,
                template.release_slot,
                template.deadline_slot,
            )
            loads[key] = loads.get(key, 0) + template.units
    return (
        sum(option.action_units for option in selected),
        tuple(
            sorted(
                (
                    resource,
                    release_slot,
                    deadline_slot,
                    units,
                )
                for (
                    resource,
                    release_slot,
                    deadline_slot,
                ), units in loads.items()
            )
        ),
    )


def _fractional_action_utility_upper(
    options: tuple[CandidateOption, ...],
    *,
    remaining_action_units: int,
) -> float:
    """Return an admissible fractional-knapsack upper bound on utility."""

    if remaining_action_units <= 0:
        return 0.0
    rows = sorted(
        (
            option
            for option in options
            if option.score > 0.0
        ),
        key=lambda option: (
            -(option.score / option.action_units),
            option.request_id,
        ),
    )
    capacity = float(remaining_action_units)
    bound = 0.0
    for option in rows:
        if capacity <= 0.0:
            break
        fraction = min(1.0, capacity / option.action_units)
        bound += fraction * option.score
        capacity -= fraction * option.action_units
    return bound


def _represent_cdbb_options(
    options: tuple[CandidateOption, ...],
    *,
    request_states: dict[str, RequestState],
    maximum_option_count: int,
) -> tuple[CandidateOption, ...]:
    """Form the deterministic receiver-visible ACT batch solved by CDBB."""

    act_options = tuple(
        option
        for option in options
        if option.action is DecisionAction.ACT
    )
    if len(act_options) <= maximum_option_count:
        return options
    ranked = sorted(
        act_options,
        key=lambda option: (
            request_states[option.request_id].spec.latest_act_slot,
            -(
                max(0.0, option.score)
                / max(1, option.action_units)
            ),
            option.request_id,
        ),
    )
    represented_ids = {
        option.request_id
        for option in ranked[:maximum_option_count]
    }
    return tuple(
        option
        for option in options
        if (
            option.action is not DecisionAction.ACT
            or option.request_id in represented_ids
        )
    )


def _certificate_frontier_set_credit_select(
    options: tuple[CandidateOption, ...],
    *,
    requests: tuple[RequestState, ...],
    pending_before: _PendingServiceCertificate,
    credit_reliability: float,
    utility_weight: float,
    debt_count: float,
    normalized_debt_value: float,
    value_scale: float,
    scenarios: tuple[ScenarioServiceFloor, ...],
    maximum_violations: int,
    minimum_safe_count: float | None,
    minimum_safe_value: float | None,
    existing_obligations: tuple[Obligation, ...],
    open_lineages: frozenset[str],
    current_slot: int,
    config: RuntimeConfig,
    maximum_option_count: int = 32,
) -> _ExactSetDriftAudit:
    """Solve CSDC exactly with certificate-aware branch and bound.

    The search preserves the bounded enumeration objective, but prunes a
    partial portfolio when a resource/service test fails, an admissible
    utility-plus-potential upper bound cannot beat the incumbent, or a prefix
    with the same exact certificate and future-relevant state has strictly
    better utility/work coordinates.
    """

    if utility_weight <= 0.0 or not isfinite(utility_weight):
        raise ValueError(
            "certificate-frontier utility weight must be finite and positive"
        )
    if debt_count < 0.0 or normalized_debt_value < 0.0:
        raise ValueError(
            "certificate-frontier debts must be nonnegative"
        )
    if value_scale <= 0.0:
        raise ValueError("service value scale must be positive")
    if not 0 <= maximum_violations <= len(scenarios):
        raise ValueError(
            "invalid certificate-frontier scenario violation budget"
        )
    if any(option.action is not DecisionAction.ACT for option in options):
        raise ValueError(
            "certificate-frontier selection accepts ACT options only"
        )
    if len({option.request_id for option in options}) != len(options):
        raise ValueError(
            "certificate-frontier options must have unique identities"
        )
    if len(options) > maximum_option_count:
        raise RuntimeError(
            "certificate-frontier safety bound exceeded: "
            f"{len(options)} > {maximum_option_count}"
        )
    if any(option.action_units <= 0 for option in options):
        raise ValueError(
            "certificate-frontier ACT units must be positive"
        )
    if any(
        len(scenario.option_safe_count) != len(options)
        or len(scenario.option_safe_value) != len(options)
        for scenario in scenarios
    ):
        raise ValueError(
            "certificate-frontier scenarios do not match ACT options"
        )

    request_states = {
        state.spec.request_id: state for state in requests
    }
    if any(option.request_id not in request_states for option in options):
        raise RuntimeError(
            "certificate-frontier option lacks a public request state"
        )
    pending_items = _pending_service_items(requests)
    base_count_distribution = _sparse_bernoulli_distribution(
        pending_items,
        weighted=False,
    )
    base_value_distribution = _sparse_bernoulli_distribution(
        pending_items,
        weighted=True,
    )
    option_items = tuple(
        _PendingServiceItem(
            request_id=option.request_id,
            probability=option.predicted_validity,
            value=request_states[option.request_id].spec.value,
        )
        for option in options
    )

    search_order = tuple(
        sorted(
            range(len(options)),
            key=lambda index: (
                -(
                    utility_weight
                    * max(0.0, options[index].score)
                    / value_scale
                    + debt_count * option_items[index].probability
                    + normalized_debt_value
                    * option_items[index].probability
                    * option_items[index].value
                    / value_scale
                ),
                options[index].request_id,
            ),
        )
    )
    ordered_options = tuple(options[index] for index in search_order)
    ordered_items = tuple(option_items[index] for index in search_order)
    max_selected = min(
        len(options),
        config.capacities.action_per_slot
        // min(option.action_units for option in options)
        if options
        else 0,
    )
    scenario_count = len(scenarios)
    suffix_expected_count = [0.0] * (len(options) + 1)
    suffix_expected_value = [0.0] * (len(options) + 1)
    suffix_mean_count = [0.0] * (len(options) + 1)
    suffix_mean_value = [0.0] * (len(options) + 1)
    suffix_scenario_counts = [
        [0.0] * scenario_count for _ in range(len(options) + 1)
    ]
    suffix_scenario_values = [
        [0.0] * scenario_count for _ in range(len(options) + 1)
    ]
    suffix_lineages: list[frozenset[str]] = [
        frozenset() for _ in range(len(options) + 1)
    ]
    for depth in range(len(options) - 1, -1, -1):
        original_index = search_order[depth]
        option = options[original_index]
        item = option_items[original_index]
        suffix_expected_count[depth] = (
            suffix_expected_count[depth + 1]
            + option.expected_safe_count
        )
        suffix_expected_value[depth] = (
            suffix_expected_value[depth + 1]
            + option.expected_safe_value
        )
        suffix_mean_count[depth] = (
            suffix_mean_count[depth + 1] + item.probability
        )
        suffix_mean_value[depth] = (
            suffix_mean_value[depth + 1]
            + item.probability * item.value
        )
        suffix_lineages[depth] = (
            suffix_lineages[depth + 1] | {option.lineage_id}
        )
        for scenario_index, scenario in enumerate(scenarios):
            suffix_scenario_counts[depth][scenario_index] = (
                suffix_scenario_counts[depth + 1][scenario_index]
                + scenario.option_safe_count[original_index]
            )
            suffix_scenario_values[depth][scenario_index] = (
                suffix_scenario_values[depth + 1][scenario_index]
                + scenario.option_safe_value[original_index]
            )

    common = {
        "existing_obligations": existing_obligations,
        "open_lineages": open_lineages,
        "current_slot": current_slot,
        "config": config,
    }
    tolerance = 1e-10
    best: _ExactSetDriftAudit | None = None
    best_key: tuple[tuple[str, str], ...] | None = None
    explored_nodes = 0
    enumerated_subsets = 0
    resource_feasible_subsets = 0
    admissible_subsets = 0
    bound_pruned_nodes = 0
    feasibility_pruned_nodes = 0
    dominance_pruned_nodes = 0
    certificate_evaluations = 0
    state_frontiers: dict[
        tuple[
            int,
            tuple[int, tuple[tuple[str, int, int, int], ...]],
            tuple[str, ...],
        ],
        list[_CertificateFrontierState],
    ] = {}

    def state_dominates(
        lhs: _CertificateFrontierState,
        rhs: _CertificateFrontierState,
    ) -> bool:
        utility_advantage = (
            utility_weight
            * (lhs.utility_score - rhs.utility_score)
            / value_scale
        )
        if utility_advantage <= tolerance:
            return False
        if lhs.commitment_work > rhs.commitment_work:
            return False
        if (
            lhs.expected_safe_count < rhs.expected_safe_count
            or lhs.expected_safe_value < rhs.expected_safe_value
        ):
            return False
        if any(
            left < right
            for left, right in zip(
                lhs.scenario_counts,
                rhs.scenario_counts,
                strict=True,
            )
        ) or any(
            left < right
            for left, right in zip(
                lhs.scenario_values,
                rhs.scenario_values,
                strict=True,
            )
        ):
            return False
        return _same_certificate_state(lhs, rhs)

    def consider_leaf(
        selected_ordered_indices: tuple[int, ...],
        *,
        expected_safe_count: float,
        expected_safe_value: float,
        selected_mean_count: float,
        selected_mean_value: float,
        scenario_counts: tuple[float, ...],
        scenario_values: tuple[float, ...],
        count_distribution: dict[float, float],
        value_distribution: dict[float, float],
    ) -> None:
        nonlocal best
        nonlocal best_key
        nonlocal enumerated_subsets
        nonlocal resource_feasible_subsets
        nonlocal admissible_subsets
        nonlocal certificate_evaluations

        enumerated_subsets += 1
        selected_original_indices = tuple(
            sorted(search_order[index] for index in selected_ordered_indices)
        )
        selected = tuple(
            options[index] for index in selected_original_indices
        )
        selected_items = tuple(
            option_items[index] for index in selected_original_indices
        )
        if not selection_feasible(selected, **common):
            return
        resource_feasible_subsets += 1
        if (
            minimum_safe_count is not None
            and expected_safe_count + 1e-9 < minimum_safe_count
        ):
            return
        if (
            minimum_safe_value is not None
            and expected_safe_value + 1e-9 < minimum_safe_value
        ):
            return
        violated = tuple(
            scenario_index
            for scenario_index, scenario in enumerate(scenarios)
            if (
                scenario_counts[scenario_index] + 1e-9
                < scenario.required_count
                or scenario_values[scenario_index] + 1e-9
                < scenario.required_value
            )
        )
        if len(violated) > maximum_violations:
            return
        admissible_subsets += 1
        certificate_evaluations += 1
        pending_after = _pending_service_certificate_from_distributions(
            item_count=pending_before.item_count + len(selected_items),
            mean_count=pending_before.mean_count + selected_mean_count,
            mean_value=pending_before.mean_value + selected_mean_value,
            variance_count=(
                pending_before.variance_count
                + sum(
                    item.probability * (1.0 - item.probability)
                    for item in selected_items
                )
            ),
            variance_value=(
                pending_before.variance_value
                + sum(
                    item.value
                    * item.value
                    * item.probability
                    * (1.0 - item.probability)
                    for item in selected_items
                )
            ),
            count_distribution=count_distribution,
            value_distribution=value_distribution,
            reliability=credit_reliability,
        )
        credit_gain_count = max(
            0.0,
            pending_after.backed_count - pending_before.backed_count,
        )
        credit_gain_value = max(
            0.0,
            pending_after.backed_value - pending_before.backed_value,
        )
        (
            drift_reward,
            applied_credit_count,
            applied_credit_value_normalized,
        ) = _nonbankable_quadratic_drift_reward(
            debt_count=debt_count,
            normalized_debt_value=normalized_debt_value,
            credit_gain_count=credit_gain_count,
            normalized_credit_gain_value=(
                credit_gain_value / value_scale
            ),
        )
        normalized_utility = (
            sum(option.score for option in selected) / value_scale
        )
        drift_objective = (
            utility_weight * normalized_utility + drift_reward
        )
        commitment_work = sum(
            option.expected_commitment_work for option in selected
        )
        selected_key = tuple(
            (option.request_id, option.action.value)
            for option in selected
        )
        candidate = _ExactSetDriftAudit(
            selected=selected,
            drift_objective=drift_objective,
            normalized_utility=normalized_utility,
            drift_reward=drift_reward,
            credit_gain_count=credit_gain_count,
            credit_gain_value=credit_gain_value,
            applied_credit_count=applied_credit_count,
            applied_credit_value=(
                applied_credit_value_normalized * value_scale
            ),
            violated_scenarios=violated,
            enumerated_subsets=0,
            resource_feasible_subsets=0,
            admissible_subsets=0,
            solver_mode="CERTIFICATE_STATE_BRANCH_AND_BOUND",
        )
        if best is None:
            best = candidate
            best_key = selected_key
            return
        better = drift_objective > best.drift_objective + tolerance
        tied = abs(drift_objective - best.drift_objective) <= tolerance
        if tied:
            better = (
                normalized_utility
                > best.normalized_utility + tolerance
            )
            utility_tied = (
                abs(normalized_utility - best.normalized_utility)
                <= tolerance
            )
            if utility_tied:
                best_work = sum(
                    option.expected_commitment_work
                    for option in best.selected
                )
                better = commitment_work < best_work - tolerance
                if (
                    abs(commitment_work - best_work) <= tolerance
                    and best_key is not None
                ):
                    better = selected_key < best_key
        if better:
            best = candidate
            best_key = selected_key

    def search(
        depth: int,
        selected_ordered_indices: tuple[int, ...],
        *,
        action_units: int,
        utility_score: float,
        commitment_work: float,
        expected_safe_count: float,
        expected_safe_value: float,
        selected_mean_count: float,
        selected_mean_value: float,
        scenario_counts: tuple[float, ...],
        scenario_values: tuple[float, ...],
        count_distribution: dict[float, float],
        value_distribution: dict[float, float],
    ) -> None:
        nonlocal explored_nodes
        nonlocal bound_pruned_nodes
        nonlocal feasibility_pruned_nodes
        nonlocal dominance_pruned_nodes

        explored_nodes += 1
        selected = tuple(
            ordered_options[index]
            for index in selected_ordered_indices
        )
        if (
            action_units > config.capacities.action_per_slot
            or len(selected) > max_selected
            or not selection_feasible(selected, **common)
        ):
            feasibility_pruned_nodes += 1
            return
        if (
            minimum_safe_count is not None
            and expected_safe_count
            + suffix_expected_count[depth]
            + 1e-9
            < minimum_safe_count
        ) or (
            minimum_safe_value is not None
            and expected_safe_value
            + suffix_expected_value[depth]
            + 1e-9
            < minimum_safe_value
        ):
            feasibility_pruned_nodes += 1
            return
        impossible_scenarios = sum(
            (
                scenario_counts[index]
                + suffix_scenario_counts[depth][index]
                + 1e-9
                < scenario.required_count
            )
            or (
                scenario_values[index]
                + suffix_scenario_values[depth][index]
                + 1e-9
                < scenario.required_value
            )
            for index, scenario in enumerate(scenarios)
        )
        if impossible_scenarios > maximum_violations:
            feasibility_pruned_nodes += 1
            return

        used_lineages = frozenset(
            option.lineage_id for option in selected
        )
        frontier_key = (
            depth,
            _partial_resource_signature(selected),
            tuple(
                sorted(used_lineages & suffix_lineages[depth])
            ),
        )
        state = _CertificateFrontierState(
            utility_score=utility_score,
            commitment_work=commitment_work,
            expected_safe_count=expected_safe_count,
            expected_safe_value=expected_safe_value,
            certificate_mean_count=selected_mean_count,
            certificate_mean_value=selected_mean_value,
            scenario_counts=scenario_counts,
            scenario_values=scenario_values,
            count_distribution=count_distribution,
            value_distribution=value_distribution,
        )
        frontier = state_frontiers.setdefault(frontier_key, [])
        if any(state_dominates(row, state) for row in frontier):
            dominance_pruned_nodes += 1
            return
        state_frontiers[frontier_key] = [
            row for row in frontier if not state_dominates(state, row)
        ] + [state]

        remaining_action_units = (
            config.capacities.action_per_slot - action_units
        )
        utility_upper = utility_score + _fractional_action_utility_upper(
            ordered_options[depth:],
            remaining_action_units=remaining_action_units,
        )
        backed_count_upper = max(
            0.0,
            pending_before.mean_count
            + selected_mean_count
            + suffix_mean_count[depth]
            - pending_before.backed_count,
        )
        backed_value_upper = max(
            0.0,
            pending_before.mean_value
            + selected_mean_value
            + suffix_mean_value[depth]
            - pending_before.backed_value,
        )
        drift_upper, _, _ = _nonbankable_quadratic_drift_reward(
            debt_count=debt_count,
            normalized_debt_value=normalized_debt_value,
            credit_gain_count=backed_count_upper,
            normalized_credit_gain_value=(
                backed_value_upper / value_scale
            ),
        )
        objective_upper = (
            utility_weight * utility_upper / value_scale
            + drift_upper
        )
        if (
            best is not None
            and objective_upper < best.drift_objective - tolerance
        ):
            bound_pruned_nodes += 1
            return

        if depth == len(ordered_options):
            consider_leaf(
                selected_ordered_indices,
                expected_safe_count=expected_safe_count,
                expected_safe_value=expected_safe_value,
                selected_mean_count=selected_mean_count,
                selected_mean_value=selected_mean_value,
                scenario_counts=scenario_counts,
                scenario_values=scenario_values,
                count_distribution=count_distribution,
                value_distribution=value_distribution,
            )
            return

        option = ordered_options[depth]
        item = ordered_items[depth]
        original_index = search_order[depth]
        if (
            len(selected) < max_selected
            and action_units + option.action_units
            <= config.capacities.action_per_slot
        ):
            search(
                depth + 1,
                selected_ordered_indices + (depth,),
                action_units=action_units + option.action_units,
                utility_score=utility_score + option.score,
                commitment_work=(
                    commitment_work + option.expected_commitment_work
                ),
                expected_safe_count=(
                    expected_safe_count + option.expected_safe_count
                ),
                expected_safe_value=(
                    expected_safe_value + option.expected_safe_value
                ),
                selected_mean_count=(
                    selected_mean_count + item.probability
                ),
                selected_mean_value=(
                    selected_mean_value
                    + item.probability * item.value
                ),
                scenario_counts=tuple(
                    scenario_counts[index]
                    + scenarios[index].option_safe_count[original_index]
                    for index in range(scenario_count)
                ),
                scenario_values=tuple(
                    scenario_values[index]
                    + scenarios[index].option_safe_value[original_index]
                    for index in range(scenario_count)
                ),
                count_distribution=_append_sparse_bernoulli(
                    count_distribution,
                    probability=item.probability,
                    increment=1.0,
                ),
                value_distribution=_append_sparse_bernoulli(
                    value_distribution,
                    probability=item.probability,
                    increment=item.value,
                ),
            )
        search(
            depth + 1,
            selected_ordered_indices,
            action_units=action_units,
            utility_score=utility_score,
            commitment_work=commitment_work,
            expected_safe_count=expected_safe_count,
            expected_safe_value=expected_safe_value,
            selected_mean_count=selected_mean_count,
            selected_mean_value=selected_mean_value,
            scenario_counts=scenario_counts,
            scenario_values=scenario_values,
            count_distribution=count_distribution,
            value_distribution=value_distribution,
        )

    search(
        0,
        (),
        action_units=0,
        utility_score=0.0,
        commitment_work=0.0,
        expected_safe_count=0.0,
        expected_safe_value=0.0,
        selected_mean_count=0.0,
        selected_mean_value=0.0,
        scenario_counts=(0.0,) * scenario_count,
        scenario_values=(0.0,) * scenario_count,
        count_distribution=base_count_distribution,
        value_distribution=base_value_distribution,
    )
    if best is None:
        raise RuntimeError(
            "certificate-frontier solver found no admissible set"
        )
    return replace(
        best,
        enumerated_subsets=enumerated_subsets,
        resource_feasible_subsets=resource_feasible_subsets,
        admissible_subsets=admissible_subsets,
        explored_nodes=explored_nodes,
        bound_pruned_nodes=bound_pruned_nodes,
        feasibility_pruned_nodes=feasibility_pruned_nodes,
        dominance_pruned_nodes=dominance_pruned_nodes,
        certificate_evaluations=certificate_evaluations,
    )


def make_adaptive_risk_act_builder(
    *,
    risk_budget: float,
    dual_gain: float,
    state_mode: str = "full",
) -> CandidateBuilder:
    """Create a proportional empirical-risk-price ACT controller.

    The public excess-risk statistic includes observed invalid closures and
    the expected invalid mass of actions whose closures remain unresolved.
    """

    if not 0.0 <= risk_budget < 1.0:
        raise ValueError("risk budget must lie in [0, 1)")
    if dual_gain <= 0.0:
        raise ValueError("dual gain must be positive")
    _adaptive_policy_requests((), state_mode=state_mode)

    def builder(
        requests: tuple[RequestState, ...],
        obligations: tuple[Obligation, ...],
        *,
        slot: int,
        action_used: int,
        config: RuntimeConfig,
    ) -> tuple[CandidateOption, ...]:
        policy_requests = _adaptive_policy_requests(
            requests,
            state_mode=state_mode,
        )
        risk_debt = _adaptive_risk_debt(
            policy_requests,
            risk_budget=risk_budget,
        )
        scoring_config = _risk_scoring_config(
            config,
            invalid_loss_weight=dual_gain * risk_debt,
        )
        return tuple(
            option
            for option in build_candidates(
                policy_requests,
                obligations,
                slot=slot,
                action_used=action_used,
                config=scoring_config,
            )
            if option.action is DecisionAction.ACT
        )

    builder.__name__ = (
        "adaptive_risk_act_builder_"
        f"b{int(round(100 * risk_budget)):03d}_"
        f"k{int(round(100 * dual_gain)):03d}_"
        f"{state_mode}"
    )
    return builder


def make_service_anchored_risk_builder(
    *,
    risk_budget: float,
    dual_gain: float,
    state_mode: str = "full",
) -> CandidateBuilder:
    """Add anticipated unsafe debt without removing intrinsic invalid loss."""

    if not 0.0 <= risk_budget < 1.0:
        raise ValueError("risk budget must lie in [0, 1)")
    if dual_gain < 0.0:
        raise ValueError("dual gain must be nonnegative")
    _adaptive_policy_requests((), state_mode=state_mode)

    def builder(
        requests: tuple[RequestState, ...],
        obligations: tuple[Obligation, ...],
        *,
        slot: int,
        action_used: int,
        config: RuntimeConfig,
    ) -> tuple[CandidateOption, ...]:
        policy_requests = _adaptive_policy_requests(
            requests,
            state_mode=state_mode,
        )
        risk_debt = _adaptive_risk_debt(
            policy_requests,
            risk_budget=risk_budget,
        )
        scoring_config = _risk_scoring_config(
            config,
            invalid_loss_weight=(
                config.controller.invalid_loss_weight
                + dual_gain * risk_debt
            ),
        )
        return tuple(
            option
            for option in build_candidates(
                policy_requests,
                obligations,
                slot=slot,
                action_used=action_used,
                config=scoring_config,
            )
            if option.action is DecisionAction.ACT
        )

    builder.__name__ = (
        "service_anchored_risk_builder_"
        f"b{int(round(100 * risk_budget)):03d}_"
        f"k{int(round(100 * dual_gain)):03d}_"
        f"{state_mode}"
    )
    return builder


class _DualLiabilityController:
    """Stateful ACT/HOLD controller with drift-coupled service debt."""

    def __init__(
        self,
        *,
        service_contract: float,
        risk_budget: float,
        risk_gain: float,
        utility_weight: float,
        value_scale: float,
        feedback_reconciliation: bool,
    ) -> None:
        if not 0.0 <= service_contract <= 1.0:
            raise ValueError("service contract must lie in [0, 1]")
        if not 0.0 <= risk_budget < 1.0:
            raise ValueError("risk budget must lie in [0, 1)")
        if risk_gain <= 0.0 or utility_weight <= 0.0:
            raise ValueError("controller gains must be positive")
        if value_scale <= 0.0:
            raise ValueError("service value scale must be positive")
        self.service_contract = service_contract
        self.risk_budget = risk_budget
        self.risk_gain = risk_gain
        self.utility_weight = utility_weight
        self.value_scale = value_scale
        self.feedback_reconciliation = feedback_reconciliation
        self._last_built_slot = -1
        self._service_count_debt = 0.0
        self._service_value_debt = 0.0
        self._anticipated_unsafe_debt = 0.0
        self._cumulative_target_count = 0.0
        self._cumulative_target_value = 0.0
        self._covered_count = 0.0
        self._covered_value = 0.0

    def _reset(self) -> None:
        self._last_built_slot = -1
        self._service_count_debt = 0.0
        self._service_value_debt = 0.0
        self._anticipated_unsafe_debt = 0.0
        self._cumulative_target_count = 0.0
        self._cumulative_target_value = 0.0
        self._covered_count = 0.0
        self._covered_value = 0.0

    def build(
        self,
        requests: tuple[RequestState, ...],
        obligations: tuple[Obligation, ...],
        *,
        slot: int,
        action_used: int,
        config: RuntimeConfig,
    ) -> tuple[CandidateOption, ...]:
        if slot == 0:
            self._reset()
        if slot != self._last_built_slot + 1:
            raise RuntimeError(
                "dual-liability controller must advance one slot at a time"
            )
        self._last_built_slot = slot

        policy_requests = _adaptive_policy_requests(
            requests,
            state_mode="full",
        )
        self._anticipated_unsafe_debt = _adaptive_risk_debt(
            policy_requests,
            risk_budget=self.risk_budget,
        )
        if self.feedback_reconciliation:
            (
                self._covered_count,
                self._covered_value,
            ) = _anticipated_safe_coverage(policy_requests)
            self._service_count_debt = max(
                0.0,
                self._cumulative_target_count - self._covered_count,
            )
            self._service_value_debt = max(
                0.0,
                (
                    self._cumulative_target_value - self._covered_value
                )
                / self.value_scale,
            )
        scoring_config = _risk_scoring_config(
            config,
            invalid_loss_weight=(
                self.risk_gain * self._anticipated_unsafe_debt
            ),
        )
        by_request = {
            state.spec.request_id: state for state in policy_requests
        }
        options = []
        for option in build_candidates(
            policy_requests,
            obligations,
            slot=slot,
            action_used=action_used,
            config=scoring_config,
        ):
            if option.action is not DecisionAction.ACT:
                continue
            state = by_request[option.request_id]
            newly_visible = state.receiver_visible_slot == slot
            options.append(
                replace(
                    option,
                    ingress_safe_count=(
                        option.expected_safe_count if newly_visible else 0.0
                    ),
                    ingress_safe_value=(
                        option.expected_safe_value if newly_visible else 0.0
                    ),
                )
            )
        return tuple(options)

    def select(
        self,
        options: tuple[CandidateOption, ...],
        *,
        existing_obligations: tuple[Obligation, ...],
        open_lineages: frozenset[str],
        current_slot: int,
        config: RuntimeConfig,
        exact_max_requests: int,
    ) -> SelectionResult:
        del exact_max_requests
        if current_slot != self._last_built_slot:
            raise RuntimeError(
                "dual-liability selection must follow candidate construction"
            )
        start = perf_counter()
        common = {
            "existing_obligations": existing_obligations,
            "open_lineages": open_lineages,
            "current_slot": current_slot,
            "config": config,
        }
        ingress_options = tuple(
            replace(option, score=option.ingress_safe_value)
            for option in options
            if option.ingress_safe_value > 0.0
        )
        if ingress_options:
            anchor = time_indexed_milp_audit(
                ingress_options,
                **common,
            )
            anchor_count = sum(
                option.ingress_safe_count for option in anchor.selected
            )
            anchor_value = sum(
                option.ingress_safe_value for option in anchor.selected
            )
        else:
            anchor_count = 0.0
            anchor_value = 0.0

        target_count = self.service_contract * anchor_count
        target_value = self.service_contract * anchor_value
        if self.feedback_reconciliation:
            next_target_count = (
                self._cumulative_target_count + target_count
            )
            next_target_value = (
                self._cumulative_target_value + target_value
            )
            debt_count_before = max(
                0.0,
                next_target_count - self._covered_count,
            )
            debt_value_before = max(
                0.0,
                (next_target_value - self._covered_value)
                / self.value_scale,
            )
        else:
            next_target_count = self._cumulative_target_count
            next_target_value = self._cumulative_target_value
            debt_count_before = self._service_count_debt + target_count
            debt_value_before = (
                self._service_value_debt
                + target_value / self.value_scale
            )
        controlled_options = tuple(
            replace(
                option,
                score=(
                    self.utility_weight * option.score
                    + debt_count_before * option.expected_safe_count
                    + debt_value_before
                    * option.expected_safe_value
                    / self.value_scale
                ),
            )
            for option in options
        )
        controlled = time_indexed_milp_audit(
            controlled_options,
            **common,
        )
        selected_count = sum(
            option.expected_safe_count for option in controlled.selected
        )
        selected_value = sum(
            option.expected_safe_value for option in controlled.selected
        )
        if self.feedback_reconciliation:
            self._cumulative_target_count = next_target_count
            self._cumulative_target_value = next_target_value
            self._service_count_debt = max(
                0.0,
                next_target_count
                - self._covered_count
                - selected_count,
            )
            self._service_value_debt = max(
                0.0,
                (
                    next_target_value
                    - self._covered_value
                    - selected_value
                )
                / self.value_scale,
            )
        else:
            self._service_count_debt = max(
                0.0,
                debt_count_before - selected_count,
            )
            self._service_value_debt = max(
                0.0,
                debt_value_before - selected_value / self.value_scale,
            )
        if not selection_feasible(
            controlled.selected,
            existing_obligations=existing_obligations,
            open_lineages=open_lineages,
            current_slot=current_slot,
            config=config,
        ):
            raise RuntimeError(
                "dual-liability MILP returned an infeasible selection"
            )

        return SelectionResult(
            selected=controlled.selected,
            objective=controlled.objective,
            lp_upper_bound=controlled.objective,
            lp_surrogate_gap=0.0,
            static_objective=controlled.objective,
            static_gap=0.0,
            solve_seconds=perf_counter() - start,
            lp_status=(
                (
                    "RECONCILED_DUAL_LIABILITY_EXACT: "
                    if self.feedback_reconciliation
                    else "DUAL_LIABILITY_EXACT: "
                )
                + f"rho={self.service_contract:.3f}; "
                f"omega={self.utility_weight:.3f}; "
                f"{controlled.solver_status}"
            ),
            service_anchor_count=anchor_count,
            service_anchor_value=anchor_value,
            selected_expected_safe_count=selected_count,
            selected_expected_safe_value=selected_value,
            service_target_count=target_count,
            service_target_value=target_value,
            service_debt_count_before=debt_count_before,
            service_debt_count_after=self._service_count_debt,
            service_debt_value_before=debt_value_before,
            service_debt_value_after=self._service_value_debt,
            service_value_scale=self.value_scale,
            anticipated_unsafe_debt=self._anticipated_unsafe_debt,
        )


def make_dual_liability_controller_factory(
    *,
    service_contract: float,
    risk_budget: float,
    risk_gain: float,
    utility_weight: float,
    value_scale: float,
    feedback_reconciliation: bool = False,
) -> Callable[[], ControllerHooks]:
    """Create independent controller state for every episode."""

    def factory() -> ControllerHooks:
        controller = _DualLiabilityController(
            service_contract=service_contract,
            risk_budget=risk_budget,
            risk_gain=risk_gain,
            utility_weight=utility_weight,
            value_scale=value_scale,
            feedback_reconciliation=feedback_reconciliation,
        )
        return ControllerHooks(
            candidate_builder=controller.build,
            option_selector=controller.select,
        )

    return factory


class _DeadlineLiabilityGuardController:
    """Apply a service floor only when receiver-visible liability is due."""

    def __init__(
        self,
        *,
        service_contract: float,
        risk_budget: float,
        risk_gain: float,
        value_scale: float,
        verification_delay_penalty: float,
    ) -> None:
        if not 0.0 <= service_contract <= 1.0:
            raise ValueError("service contract must lie in [0, 1]")
        if not 0.0 <= risk_budget < 1.0:
            raise ValueError("risk budget must lie in [0, 1)")
        if risk_gain <= 0.0:
            raise ValueError("risk gain must be positive")
        if value_scale <= 0.0:
            raise ValueError("service value scale must be positive")
        if verification_delay_penalty < 0.0:
            raise ValueError(
                "verification delay penalty must be nonnegative"
            )
        self.service_contract = service_contract
        self.risk_budget = risk_budget
        self.risk_gain = risk_gain
        self.value_scale = value_scale
        self.verification_delay_penalty = verification_delay_penalty
        self._last_built_slot = -1
        self._anticipated_unsafe_debt = 0.0
        self._cumulative_target_count = 0.0
        self._cumulative_target_value = 0.0
        self._covered_count = 0.0
        self._covered_value = 0.0
        self._target_buckets: list[tuple[int, float, float]] = []
        self._latest_act_slot_by_request: dict[str, int] = {}

    def _reset(self) -> None:
        self._last_built_slot = -1
        self._anticipated_unsafe_debt = 0.0
        self._cumulative_target_count = 0.0
        self._cumulative_target_value = 0.0
        self._covered_count = 0.0
        self._covered_value = 0.0
        self._target_buckets = []
        self._latest_act_slot_by_request = {}

    def build(
        self,
        requests: tuple[RequestState, ...],
        obligations: tuple[Obligation, ...],
        *,
        slot: int,
        action_used: int,
        config: RuntimeConfig,
    ) -> tuple[CandidateOption, ...]:
        if slot == 0:
            self._reset()
        if slot != self._last_built_slot + 1:
            raise RuntimeError(
                "deadline-liability guard must advance one slot at a time"
            )
        self._last_built_slot = slot

        policy_requests = _adaptive_policy_requests(
            requests,
            state_mode="full",
        )
        self._latest_act_slot_by_request = {
            state.spec.request_id: state.spec.latest_act_slot
            for state in policy_requests
        }
        (
            self._covered_count,
            self._covered_value,
        ) = _anticipated_safe_coverage(policy_requests)
        self._anticipated_unsafe_debt = _adaptive_risk_debt(
            policy_requests,
            risk_budget=self.risk_budget,
        )
        scoring_config = replace(
            config,
            controller=replace(
                config.controller,
                invalid_loss_weight=(
                    self.risk_gain * self._anticipated_unsafe_debt
                ),
                verification_delay_penalty=(
                    self.verification_delay_penalty
                ),
            ),
        )
        unpriced_config = replace(
            scoring_config,
            controller=replace(
                scoring_config.controller,
                invalid_loss_weight=0.0,
            ),
        )
        unpriced_act_scores = {
            option.request_id: option.score
            for option in build_candidates(
                policy_requests,
                obligations,
                slot=slot,
                action_used=action_used,
                config=unpriced_config,
            )
            if option.action is DecisionAction.ACT
        }
        base = build_candidates(
            policy_requests,
            obligations,
            slot=slot,
            action_used=action_used,
            config=scoring_config,
        )
        recourse_options = _retain_recourse_voi_options(
            base,
            policy_requests,
            obligations,
            slot=slot,
            config=scoring_config,
            require_blocked_act=True,
            unpriced_act_scores=unpriced_act_scores,
        )
        by_request = {
            state.spec.request_id: state for state in policy_requests
        }
        return tuple(
            replace(
                option,
                ingress_safe_count=(
                    option.expected_safe_count
                    if (
                        option.action is DecisionAction.ACT
                        and by_request[
                            option.request_id
                        ].receiver_visible_slot
                        == slot
                    )
                    else 0.0
                ),
                ingress_safe_value=(
                    option.expected_safe_value
                    if (
                        option.action is DecisionAction.ACT
                        and by_request[
                            option.request_id
                        ].receiver_visible_slot
                        == slot
                    )
                    else 0.0
                ),
            )
            for option in recourse_options
        )

    def select(
        self,
        options: tuple[CandidateOption, ...],
        *,
        existing_obligations: tuple[Obligation, ...],
        open_lineages: frozenset[str],
        current_slot: int,
        config: RuntimeConfig,
        exact_max_requests: int,
    ) -> SelectionResult:
        del exact_max_requests
        if current_slot != self._last_built_slot:
            raise RuntimeError(
                "deadline-liability selection must follow construction"
            )
        start = perf_counter()
        common = {
            "existing_obligations": existing_obligations,
            "open_lineages": open_lineages,
            "current_slot": current_slot,
            "config": config,
        }
        ingress_options = tuple(
            replace(option, score=option.ingress_safe_value)
            for option in options
            if (
                option.action is DecisionAction.ACT
                and option.ingress_safe_value > 0.0
            )
        )
        if ingress_options:
            ingress_anchor = time_indexed_milp_audit(
                ingress_options,
                **common,
            )
            anchor_count = sum(
                option.ingress_safe_count
                for option in ingress_anchor.selected
            )
            anchor_value = sum(
                option.ingress_safe_value
                for option in ingress_anchor.selected
            )
            due_slot = (
                min(
                    self._latest_act_slot_by_request[
                        option.request_id
                    ]
                    for option in ingress_anchor.selected
                )
                if ingress_anchor.selected
                else current_slot
            )
        else:
            anchor_count = 0.0
            anchor_value = 0.0
            due_slot = current_slot

        target_count = self.service_contract * anchor_count
        target_value = self.service_contract * anchor_value
        if target_count > 0.0 or target_value > 0.0:
            self._target_buckets.append(
                (due_slot, target_count, target_value)
            )
        self._cumulative_target_count += target_count
        self._cumulative_target_value += target_value

        due_target_count = sum(
            count
            for deadline, count, _ in self._target_buckets
            if deadline <= current_slot
        )
        due_target_value = sum(
            value
            for deadline, _, value in self._target_buckets
            if deadline <= current_slot
        )
        due_debt_count = max(
            0.0,
            due_target_count - self._covered_count,
        )
        due_debt_value = max(
            0.0,
            due_target_value - self._covered_value,
        )
        total_debt_count = max(
            0.0,
            self._cumulative_target_count - self._covered_count,
        )
        total_debt_value = max(
            0.0,
            (
                self._cumulative_target_value - self._covered_value
            )
            / self.value_scale,
        )

        act_options = tuple(
            option
            for option in options
            if option.action is DecisionAction.ACT
        )
        if act_options:
            current_anchor = time_indexed_milp_audit(
                tuple(
                    replace(option, score=option.expected_safe_value)
                    for option in act_options
                ),
                **common,
            )
            current_anchor_count = sum(
                option.expected_safe_count
                for option in current_anchor.selected
            )
            current_anchor_value = sum(
                option.expected_safe_value
                for option in current_anchor.selected
            )
        else:
            current_anchor_count = 0.0
            current_anchor_value = 0.0
        floor_count = min(due_debt_count, current_anchor_count)
        floor_value = min(due_debt_value, current_anchor_value)

        act_result = time_indexed_milp_audit(
            act_options,
            minimum_safe_count=floor_count,
            minimum_safe_value=floor_value,
            allow_nonpositive_options=(
                floor_count > 0.0 or floor_value > 0.0
            ),
            **common,
        )
        act_jobs = _instantiate_option_jobs(
            act_result.selected,
            tag_prefix=f"DLCG_ACT_AT_{current_slot}",
        )
        act_lineages = frozenset(
            option.lineage_id for option in act_result.selected
        )
        verify_options = tuple(
            option
            for option in options
            if (
                option.action is DecisionAction.VERIFY
                and option.score > 0.0
            )
        )
        verify_relaxation = select_options(
            verify_options,
            existing_obligations=existing_obligations + act_jobs,
            open_lineages=open_lineages | act_lineages,
            current_slot=current_slot,
            config=config,
            exact_max_requests=0,
        )
        relaxed_keys = {
            (option.request_id, option.action)
            for option in verify_relaxation.selected
        }
        verify_order = sorted(
            verify_options,
            key=lambda option: (
                (
                    0
                    if (option.request_id, option.action) in relaxed_keys
                    else 1
                ),
                -option.score,
                option.request_id,
            ),
        )
        selected = act_result.selected
        for option in verify_order:
            candidate = selected + (option,)
            if not selection_feasible(
                candidate,
                **common,
            ):
                continue
            if not _joint_recourse_feasible(
                candidate,
                **common,
            ):
                continue
            selected = candidate
        selected = tuple(
            sorted(
                selected,
                key=lambda option: (
                    option.request_id,
                    0 if option.action is DecisionAction.ACT else 1,
                ),
            )
        )
        if not selection_feasible(selected, **common):
            raise RuntimeError(
                "deadline-liability guard returned infeasible selection"
            )

        selected_count = sum(
            option.expected_safe_count for option in selected
        )
        selected_value = sum(
            option.expected_safe_value for option in selected
        )
        debt_count_after = max(
            0.0,
            total_debt_count - selected_count,
        )
        debt_value_after = max(
            0.0,
            total_debt_value - selected_value / self.value_scale,
        )
        objective = sum(option.score for option in selected)
        lp_upper_bound = (
            act_result.objective + verify_relaxation.lp_upper_bound
        )
        if objective > lp_upper_bound + 1e-7:
            raise RuntimeError(
                "deadline-liability objective exceeds staged upper bound"
            )
        return SelectionResult(
            selected=selected,
            objective=objective,
            lp_upper_bound=lp_upper_bound,
            lp_surrogate_gap=max(0.0, lp_upper_bound - objective),
            static_objective=None,
            static_gap=None,
            solve_seconds=perf_counter() - start,
            lp_status=(
                "DEADLINE_LIABILITY_GUARD: "
                f"rho={self.service_contract:.3f}; "
                f"due={due_slot}; "
                f"floor_count={floor_count:.6f}; "
                f"floor_value={floor_value:.6f}; "
                f"ACT={act_result.solver_status}; "
                f"VERIFY={verify_relaxation.lp_status}"
            ),
            service_anchor_count=anchor_count,
            service_anchor_value=anchor_value,
            service_floor_count=floor_count,
            service_floor_value=floor_value,
            selected_expected_safe_count=selected_count,
            selected_expected_safe_value=selected_value,
            service_target_count=target_count,
            service_target_value=target_value,
            service_debt_count_before=total_debt_count,
            service_debt_count_after=debt_count_after,
            service_debt_value_before=total_debt_value,
            service_debt_value_after=debt_value_after,
            service_value_scale=self.value_scale,
            anticipated_unsafe_debt=self._anticipated_unsafe_debt,
        )


def make_deadline_liability_guard_factory(
    *,
    service_contract: float,
    risk_budget: float,
    risk_gain: float,
    value_scale: float,
    verification_delay_penalty: float = 0.0,
) -> Callable[[], ControllerHooks]:
    """Create independent deadline-liability state for each episode."""

    def factory() -> ControllerHooks:
        controller = _DeadlineLiabilityGuardController(
            service_contract=service_contract,
            risk_budget=risk_budget,
            risk_gain=risk_gain,
            value_scale=value_scale,
            verification_delay_penalty=verification_delay_penalty,
        )
        return ControllerHooks(
            candidate_builder=controller.build,
            option_selector=controller.select,
        )

    return factory


@dataclass(frozen=True, slots=True)
class _PublicReferenceAction:
    request_id: str
    predicted_validity: float
    value: float
    due_slot: int


def _scenario_request_key(request_id: str) -> str:
    """Return a seed-, block-, and scenario-label-free request key."""

    _, separator, suffix = request_id.rpartition("-t")
    if not separator:
        return request_id
    slot_text, within_separator, within_text = suffix.partition("-")
    if (
        not within_separator
        or not slot_text.isdigit()
        or not within_text.isdigit()
    ):
        return request_id
    return f"t{slot_text}-{within_text}"


def _public_scenario_uniform(
    request_id: str,
    scenario_index: int,
    scenario_bank_id: str = "CVCC_PUBLIC_SCENARIO_V1",
) -> float:
    if not scenario_bank_id:
        raise ValueError("scenario bank identifier is required")
    payload = (
        f"{scenario_bank_id}|"
        f"{_scenario_request_key(request_id)}|{scenario_index}"
    ).encode("utf-8")
    integer = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return (integer + 0.5) / float(1 << 64)


def _public_scenario_safe(
    request_id: str,
    predicted_validity: float,
    scenario_index: int,
    scenario_bank_id: str = "CVCC_PUBLIC_SCENARIO_V1",
) -> float:
    return float(
        _public_scenario_uniform(
            request_id,
            scenario_index,
            scenario_bank_id,
        )
        <= predicted_validity
    )


def _value_then_count_service_anchor(
    act_options: tuple[CandidateOption, ...],
    *,
    existing_obligations: tuple[Obligation, ...],
    open_lineages: frozenset[str],
    current_slot: int,
    config: RuntimeConfig,
) -> tuple[CandidateOption, ...]:
    """Select a value/count-optimal anchor with a structural lexicographic tie-break."""

    canonical_options = tuple(
        sorted(
            (
                option
                for option in act_options
                if (
                    option.expected_safe_value > 0.0
                    or option.expected_safe_count > 0.0
                )
            ),
            key=lambda option: (
                _scenario_request_key(option.request_id),
                option.action.value,
            ),
        )
    )
    if not canonical_options:
        return ()
    structural_keys = tuple(
        (
            _scenario_request_key(option.request_id),
            option.action.value,
        )
        for option in canonical_options
    )
    if len(set(structural_keys)) != len(structural_keys):
        raise RuntimeError(
            "service-anchor structural keys must uniquely identify options"
        )
    value_options = tuple(
        replace(option, score=option.expected_safe_value)
        for option in canonical_options
    )
    common = {
        "existing_obligations": existing_obligations,
        "open_lineages": open_lineages,
        "current_slot": current_slot,
        "config": config,
        "allow_nonpositive_options": True,
    }
    value_anchor = time_indexed_milp_audit(value_options, **common)
    optimum_value = sum(
        option.expected_safe_value for option in value_anchor.selected
    )
    value_tolerance = 1e-9 * max(1.0, abs(optimum_value))
    count_options = tuple(
        replace(option, score=option.expected_safe_count)
        for option in value_options
    )
    count_anchor = time_indexed_milp_audit(
        count_options,
        minimum_safe_value=max(0.0, optimum_value - value_tolerance),
        **common,
    )
    optimum_count = sum(
        option.expected_safe_count for option in count_anchor.selected
    )
    count_tolerance = 1e-9 * max(1.0, abs(optimum_count))
    selected_value = sum(
        option.expected_safe_value for option in count_anchor.selected
    )
    if selected_value + value_tolerance < optimum_value:
        raise RuntimeError(
            "count tie-break reduced the value-first service optimum"
        )

    feasibility_options = tuple(
        replace(option, score=0.0) for option in canonical_options
    )
    fixed: list[bool | None] = [None] * len(feasibility_options)
    for option_index in range(len(feasibility_options)):
        trial = list(fixed)
        trial[option_index] = True
        try:
            time_indexed_milp_audit(
                feasibility_options,
                minimum_safe_value=max(
                    0.0,
                    optimum_value - value_tolerance,
                ),
                minimum_safe_count=max(
                    0.0,
                    optimum_count - count_tolerance,
                ),
                fixed_option_decisions=tuple(trial),
                record_certificate=False,
                **common,
            )
        except MilpInfeasibleError:
            fixed[option_index] = False
        else:
            fixed[option_index] = True

    lexicographic_anchor = time_indexed_milp_audit(
        feasibility_options,
        minimum_safe_value=max(0.0, optimum_value - value_tolerance),
        minimum_safe_count=max(0.0, optimum_count - count_tolerance),
        fixed_option_decisions=tuple(fixed),
        **common,
    )
    selected_keys = {
        (
            _scenario_request_key(option.request_id),
            option.action.value,
        )
        for option in lexicographic_anchor.selected
    }
    selected = tuple(
        option
        for option, key in zip(
            canonical_options,
            structural_keys,
            strict=True,
        )
        if key in selected_keys
    )
    final_value = sum(option.expected_safe_value for option in selected)
    final_count = sum(option.expected_safe_count for option in selected)
    if (
        final_value + value_tolerance < optimum_value
        or final_count + count_tolerance < optimum_count
    ):
        raise RuntimeError(
            "structural tie-break reduced a prior service-anchor optimum"
        )
    return selected


class _ChanceViabilityCommitmentController:
    """Lexicographic empirical-reliability control under one envelope."""

    def __init__(
        self,
        *,
        service_fraction: float,
        reliability_target: float,
        scenario_count: int,
        scenario_bank_id: str = "CVCC_PUBLIC_SCENARIO_V1",
        risk_budget: float,
        risk_gain: float,
        verification_delay_penalty: float,
        value_scale: float,
        deadline_aware: bool = False,
        minimum_intervention: bool = False,
        skip_unattainable_override: bool = False,
        hard_service_retention: float | None = None,
        controller_tag: str = "CVCC",
        preserve_intrinsic_invalid_loss: bool = False,
        nominal_uses_hard_service_floor: bool = False,
        preserve_nominal_service: bool = False,
        preserve_nominal_invalid_liability: bool = False,
        act_only: bool = False,
        cumulative_service_retention: float | None = None,
        joint_act_verify: bool = False,
        final_commitment_tiebreak: bool = False,
        binary_escrow_floor: bool = False,
        escrow_risk_mode: str = "fixed_alpha_pass_count",
        chance_qualified_service_anchor: bool = False,
        pending_credit_mode: str = "mean",
        credit_reliability: float | None = None,
        exact_action_certificate: bool = False,
        exact_action_max_options: int = 18,
        solvency_price_gain: float = 0.0,
        exact_set_drift_utility_weight: float | None = None,
        exact_set_drift_max_options: int = 18,
        exact_set_drift_nonbankable_quadratic: bool = False,
        exact_set_drift_solver_mode: str = "enumeration",
    ) -> None:
        if not 0.0 <= service_fraction <= 1.0:
            raise ValueError("service fraction must lie in [0, 1]")
        if not 0.0 < reliability_target <= 1.0:
            raise ValueError("reliability target must lie in (0, 1]")
        if scenario_count <= 0:
            raise ValueError("scenario count must be positive")
        if not scenario_bank_id:
            raise ValueError("scenario bank identifier is required")
        if not 0.0 <= risk_budget < 1.0:
            raise ValueError("risk budget must lie in [0, 1)")
        if risk_gain < 0.0:
            raise ValueError("risk gain must be nonnegative")
        if verification_delay_penalty < 0.0:
            raise ValueError(
                "verification delay penalty must be nonnegative"
            )
        if value_scale <= 0.0:
            raise ValueError("service value scale must be positive")
        if not controller_tag:
            raise ValueError("controller tag is required")
        if minimum_intervention and not skip_unattainable_override:
            raise ValueError(
                "minimum intervention requires no futile override"
            )
        if (
            hard_service_retention is not None
            and not 0.0 <= hard_service_retention <= 1.0
        ):
            raise ValueError(
                "hard service retention must lie in [0, 1]"
            )
        if (
            nominal_uses_hard_service_floor
            and hard_service_retention is None
        ):
            raise ValueError(
                "service-anchored nominal control requires a hard floor"
            )
        if (
            preserve_nominal_service
            or preserve_nominal_invalid_liability
        ) and not minimum_intervention:
            raise ValueError(
                "nominal non-regression requires minimum intervention"
            )
        if (
            cumulative_service_retention is not None
            and not 0.0 <= cumulative_service_retention <= 1.0
        ):
            raise ValueError(
                "cumulative service retention must lie in [0, 1]"
            )
        if (
            cumulative_service_retention is not None
            and hard_service_retention is not None
        ):
            raise ValueError(
                "cumulative escrow and fixed hard retention are exclusive"
            )
        if (
            cumulative_service_retention is not None
            and not joint_act_verify
            and escrow_risk_mode
            not in {
                "fixed_alpha_pass_count",
                "direct_floor_pass_count",
                "direct_floor_exact",
            }
        ):
            raise ValueError(
                "cumulative CVaR escrow requires joint ACT/VERIFY control"
            )
        if binary_escrow_floor and cumulative_service_retention is None:
            raise ValueError(
                "binary escrow floor requires cumulative service state"
            )
        if chance_qualified_service_anchor and (
            cumulative_service_retention is None
            or not binary_escrow_floor
            or escrow_risk_mode != "fixed_alpha_pass_count"
        ):
            raise ValueError(
                "chance-qualified anchor requires binary fixed-risk "
                "cumulative service state"
            )
        if pending_credit_mode not in {
            "mean",
            "exact_lower_quantile",
        }:
            raise ValueError("unknown pending service credit mode")
        if (
            pending_credit_mode != "mean"
            and cumulative_service_retention is None
        ):
            raise ValueError(
                "confidence-backed credit requires cumulative service state"
            )
        if credit_reliability is not None and not (
            0.0 < credit_reliability <= 1.0
        ):
            raise ValueError(
                "credit reliability must lie in (0, 1]"
            )
        if exact_action_max_options <= 0:
            raise ValueError(
                "exact action certificate option bound must be positive"
            )
        if exact_action_certificate and (
            cumulative_service_retention is None
            or pending_credit_mode != "exact_lower_quantile"
            or joint_act_verify
            or binary_escrow_floor
            or escrow_risk_mode != "direct_floor_exact"
        ):
            raise ValueError(
                "exact action certificate requires smooth act-first "
                "exact-credit escrow with direct action floors"
            )
        if (
            escrow_risk_mode == "direct_floor_exact"
            and not exact_action_certificate
        ):
            raise ValueError(
                "direct exact floors require the exact action certificate"
            )
        if solvency_price_gain < 0.0:
            raise ValueError("solvency price gain must be nonnegative")
        if (
            solvency_price_gain > 0.0
            and cumulative_service_retention is None
        ):
            raise ValueError(
                "solvency pricing requires cumulative service state"
            )
        if exact_set_drift_utility_weight is not None and (
            not isfinite(exact_set_drift_utility_weight)
            or exact_set_drift_utility_weight <= 0.0
        ):
            raise ValueError(
                "exact set-drift utility weight must be finite and positive"
            )
        if exact_set_drift_max_options <= 0:
            raise ValueError("exact set-drift option bound must be positive")
        if exact_set_drift_solver_mode not in {
            "enumeration",
            "certificate_frontier",
        }:
            raise ValueError("unknown exact set-drift solver mode")
        if (
            exact_set_drift_solver_mode != "enumeration"
            and exact_set_drift_utility_weight is None
        ):
            raise ValueError(
                "certificate-frontier search requires set-drift control"
            )
        if (
            exact_set_drift_solver_mode == "certificate_frontier"
            and not exact_set_drift_nonbankable_quadratic
        ):
            raise ValueError(
                "certificate-frontier search requires capped quadratic credit"
            )
        if (
            exact_set_drift_nonbankable_quadratic
            and exact_set_drift_utility_weight is None
        ):
            raise ValueError(
                "non-bankable quadratic drift requires exact set-drift control"
            )
        if exact_set_drift_utility_weight is not None and (
            cumulative_service_retention is None
            or pending_credit_mode != "exact_lower_quantile"
            or joint_act_verify
            or binary_escrow_floor
            or escrow_risk_mode != "fixed_alpha_pass_count"
            or solvency_price_gain > 0.0
        ):
            raise ValueError(
                "exact set-drift control requires smooth act-first "
                "exact-credit escrow without linear pricing"
            )
        if escrow_risk_mode not in {
            "fixed_alpha_pass_count",
            "direct_floor_pass_count",
            "direct_floor_exact",
            "dynamic_floor_cvar",
            "postclosure_debt_cvar",
            "postclosure_anchor_qualified_cvar",
        }:
            raise ValueError("unknown escrow risk mode")
        if (
            escrow_risk_mode != "fixed_alpha_pass_count"
            and cumulative_service_retention is None
        ):
            raise ValueError(
                "dynamic escrow risk requires cumulative service state"
            )
        self.service_fraction = service_fraction
        self.reliability_target = reliability_target
        self.scenario_count = scenario_count
        self.scenario_bank_id = scenario_bank_id
        self.risk_budget = risk_budget
        self.risk_gain = risk_gain
        self.verification_delay_penalty = verification_delay_penalty
        self.value_scale = value_scale
        self.deadline_aware = deadline_aware
        self.minimum_intervention = minimum_intervention
        self.skip_unattainable_override = skip_unattainable_override
        self.hard_service_retention = hard_service_retention
        self.controller_tag = controller_tag
        self.preserve_intrinsic_invalid_loss = (
            preserve_intrinsic_invalid_loss
        )
        self.nominal_uses_hard_service_floor = (
            nominal_uses_hard_service_floor
        )
        self.preserve_nominal_service = preserve_nominal_service
        self.preserve_nominal_invalid_liability = (
            preserve_nominal_invalid_liability
        )
        self.act_only = act_only
        self.cumulative_service_retention = (
            cumulative_service_retention
        )
        self.joint_act_verify = joint_act_verify
        self.final_commitment_tiebreak = final_commitment_tiebreak
        self.binary_escrow_floor = binary_escrow_floor
        self.escrow_risk_mode = escrow_risk_mode
        self.chance_qualified_service_anchor = (
            chance_qualified_service_anchor
        )
        self.pending_credit_mode = pending_credit_mode
        self.credit_reliability = (
            reliability_target
            if credit_reliability is None
            else credit_reliability
        )
        self.exact_action_certificate = exact_action_certificate
        self.exact_action_max_options = exact_action_max_options
        self.solvency_price_gain = solvency_price_gain
        self.exact_set_drift_utility_weight = (
            exact_set_drift_utility_weight
        )
        self.exact_set_drift_max_options = exact_set_drift_max_options
        self.exact_set_drift_nonbankable_quadratic = (
            exact_set_drift_nonbankable_quadratic
        )
        self.exact_set_drift_solver_mode = exact_set_drift_solver_mode
        self._last_built_slot = -1
        self._anticipated_unsafe_debt = 0.0
        self._requests: tuple[RequestState, ...] = ()
        self._reference_actions: dict[str, _PublicReferenceAction] = {}
        self._escrow_pending_credits: dict[
            str, tuple[float, float]
        ] = {}
        self._negative_correction_count = 0.0
        self._negative_correction_value = 0.0

    def _reset(self) -> None:
        self._last_built_slot = -1
        self._anticipated_unsafe_debt = 0.0
        self._requests = ()
        self._reference_actions = {}
        self._escrow_pending_credits = {}
        self._negative_correction_count = 0.0
        self._negative_correction_value = 0.0

    def build(
        self,
        requests: tuple[RequestState, ...],
        obligations: tuple[Obligation, ...],
        *,
        slot: int,
        action_used: int,
        config: RuntimeConfig,
    ) -> tuple[CandidateOption, ...]:
        if slot == 0:
            self._reset()
        if slot != self._last_built_slot + 1:
            raise RuntimeError(
                "chance-viability controller must advance one slot at a time"
            )
        self._last_built_slot = slot
        self._requests = _adaptive_policy_requests(
            requests,
            state_mode="full",
        )
        self._negative_correction_count = 0.0
        self._negative_correction_value = 0.0
        if self.cumulative_service_retention is not None:
            by_request = {
                state.spec.request_id: state for state in self._requests
            }
            for request_id, credit in tuple(
                self._escrow_pending_credits.items()
            ):
                state = by_request.get(request_id)
                if state is None or state.closure_valid is None:
                    continue
                if state.closure_valid is False:
                    self._negative_correction_count += credit[0]
                    self._negative_correction_value += credit[1]
                del self._escrow_pending_credits[request_id]
        self._anticipated_unsafe_debt = _adaptive_risk_debt(
            self._requests,
            risk_budget=self.risk_budget,
        )
        scoring_config = replace(
            config,
            controller=replace(
                config.controller,
                invalid_loss_weight=(
                    (
                        config.controller.invalid_loss_weight
                        if self.preserve_intrinsic_invalid_loss
                        else 0.0
                    )
                    + self.risk_gain * self._anticipated_unsafe_debt
                ),
                verification_delay_penalty=(
                    self.verification_delay_penalty
                ),
            ),
        )
        unpriced_config = replace(
            scoring_config,
            controller=replace(
                scoring_config.controller,
                invalid_loss_weight=0.0,
            ),
        )
        unpriced_act_scores = {
            option.request_id: option.score
            for option in build_candidates(
                self._requests,
                obligations,
                slot=slot,
                action_used=action_used,
                config=unpriced_config,
            )
            if option.action is DecisionAction.ACT
        }
        base = build_candidates(
            self._requests,
            obligations,
            slot=slot,
            action_used=action_used,
            config=scoring_config,
        )
        if self.act_only:
            recourse_options = tuple(
                option
                for option in base
                if option.action is DecisionAction.ACT
            )
        else:
            recourse_options = _retain_recourse_voi_options(
                base,
                self._requests,
                obligations,
                slot=slot,
                config=scoring_config,
                require_blocked_act=True,
                unpriced_act_scores=unpriced_act_scores,
            )
        by_request = {
            state.spec.request_id: state for state in self._requests
        }
        return tuple(
            replace(
                option,
                ingress_safe_count=(
                    option.expected_safe_count
                    if (
                        option.action is DecisionAction.ACT
                        and by_request[
                            option.request_id
                        ].receiver_visible_slot
                        == slot
                    )
                    else 0.0
                ),
                ingress_safe_value=(
                    option.expected_safe_value
                    if (
                        option.action is DecisionAction.ACT
                        and by_request[
                            option.request_id
                        ].receiver_visible_slot
                        == slot
                    )
                    else 0.0
                ),
            )
            for option in recourse_options
        )

    def _past_policy_safe(
        self,
        state: RequestState,
        scenario_index: int,
    ) -> float:
        if state.acted_slot is None:
            return 0.0
        if state.closure_valid is True:
            return 1.0
        if state.closure_valid is False:
            return 0.0
        probability = (
            state.acted_predicted_validity
            if state.acted_predicted_validity is not None
            else state.belief_valid(state.acted_slot)
        )
        return _public_scenario_safe(
            state.spec.request_id,
            probability,
            scenario_index,
            self.scenario_bank_id,
        )

    def _scenario_floors(
        self,
        act_options: tuple[CandidateOption, ...],
        *,
        due_through_slot: int | None = None,
    ) -> tuple[ScenarioServiceFloor, ...]:
        acted = tuple(
            state for state in self._requests if state.acted_slot is not None
        )
        references = tuple(
            row
            for row in self._reference_actions.values()
            if (
                due_through_slot is None
                or row.due_slot <= due_through_slot
            )
        )
        request_values = {
            state.spec.request_id: state.spec.value for state in self._requests
        }
        rows = []
        for scenario_index in range(self.scenario_count):
            reference_count = sum(
                _public_scenario_safe(
                    row.request_id,
                    row.predicted_validity,
                    scenario_index,
                    self.scenario_bank_id,
                )
                for row in references
            )
            reference_value = sum(
                row.value
                * _public_scenario_safe(
                    row.request_id,
                    row.predicted_validity,
                    scenario_index,
                    self.scenario_bank_id,
                )
                for row in references
            )
            past_count = sum(
                self._past_policy_safe(state, scenario_index)
                for state in acted
            )
            past_value = sum(
                state.spec.value
                * self._past_policy_safe(state, scenario_index)
                for state in acted
            )
            option_count = tuple(
                (
                    _public_scenario_safe(
                        option.request_id,
                        option.predicted_validity,
                        scenario_index,
                        self.scenario_bank_id,
                    )
                    if option.action is DecisionAction.ACT
                    else 0.0
                )
                for option in act_options
            )
            option_value = tuple(
                by_count * request_values[option.request_id]
                for option, by_count in zip(
                    act_options,
                    option_count,
                    strict=True,
                )
            )
            rows.append(
                ScenarioServiceFloor(
                    option_safe_count=option_count,
                    option_safe_value=option_value,
                    required_count=max(
                        0.0,
                        self.service_fraction * reference_count
                        - past_count,
                    ),
                    required_value=max(
                        0.0,
                        self.service_fraction * reference_value
                        - past_value,
                    ),
                )
            )
        return tuple(rows)

    def _dynamic_escrow_scenario_floors(
        self,
        options: tuple[CandidateOption, ...],
        *,
        required_count: float,
        required_value: float,
    ) -> tuple[ScenarioServiceFloor, ...]:
        """Measure current-slot insolvency against the applied escrow floor."""

        request_values = {
            state.spec.request_id: state.spec.value
            for state in self._requests
        }
        rows = []
        for scenario_index in range(self.scenario_count):
            option_count = tuple(
                (
                    _public_scenario_safe(
                        option.request_id,
                        option.predicted_validity,
                        scenario_index,
                        self.scenario_bank_id,
                    )
                    if option.action is DecisionAction.ACT
                    else 0.0
                )
                for option in options
            )
            option_value = tuple(
                safe_count * request_values[option.request_id]
                for option, safe_count in zip(
                    options,
                    option_count,
                    strict=True,
                )
            )
            rows.append(
                ScenarioServiceFloor(
                    option_safe_count=option_count,
                    option_safe_value=option_value,
                    required_count=required_count,
                    required_value=required_value,
                )
            )
        return tuple(rows)

    def _postclosure_debt_scenario_floors(
        self,
        options: tuple[CandidateOption, ...],
        *,
        reference_count: float,
        reference_value: float,
        realized_count: float,
        realized_value: float,
    ) -> tuple[ScenarioServiceFloor, ...]:
        """Evaluate identity-bound debt after current commitments resolve."""

        if self.cumulative_service_retention is None:
            raise RuntimeError(
                "post-closure debt requires cumulative retention"
            )
        request_values = {
            state.spec.request_id: state.spec.value
            for state in self._requests
        }
        unresolved = tuple(
            state
            for state in self._requests
            if state.acted_slot is not None
            and state.closure_valid is None
        )
        target_count = (
            self.cumulative_service_retention * reference_count
        )
        target_value = (
            self.cumulative_service_retention * reference_value
        )
        rows = []
        for scenario_index in range(self.scenario_count):
            pending_count = sum(
                self._past_policy_safe(state, scenario_index)
                for state in unresolved
            )
            pending_value = sum(
                state.spec.value
                * self._past_policy_safe(state, scenario_index)
                for state in unresolved
            )
            option_count = tuple(
                (
                    _public_scenario_safe(
                        option.request_id,
                        option.predicted_validity,
                        scenario_index,
                        self.scenario_bank_id,
                    )
                    if option.action is DecisionAction.ACT
                    else 0.0
                )
                for option in options
            )
            option_value = tuple(
                safe_count * request_values[option.request_id]
                for option, safe_count in zip(
                    options,
                    option_count,
                    strict=True,
                )
            )
            rows.append(
                ScenarioServiceFloor(
                    option_safe_count=option_count,
                    option_safe_value=option_value,
                    required_count=max(
                        0.0,
                        target_count - realized_count - pending_count,
                    ),
                    required_value=max(
                        0.0,
                        target_value - realized_value - pending_value,
                    ),
                )
            )
        return tuple(rows)

    def select(
        self,
        options: tuple[CandidateOption, ...],
        *,
        existing_obligations: tuple[Obligation, ...],
        open_lineages: frozenset[str],
        current_slot: int,
        config: RuntimeConfig,
        exact_max_requests: int,
    ) -> SelectionResult:
        del exact_max_requests
        if current_slot != self._last_built_slot:
            raise RuntimeError(
                "chance-viability selection must follow construction"
            )
        start = perf_counter()
        common = {
            "existing_obligations": existing_obligations,
            "open_lineages": open_lineages,
            "current_slot": current_slot,
            "config": config,
        }
        request_states = {
            state.spec.request_id: state for state in self._requests
        }
        if self.exact_set_drift_utility_weight is not None:
            options = _represent_cdbb_options(
                options,
                request_states=request_states,
                maximum_option_count=self.exact_set_drift_max_options,
            )
        reference_count_before = sum(
            row.predicted_validity
            for row in self._reference_actions.values()
        )
        reference_value_before = sum(
            row.predicted_validity * row.value
            for row in self._reference_actions.values()
        )
        (
            realized_safe_count,
            realized_safe_value,
            pending_mean_count,
            pending_mean_value,
        ) = _service_coverage_components(self._requests)
        pending_items = _pending_service_items(self._requests)
        pending_variance_count = sum(
            item.probability * (1.0 - item.probability)
            for item in pending_items
        )
        pending_variance_value = sum(
            item.value * item.value
            * item.probability
            * (1.0 - item.probability)
            for item in pending_items
        )
        pending_certificate_before: _PendingServiceCertificate | None = None
        if self.pending_credit_mode == "exact_lower_quantile":
            pending_certificate_before = (
                _exact_pending_service_certificate(
                    pending_items,
                    reliability=self.credit_reliability,
                )
            )
            pending_credit_count = (
                pending_certificate_before.backed_count
            )
            pending_credit_value = (
                pending_certificate_before.backed_value
            )
        else:
            pending_credit_count = pending_mean_count
            pending_credit_value = pending_mean_value
        headroom_count_before: float | None = None
        headroom_value_before: float | None = None
        if self.cumulative_service_retention is not None:
            headroom_count_before = _certified_service_headroom(
                realized=realized_safe_count,
                pending=pending_credit_count,
                reference=reference_count_before,
                retention=self.cumulative_service_retention,
            )
            headroom_value_before = _certified_service_headroom(
                realized=realized_safe_value,
                pending=pending_credit_value,
                reference=reference_value_before,
                retention=self.cumulative_service_retention,
            )
        ingress_options = tuple(
            option
            for option in options
            if (
                option.action is DecisionAction.ACT
                and option.ingress_safe_value > 0.0
            )
        )
        if ingress_options:
            if any(
                abs(
                    option.ingress_safe_count
                    - option.expected_safe_count
                )
                > 1e-12
                or abs(
                    option.ingress_safe_value
                    - option.expected_safe_value
                )
                > 1e-12
                for option in ingress_options
            ):
                raise RuntimeError(
                    "ingress anchor contains a non-ingress ACT option"
                )
            request_values = {
                state.spec.request_id: state.spec.value
                for state in self._requests
            }
            anchor_selected = _value_then_count_service_anchor(
                ingress_options,
                existing_obligations=existing_obligations,
                open_lineages=open_lineages,
                current_slot=current_slot,
                config=config,
            )
            for option in anchor_selected:
                if option.request_id in self._reference_actions:
                    raise RuntimeError(
                        "reference action admitted more than once"
                    )
                self._reference_actions[option.request_id] = (
                    _PublicReferenceAction(
                        request_id=option.request_id,
                        predicted_validity=option.predicted_validity,
                        value=request_values[option.request_id],
                        due_slot=request_states[
                            option.request_id
                        ].spec.latest_act_slot,
                    )
                )
            anchor_count = sum(
                option.ingress_safe_count for option in anchor_selected
            )
            anchor_value = sum(
                option.ingress_safe_value for option in anchor_selected
            )
        else:
            anchor_count = 0.0
            anchor_value = 0.0

        act_options = tuple(
            option
            for option in options
            if option.action is DecisionAction.ACT
        )
        hard_anchor_count = 0.0
        hard_anchor_value = 0.0
        chance_service_anchor = None
        hard_floor_count: float | None = None
        hard_floor_value: float | None = None
        requested_floor_count: float | None = None
        requested_floor_value: float | None = None
        if (
            self.hard_service_retention is not None
            or self.cumulative_service_retention is not None
        ):
            if (
                act_options
                and not self.chance_qualified_service_anchor
                and not self.exact_action_certificate
            ):
                hard_anchor_selected = _value_then_count_service_anchor(
                    act_options,
                    existing_obligations=existing_obligations,
                    open_lineages=open_lineages,
                    current_slot=current_slot,
                    config=config,
                )
                hard_anchor_count = sum(
                    option.expected_safe_count
                    for option in hard_anchor_selected
                )
                hard_anchor_value = sum(
                    option.expected_safe_value
                    for option in hard_anchor_selected
                )
            if self.hard_service_retention is not None:
                requested_floor_count = (
                    self.hard_service_retention * hard_anchor_count
                )
                requested_floor_value = (
                    self.hard_service_retention * hard_anchor_value
                )
                hard_floor_count = requested_floor_count
                hard_floor_value = requested_floor_value
            else:
                if (
                    self.cumulative_service_retention is None
                    or headroom_count_before is None
                    or headroom_value_before is None
                ):
                    raise RuntimeError(
                        "cumulative escrow state is incomplete"
                    )
                requested_floor_count = max(
                    0.0,
                    self.cumulative_service_retention * anchor_count
                    - headroom_count_before,
                )
                requested_floor_value = max(
                    0.0,
                    self.cumulative_service_retention * anchor_value
                    - headroom_value_before,
                )
                if self.binary_escrow_floor and (
                    requested_floor_count > 1e-12
                    or requested_floor_value > 1e-12
                ):
                    hard_floor_count = (
                        self.cumulative_service_retention
                        * hard_anchor_count
                    )
                    hard_floor_value = (
                        self.cumulative_service_retention
                        * hard_anchor_value
                    )
                elif self.binary_escrow_floor:
                    hard_floor_count = 0.0
                    hard_floor_value = 0.0
                else:
                    hard_floor_count = min(
                        requested_floor_count,
                        hard_anchor_count,
                    )
                    hard_floor_value = min(
                        requested_floor_value,
                        hard_anchor_value,
                    )
        reference_expected_count = sum(
            row.predicted_validity
            for row in self._reference_actions.values()
        )
        reference_expected_value = sum(
            row.predicted_validity * row.value
            for row in self._reference_actions.values()
        )
        solvency_deficit_count = 0.0
        solvency_deficit_value = 0.0
        if (
            self.solvency_price_gain > 0.0
            or self.exact_set_drift_utility_weight is not None
        ):
            if (
                requested_floor_count is None
                or requested_floor_value is None
            ):
                raise RuntimeError(
                    "solvency pricing requires a current service deficit"
                )
            solvency_deficit_count = requested_floor_count
            solvency_deficit_value = (
                requested_floor_value / self.value_scale
            )

        def solvency_bonus(option: CandidateOption) -> float:
            return _solvency_service_bonus(
                option,
                gain=self.solvency_price_gain,
                count_deficit=solvency_deficit_count,
                normalized_value_deficit=solvency_deficit_value,
                value_scale=self.value_scale,
            )

        priced_options = tuple(
            replace(option, score=option.score + solvency_bonus(option))
            for option in options
        )
        priced_act_options = tuple(
            option
            for option in priced_options
            if option.action is DecisionAction.ACT
        )
        due_through_slot = (
            current_slot if self.deadline_aware else None
        )
        optimization_options = (
            priced_options if self.joint_act_verify else priced_act_options
        )
        exact_action_audit: _ExactActionServiceAudit | None = None
        if self.exact_action_certificate:
            if (
                requested_floor_count is None
                or requested_floor_value is None
            ):
                raise RuntimeError(
                    "exact action certificate lacks a requested floor"
                )
            exact_action_audit = _exact_action_service_select(
                optimization_options,
                requests=self._requests,
                reliability=self.reliability_target,
                requested_floor_count=requested_floor_count,
                requested_floor_value=requested_floor_value,
                existing_obligations=existing_obligations,
                open_lineages=open_lineages,
                current_slot=current_slot,
                config=config,
                maximum_option_count=self.exact_action_max_options,
            )
            hard_anchor_count = (
                exact_action_audit.service_anchor_count
            )
            hard_anchor_value = (
                exact_action_audit.service_anchor_value
            )
            hard_floor_count = exact_action_audit.applied_floor_count
            hard_floor_value = exact_action_audit.applied_floor_value
        postclosure_end_slot: int | None = None
        postclosure_pending_count: int | None = None
        postclosure_target_count: float | None = None
        postclosure_target_value: float | None = None
        if self.escrow_risk_mode in {
            "postclosure_debt_cvar",
            "postclosure_anchor_qualified_cvar",
        }:
            unresolved = tuple(
                state
                for state in self._requests
                if state.acted_slot is not None
                and state.closure_valid is None
            )
            represented_request_ids = {
                state.spec.request_id for state in unresolved
            } | {
                option.request_id
                for option in optimization_options
                if option.action is DecisionAction.ACT
            }
            postclosure_end_slot = max(
                (
                    request_states[request_id].spec.closure_deadline
                    for request_id in represented_request_ids
                ),
                default=current_slot,
            )
            postclosure_pending_count = len(unresolved)
            postclosure_target_count = (
                self.cumulative_service_retention
                * reference_expected_count
            )
            postclosure_target_value = (
                self.cumulative_service_retention
                * reference_expected_value
            )
        if self.escrow_risk_mode in {
            "direct_floor_pass_count",
            "direct_floor_exact",
            "dynamic_floor_cvar",
        }:
            if hard_floor_count is None or hard_floor_value is None:
                raise RuntimeError(
                    "direct escrow risk requires an applied floor"
                )
            scenarios = self._dynamic_escrow_scenario_floors(
                optimization_options,
                required_count=hard_floor_count,
                required_value=hard_floor_value,
            )
        elif self.escrow_risk_mode in {
            "postclosure_debt_cvar",
            "postclosure_anchor_qualified_cvar",
        }:
            scenarios = self._postclosure_debt_scenario_floors(
                optimization_options,
                reference_count=reference_expected_count,
                reference_value=reference_expected_value,
                realized_count=realized_safe_count,
                realized_value=realized_safe_value,
            )
        else:
            scenarios = self._scenario_floors(
                optimization_options,
                due_through_slot=due_through_slot,
            )
        required_passes = ceil(
            self.reliability_target * self.scenario_count
        )
        if self.chance_qualified_service_anchor:
            if (
                self.cumulative_service_retention is None
                or headroom_count_before is None
                or headroom_value_before is None
            ):
                raise RuntimeError(
                    "chance-qualified cumulative anchor state is incomplete"
                )
            qualified_anchor_options = tuple(
                replace(
                    option,
                    score=(
                        option.expected_safe_value
                        if option.action is DecisionAction.ACT
                        else 0.0
                    ),
                )
                for option in optimization_options
            )
            chance_service_anchor = time_indexed_chance_milp_audit(
                qualified_anchor_options,
                scenarios=scenarios,
                required_passes=required_passes,
                include_recourse_witness=self.joint_act_verify,
                final_commitment_tiebreak=True,
                **common,
            )
            hard_anchor_count = sum(
                option.expected_safe_count
                for option in chance_service_anchor.selected
                if option.action is DecisionAction.ACT
            )
            hard_anchor_value = sum(
                option.expected_safe_value
                for option in chance_service_anchor.selected
                if option.action is DecisionAction.ACT
            )
            requested_floor_count = max(
                0.0,
                self.cumulative_service_retention * anchor_count
                - headroom_count_before,
            )
            requested_floor_value = max(
                0.0,
                self.cumulative_service_retention * anchor_value
                - headroom_value_before,
            )
            debt_triggered = (
                requested_floor_count > 1e-12
                or requested_floor_value > 1e-12
            )
            if self.binary_escrow_floor and debt_triggered:
                hard_floor_count = (
                    self.cumulative_service_retention
                    * hard_anchor_count
                )
                hard_floor_value = (
                    self.cumulative_service_retention
                    * hard_anchor_value
                )
            elif self.binary_escrow_floor:
                hard_floor_count = 0.0
                hard_floor_value = 0.0
            else:
                hard_floor_count = min(
                    requested_floor_count,
                    hard_anchor_count,
                )
                hard_floor_value = min(
                    requested_floor_value,
                    hard_anchor_value,
                )
        if self.nominal_uses_hard_service_floor:
            unconstrained = time_indexed_milp_audit(
                priced_act_options,
                minimum_safe_count=hard_floor_count,
                minimum_safe_value=hard_floor_value,
                allow_nonpositive_options=True,
                **common,
            )
        else:
            unconstrained = time_indexed_milp_audit(
                priced_act_options,
                **common,
            )
        nominal_requests = frozenset(
            option.request_id for option in unconstrained.selected
        )
        nominal_expected_count = sum(
            option.expected_safe_count for option in unconstrained.selected
        )
        nominal_expected_value = sum(
            option.expected_safe_value for option in unconstrained.selected
        )
        invalid_liability_coefficients = tuple(
            (
                (1.0 - option.predicted_validity)
                * request_states[option.request_id].spec.invalid_loss
                if option.action is DecisionAction.ACT
                else 0.0
            )
            for option in optimization_options
        )
        nominal_invalid_liability = sum(
            (1.0 - option.predicted_validity)
            * request_states[option.request_id].spec.invalid_loss
            for option in unconstrained.selected
        )
        cvar_modes = {
            "dynamic_floor_cvar",
            "postclosure_debt_cvar",
            "postclosure_anchor_qualified_cvar",
        }
        cvar_confidence = (
            self.reliability_target
            if self.escrow_risk_mode in cvar_modes
            else None
        )
        cvar_count_scale = (
            max(1.0, hard_anchor_count)
            if self.escrow_risk_mode == "dynamic_floor_cvar"
            else max(
                1.0,
                self.cumulative_service_retention
                * reference_expected_count,
            )
            if self.escrow_risk_mode
            in {
                "postclosure_debt_cvar",
                "postclosure_anchor_qualified_cvar",
            }
            else None
        )
        cvar_value_scale = (
            max(self.value_scale, hard_anchor_value)
            if self.escrow_risk_mode == "dynamic_floor_cvar"
            else max(
                self.value_scale,
                self.cumulative_service_retention
                * reference_expected_value,
            )
            if self.escrow_risk_mode
            in {
                "postclosure_debt_cvar",
                "postclosure_anchor_qualified_cvar",
            }
            else None
        )

        def solve_projection(
            *,
            minimum_count: float | None,
            minimum_value: float | None,
            external_cvar_cap: float | None = None,
        ):
            return time_indexed_chance_milp_audit(
                optimization_options,
                scenarios=scenarios,
                required_passes=required_passes,
                minimum_safe_count=minimum_count,
                minimum_safe_value=minimum_value,
                allow_nonpositive_options=True,
                nominal_selected_requests=(
                    nominal_requests
                    if self.minimum_intervention
                    else None
                ),
                invalid_liability_coefficients=(
                    invalid_liability_coefficients
                    if self.preserve_nominal_invalid_liability
                    else None
                ),
                maximum_invalid_liability=(
                    nominal_invalid_liability
                    if self.preserve_nominal_invalid_liability
                    else None
                ),
                include_recourse_witness=self.joint_act_verify,
                final_commitment_tiebreak=(
                    self.final_commitment_tiebreak
                ),
                escrow_cvar_confidence=cvar_confidence,
                escrow_shortfall_count_scale=cvar_count_scale,
                escrow_shortfall_value_scale=cvar_value_scale,
                escrow_cvar_external_cap=external_cvar_cap,
                **common,
            )

        anchor_projection = None
        anchor_floor_count: float | None = None
        anchor_floor_value: float | None = None
        external_cvar_cap: float | None = None
        if (
            self.escrow_risk_mode
            == "postclosure_anchor_qualified_cvar"
        ):
            if (
                self.cumulative_service_retention is None
                or requested_floor_count is None
                or requested_floor_value is None
            ):
                raise RuntimeError(
                    "anchor-qualified escrow state is incomplete"
                )
            debt_triggered = (
                requested_floor_count > 1e-12
                or requested_floor_value > 1e-12
            )
            anchor_floor_count = (
                max(
                    hard_floor_count or 0.0,
                    self.cumulative_service_retention
                    * hard_anchor_count,
                )
                if debt_triggered
                else 0.0
            )
            anchor_floor_value = (
                max(
                    hard_floor_value or 0.0,
                    self.cumulative_service_retention
                    * hard_anchor_value,
                )
                if debt_triggered
                else 0.0
            )
            anchor_projection = solve_projection(
                minimum_count=anchor_floor_count,
                minimum_value=anchor_floor_value,
            )
            if anchor_projection.escrow_cvar_selected is None:
                raise RuntimeError(
                    "anchor projection lacks a CVaR certificate"
                )
            cap_tolerance = 1e-7 * max(
                1.0,
                abs(anchor_projection.escrow_cvar_selected),
            )
            external_cvar_cap = (
                anchor_projection.escrow_cvar_selected
                + cap_tolerance
            )

        if exact_action_audit is not None:
            selected_indices = {
                index
                for index, option in enumerate(optimization_options)
                if option in exact_action_audit.selected
            }
            diagnostic_violations = tuple(
                scenario_index
                for scenario_index, scenario in enumerate(scenarios)
                if (
                    sum(
                        scenario.option_safe_count[index]
                        for index in selected_indices
                    )
                    + 1e-7
                    < scenario.required_count
                    or sum(
                        scenario.option_safe_value[index]
                        for index in selected_indices
                    )
                    + 1e-7
                    < scenario.required_value
                )
            )
            projected = ChanceMilpAuditResult(
                objective=sum(
                    option.score for option in exact_action_audit.selected
                ),
                selected=exact_action_audit.selected,
                solver_status=(
                    "EXACT_BIVARIATE_ACTION_ENUMERATION; "
                    "SCENARIO_BANK_DIAGNOSTIC_ONLY"
                ),
                scenario_count=len(scenarios),
                required_passes=required_passes,
                attained_passes=(
                    len(scenarios) - len(diagnostic_violations)
                ),
                minimum_violations=len(diagnostic_violations),
                violated_scenarios=diagnostic_violations,
                selected_commitment_work=sum(
                    option.expected_commitment_work
                    for option in exact_action_audit.selected
                ),
            )
        else:
            projected = solve_projection(
                minimum_count=(
                    nominal_expected_count
                    if self.preserve_nominal_service
                    else hard_floor_count
                ),
                minimum_value=(
                    nominal_expected_value
                    if self.preserve_nominal_service
                    else hard_floor_value
                ),
                external_cvar_cap=external_cvar_cap,
            )
        if anchor_projection is not None:
            if (
                projected.escrow_cvar_selected is None
                or anchor_projection.escrow_cvar_selected is None
            ):
                raise RuntimeError(
                    "qualified projection lacks a CVaR certificate"
                )
            if projected.escrow_cvar_selected > (
                anchor_projection.escrow_cvar_selected + 2e-7
            ):
                raise RuntimeError(
                    "qualified projection exceeds anchor CVaR"
                )
            utility_tolerance = 1e-7 * max(
                1.0,
                abs(anchor_projection.objective),
            )
            if projected.objective + utility_tolerance < (
                anchor_projection.objective
            ):
                raise RuntimeError(
                    "qualified projection regresses anchor utility"
                )

        set_drift_audit: _ExactSetDriftAudit | None = None
        set_drift_active = (
            self.exact_set_drift_utility_weight is not None
            and (
                solvency_deficit_count > 1e-12
                or solvency_deficit_value > 1e-12
            )
        )
        if set_drift_active:
            if pending_certificate_before is None:
                raise RuntimeError(
                    "exact set-drift control lacks its pending certificate"
                )
            allowed_violations = (
                self.scenario_count - required_passes
                if projected.minimum_violations
                <= self.scenario_count - required_passes
                else projected.minimum_violations
            )
            set_drift_solver = (
                _certificate_frontier_set_credit_select
                if self.exact_set_drift_solver_mode
                == "certificate_frontier"
                else _exact_set_credit_drift_select
            )
            set_drift_audit = set_drift_solver(
                optimization_options,
                requests=self._requests,
                pending_before=pending_certificate_before,
                credit_reliability=self.credit_reliability,
                utility_weight=self.exact_set_drift_utility_weight,
                debt_count=solvency_deficit_count,
                normalized_debt_value=solvency_deficit_value,
                value_scale=self.value_scale,
                scenarios=scenarios,
                maximum_violations=allowed_violations,
                minimum_safe_count=(
                    nominal_expected_count
                    if self.preserve_nominal_service
                    else hard_floor_count
                ),
                minimum_safe_value=(
                    nominal_expected_value
                    if self.preserve_nominal_service
                    else hard_floor_value
                ),
                existing_obligations=existing_obligations,
                open_lineages=open_lineages,
                current_slot=current_slot,
                config=config,
                maximum_option_count=self.exact_set_drift_max_options,
                **(
                    {}
                    if self.exact_set_drift_solver_mode
                    == "certificate_frontier"
                    else {
                        "nonbankable_quadratic": (
                            self.exact_set_drift_nonbankable_quadratic
                        )
                    }
                ),
            )
            projected = replace(
                projected,
                objective=sum(
                    option.score for option in set_drift_audit.selected
                ),
                selected=set_drift_audit.selected,
                solver_status=(
                    f"{projected.solver_status}; "
                    f"{set_drift_audit.solver_mode}"
                ),
                attained_passes=(
                    self.scenario_count
                    - len(set_drift_audit.violated_scenarios)
                ),
                violated_scenarios=(
                    set_drift_audit.violated_scenarios
                ),
                selected_commitment_work=sum(
                    option.expected_commitment_work
                    for option in set_drift_audit.selected
                ),
            )

        def scenario_totals(
            selected_options: tuple[CandidateOption, ...],
        ) -> tuple[tuple[float, ...], tuple[float, ...]]:
            selected_indices = {
                index
                for index, option in enumerate(optimization_options)
                if option in selected_options
            }
            return (
                tuple(
                    sum(
                        scenario.option_safe_count[index]
                        for index in selected_indices
                    )
                    for scenario in scenarios
                ),
                tuple(
                    sum(
                        scenario.option_safe_value[index]
                        for index in selected_indices
                    )
                    for scenario in scenarios
                ),
            )

        def violated_scenarios(
            selected_options: tuple[CandidateOption, ...],
        ) -> tuple[int, ...]:
            counts, values = scenario_totals(selected_options)
            return tuple(
                scenario_index
                for scenario_index, scenario in enumerate(scenarios)
                if (
                    counts[scenario_index] + 1e-7
                    < scenario.required_count
                    or values[scenario_index] + 1e-7
                    < scenario.required_value
                )
            )

        nominal_counts, nominal_values = scenario_totals(
            unconstrained.selected
        )
        nominal_violated = violated_scenarios(unconstrained.selected)
        nominal_attained_passes = (
            self.scenario_count - len(nominal_violated)
        )
        nominal_qualified = nominal_attained_passes >= required_passes
        scenario_contract_attainable = (
            projected.minimum_violations
            <= self.scenario_count - required_passes
        )
        contract_attainable = (
            exact_action_audit.qualified
            if exact_action_audit is not None
            else scenario_contract_attainable
        )
        if exact_action_audit is not None:
            selected_act = exact_action_audit.selected
            selected = selected_act
            shield_mode = (
                "EXACT_ACTION_CERTIFIED"
                if exact_action_audit.qualified
                else "EXACT_ACTION_MAX_ATTAINABLE"
            )
        elif self.minimum_intervention and (
            nominal_qualified
            or (
                self.skip_unattainable_override
                and not contract_attainable
            )
        ):
            selected_act = unconstrained.selected
            selected = selected_act
            shield_mode = (
                "NOMINAL_QUALIFIED"
                if nominal_qualified
                else "CONTRACT_INFEASIBLE"
            )
        else:
            selected = projected.selected
            selected_act = tuple(
                option
                for option in projected.selected
                if option.action is DecisionAction.ACT
            )
            shield_mode = (
                "JOINT_ESCROW_OPTIMUM"
                if self.joint_act_verify
                else "MINIMUM_INTERVENTION"
                if self.minimum_intervention
                else "RELIABILITY_OPTIMUM"
            )
        selected_violated = violated_scenarios(selected_act)
        selected_counts, selected_values = scenario_totals(selected_act)
        selected_attained_passes = (
            self.scenario_count - len(selected_violated)
        )
        selected_act_requests = frozenset(
            option.request_id for option in selected_act
        )
        intervention_distance = len(
            selected_act_requests ^ nominal_requests
        )
        act_jobs = _instantiate_option_jobs(
            selected_act,
            tag_prefix=f"{self.controller_tag}_ACT_AT_{current_slot}",
        )
        act_lineages = frozenset(
            option.lineage_id for option in selected_act
        )

        verify_lp_upper = 0.0
        verify_status = (
            "JOINT_EXACT_RECOURSE"
            if self.joint_act_verify
            else "ACT_ONLY"
        )
        if not self.act_only and not self.joint_act_verify:
            verify_options = tuple(
                option
                for option in priced_options
                if (
                    option.action is DecisionAction.VERIFY
                    and option.score > 0.0
                )
            )
            verify_relaxation = select_options(
                verify_options,
                existing_obligations=existing_obligations + act_jobs,
                open_lineages=open_lineages | act_lineages,
                current_slot=current_slot,
                config=config,
                exact_max_requests=0,
            )
            verify_lp_upper = verify_relaxation.lp_upper_bound
            verify_status = verify_relaxation.lp_status
            relaxed_keys = {
                (option.request_id, option.action)
                for option in verify_relaxation.selected
            }
            for option in sorted(
                verify_options,
                key=lambda row: (
                    (
                        0
                        if (row.request_id, row.action) in relaxed_keys
                        else 1
                    ),
                    -row.score,
                    row.request_id,
                ),
            ):
                candidate = selected + (option,)
                if not selection_feasible(candidate, **common):
                    continue
                if not _joint_recourse_feasible(candidate, **common):
                    continue
                selected = candidate
        selected = tuple(
            sorted(
                selected,
                key=lambda option: (
                    option.request_id,
                    0 if option.action is DecisionAction.ACT else 1,
                ),
            )
        )
        final_act_requests = frozenset(
            option.request_id
            for option in selected
            if option.action is DecisionAction.ACT
        )
        residual_verify_preserved_act = (
            final_act_requests == selected_act_requests
            if not self.joint_act_verify and not self.act_only
            else None
        )
        if residual_verify_preserved_act is False:
            raise RuntimeError("residual VERIFY changed the frozen ACT set")
        if not selection_feasible(selected, **common):
            raise RuntimeError(
                "chance-viability controller returned infeasible selection"
            )
        if self.joint_act_verify and not _joint_recourse_feasible(
            selected,
            **common,
        ):
            raise RuntimeError(
                "joint chance controller lacks a feasible recourse witness"
            )

        count_residuals = []
        value_residuals = []
        for scenario, selected_count, selected_value in zip(
            scenarios,
            selected_counts,
            selected_values,
            strict=True,
        ):
            count_residuals.append(
                max(0.0, scenario.required_count - selected_count)
            )
            value_residuals.append(
                max(0.0, scenario.required_value - selected_value)
            )

        selected_expected_count = sum(
            option.expected_safe_count
            for option in selected
            if option.action is DecisionAction.ACT
        )
        selected_expected_value = sum(
            option.expected_safe_value
            for option in selected
            if option.action is DecisionAction.ACT
        )
        selected_invalid_liability = sum(
            (1.0 - option.predicted_validity)
            * request_states[option.request_id].spec.invalid_loss
            for option in selected
            if option.action is DecisionAction.ACT
        )
        selected_solvency_bonus = sum(
            solvency_bonus(option) for option in selected_act
        )
        if exact_action_audit is not None:
            if selected_act != exact_action_audit.selected:
                raise RuntimeError(
                    "residual selection changed the exact-certified ACT set"
                )
            selected_action_items = tuple(
                _PendingServiceItem(
                    request_id=option.request_id,
                    probability=option.predicted_validity,
                    value=request_states[option.request_id].spec.value,
                )
                for option in selected_act
            )
            selected_action_distribution, selected_mass_error = (
                _joint_bernoulli_service_distribution(
                    selected_action_items
                )
            )
            selected_action_probability = _joint_service_probability(
                selected_action_distribution,
                floor_count=exact_action_audit.applied_floor_count,
                floor_value=exact_action_audit.applied_floor_value,
            )
            if abs(
                selected_action_probability
                - exact_action_audit.certified_joint_probability
            ) > 1e-10 or abs(
                selected_mass_error
                - exact_action_audit.numerical_mass_error
            ) > 1e-12:
                raise RuntimeError(
                    "exact action certificate is not reproducible"
                )
            if (
                selected_action_probability + 1e-12
                < self.reliability_target
            ):
                raise RuntimeError(
                    "exact action certificate violates its applied floor"
                )
            if exact_action_audit.qualified and (
                exact_action_audit.unattainable_deficit_count > 1e-10
                or exact_action_audit.unattainable_deficit_value > 1e-10
            ):
                raise RuntimeError(
                    "qualified exact action certificate carries a deficit"
                )
        if hard_floor_count is not None and (
            selected_expected_count + 1e-7 < hard_floor_count
        ):
            raise RuntimeError(
                "chance-viability selection violates its hard count floor"
            )
        if hard_floor_value is not None and (
            selected_expected_value + 1e-7 < hard_floor_value
        ):
            raise RuntimeError(
                "chance-viability selection violates its hard value floor"
            )
        if self.preserve_nominal_service:
            if selected_expected_count + 1e-7 < nominal_expected_count:
                raise RuntimeError(
                    "chance shield regresses nominal expected safe count"
                )
            if selected_expected_value + 1e-7 < nominal_expected_value:
                raise RuntimeError(
                    "chance shield regresses nominal expected safe value"
                )
        if (
            self.preserve_nominal_invalid_liability
            and selected_invalid_liability
            > nominal_invalid_liability + 1e-7
        ):
            raise RuntimeError(
                "chance shield increases nominal invalid liability"
            )
        if (
            self.minimum_intervention
            and nominal_qualified
            and selected_act_requests != nominal_requests
        ):
            raise RuntimeError(
                "qualified nominal action must pass through unchanged"
            )
        if (
            self.minimum_intervention
            and not contract_attainable
            and selected_act_requests != nominal_requests
        ):
            raise RuntimeError(
                "unattainable reliability contract must preserve nominal"
            )
        if (
            self.minimum_intervention
            and
            selected_act_requests != nominal_requests
            and selected_attained_passes < required_passes
        ):
            raise RuntimeError(
                "chance shield may intervene only for a qualifying action"
            )
        headroom_count_after: float | None = None
        headroom_value_after: float | None = None
        residual_insolvency_count: float | None = None
        residual_insolvency_value: float | None = None
        if self.cumulative_service_retention is not None:
            if (
                headroom_count_before is None
                or headroom_value_before is None
                or requested_floor_count is None
                or requested_floor_value is None
            ):
                raise RuntimeError(
                    "cumulative service escrow audit is incomplete"
                )
            if self.pending_credit_mode == "exact_lower_quantile":
                pending_certificate_after = (
                    _exact_pending_service_certificate(
                        _pending_service_items(
                            self._requests,
                            additional_act_options=selected_act,
                        ),
                        reliability=self.credit_reliability,
                    )
                )
                pending_credit_count_after = (
                    pending_certificate_after.backed_count
                )
                pending_credit_value_after = (
                    pending_certificate_after.backed_value
                )
            else:
                pending_credit_count_after = (
                    pending_credit_count + selected_expected_count
                )
                pending_credit_value_after = (
                    pending_credit_value + selected_expected_value
                )
            headroom_count_after = _certified_service_headroom(
                realized=realized_safe_count,
                pending=pending_credit_count_after,
                reference=reference_expected_count,
                retention=self.cumulative_service_retention,
            )
            headroom_value_after = _certified_service_headroom(
                realized=realized_safe_value,
                pending=pending_credit_value_after,
                reference=reference_expected_value,
                retention=self.cumulative_service_retention,
            )
            debt_count_before = max(0.0, -headroom_count_before)
            debt_value_before = (
                max(0.0, -headroom_value_before) / self.value_scale
            )
            debt_count_after = max(0.0, -headroom_count_after)
            debt_value_after = (
                max(0.0, -headroom_value_after) / self.value_scale
            )
            residual_insolvency_count = max(
                0.0,
                requested_floor_count - selected_expected_count,
            )
            residual_insolvency_value = max(
                0.0,
                requested_floor_value - selected_expected_value,
            )
            for option in selected_act:
                if option.request_id in self._escrow_pending_credits:
                    raise RuntimeError(
                        "service escrow admitted one request twice"
                    )
                self._escrow_pending_credits[option.request_id] = (
                    option.predicted_validity,
                    (
                        option.predicted_validity
                        * request_states[option.request_id].spec.value
                    ),
                )
        else:
            covered_count, covered_value = _anticipated_safe_coverage(
                self._requests
            )
            debt_count_before = max(
                0.0,
                self.service_fraction * reference_expected_count
                - covered_count,
            )
            debt_value_before = max(
                0.0,
                (
                    self.service_fraction * reference_expected_value
                    - covered_value
                )
                / self.value_scale,
            )
            debt_count_after = (
                fmean(count_residuals) if count_residuals else 0.0
            )
            debt_value_after = (
                fmean(value_residuals) / self.value_scale
                if value_residuals
                else 0.0
            )
        selected_act_objective = sum(
            option.score for option in selected_act
        )
        objective = sum(option.score for option in selected)
        conditional_lp_upper = (
            projected.objective
            if self.joint_act_verify
            else selected_act_objective + verify_lp_upper
        )
        if objective > conditional_lp_upper + 1e-7:
            raise RuntimeError(
                "staged selection exceeds its conditional LP upper bound"
            )
        selection_stage = (
            "ACT_VERIFY_JOINT_EXACT"
            if self.joint_act_verify
            else
            "ACT_EXACT"
            if self.act_only
            else "ACT_EXACT_VERIFY_LP_ROUND"
        )
        service_escrow_mode = None
        if self.cumulative_service_retention is not None:
            if self.exact_action_certificate:
                service_escrow_mode = (
                    "SGCC_EXACT_ACTION_AND_CREDIT_ACT_FIRST"
                )
            elif self.exact_set_drift_utility_weight is not None:
                service_escrow_mode = (
                    "CSDC_CERTIFICATE_STATE_BNB_ACT_FIRST"
                    if self.exact_set_drift_solver_mode
                    == "certificate_frontier"
                    else "CSDC_EXACT_SET_CREDIT_ACT_FIRST"
                    if self.exact_set_drift_nonbankable_quadratic
                    else "SCDC_EXACT_SET_CREDIT_ACT_FIRST"
                )
            elif self.solvency_price_gain > 0.0:
                service_escrow_mode = (
                    "SPCC_EXACT_CREDIT_JOINT"
                    if self.pending_credit_mode == "exact_lower_quantile"
                    else "SPCC_MEAN_CREDIT_JOINT"
                )
            elif self.escrow_risk_mode == "direct_floor_pass_count":
                service_escrow_mode = (
                    "SGCC_DIRECT_FLOOR_SCENARIO_JOINT"
                    if self.joint_act_verify
                    else "SGCC_DIRECT_FLOOR_SCENARIO_ACT_FIRST"
                )
            elif self.pending_credit_mode == "exact_lower_quantile":
                service_escrow_mode = (
                    "SGCC_EXACT_CREDIT_JOINT"
                    if self.joint_act_verify
                    else "SGCC_EXACT_CREDIT_ACT_FIRST"
                )
            elif self.chance_qualified_service_anchor:
                service_escrow_mode = (
                    "CSEC_CQSA_BINARY_JOINT"
                    if self.joint_act_verify
                    else "CSEC_CQSA_BINARY_ACT_FIRST"
                )
            elif (
                self.escrow_risk_mode
                == "postclosure_anchor_qualified_cvar"
            ):
                service_escrow_mode = (
                    "CSEC_ANCHOR_QUALIFIED_POSTCLOSURE_CVAR"
                )
            elif self.escrow_risk_mode == "postclosure_debt_cvar":
                service_escrow_mode = (
                    "CSEC_BINARY_POSTCLOSURE_CVAR"
                    if self.binary_escrow_floor
                    else "CSEC_POSTCLOSURE_CVAR_JOINT_EXACT"
                )
            elif self.escrow_risk_mode == "dynamic_floor_cvar":
                service_escrow_mode = (
                    "CSEC_BINARY_CVAR"
                    if self.binary_escrow_floor
                    else "CSEC_CVAR_JOINT_EXACT"
                )
            else:
                service_escrow_mode = (
                    (
                        "CSEC_BINARY_ACT_FIRST"
                        if self.binary_escrow_floor
                        else "CSEC_ACT_FIRST"
                    )
                    if not self.joint_act_verify
                    else (
                        "CSEC_BINARY_SWITCH"
                        if self.binary_escrow_floor
                        else "CSEC_JOINT_EXACT"
                    )
                )
        credit_status = (
            (
                f"credit={self.pending_credit_mode}; "
                f"credit_gamma={self.credit_reliability:.3f}; "
            )
            if self.pending_credit_mode != "mean"
            else ""
        )
        price_status = (
            (
                f"solvency_eta={self.solvency_price_gain:.3f}; "
                f"solvency_deficit_count={solvency_deficit_count:.6f}; "
                f"solvency_deficit_value={solvency_deficit_value:.6f}; "
            )
            if self.solvency_price_gain > 0.0
            else ""
        )
        set_drift_status = (
            (
                "set_drift="
                f"{self.exact_set_drift_utility_weight:.3f}; "
                f"set_drift_active={set_drift_active}; "
                f"set_drift_solver={self.exact_set_drift_solver_mode}; "
            )
            if self.exact_set_drift_utility_weight is not None
            else ""
        )
        action_certificate_status = (
            (
                "action_certificate=exact_bivariate_count_value; "
                f"action_qualified={exact_action_audit.qualified}; "
                "action_probability="
                f"{exact_action_audit.requested_joint_probability:.6f}; "
                "action_scale="
                f"{exact_action_audit.service_scale:.6f}; "
            )
            if exact_action_audit is not None
            else ""
        )
        return SelectionResult(
            selected=selected,
            objective=objective,
            lp_upper_bound=conditional_lp_upper,
            lp_surrogate_gap=max(
                0.0,
                conditional_lp_upper - objective,
            ),
            static_objective=(
                objective if self.joint_act_verify else None
            ),
            static_gap=0.0 if self.joint_act_verify else None,
            solve_seconds=perf_counter() - start,
            lp_status=(
                f"{self.controller_tag}_{selection_stage}: "
                f"alpha={self.service_fraction:.3f}; "
                f"hard_alpha={self.hard_service_retention}; "
                f"escrow_rho={self.cumulative_service_retention}; "
                f"gamma={self.reliability_target:.3f}; "
                f"scenarios={self.scenario_count}; "
                f"passes={selected_attained_passes}/"
                f"{required_passes}; "
                f"min_violations={projected.minimum_violations}; "
                f"escrow_risk={self.escrow_risk_mode}; "
                f"{credit_status}"
                f"{action_certificate_status}"
                f"{price_status}"
                f"{set_drift_status}"
                f"escrow_cvar={projected.escrow_cvar_selected}; "
                f"mode={shield_mode}; "
                f"{projected.solver_status}; verify={verify_status}"
            ),
            service_anchor_count=(
                hard_anchor_count
                if (
                    self.hard_service_retention is not None
                    or self.cumulative_service_retention is not None
                )
                else anchor_count
            ),
            service_anchor_value=(
                hard_anchor_value
                if (
                    self.hard_service_retention is not None
                    or self.cumulative_service_retention is not None
                )
                else anchor_value
            ),
            service_floor_count=hard_floor_count,
            service_floor_value=hard_floor_value,
            selected_expected_safe_count=selected_expected_count,
            selected_expected_safe_value=selected_expected_value,
            service_target_count=(
                self.cumulative_service_retention * anchor_count
                if self.cumulative_service_retention is not None
                else hard_floor_count
                if hard_floor_count is not None
                else self.service_fraction * anchor_count
            ),
            service_target_value=(
                self.cumulative_service_retention * anchor_value
                if self.cumulative_service_retention is not None
                else hard_floor_value
                if hard_floor_value is not None
                else self.service_fraction * anchor_value
            ),
            service_debt_count_before=debt_count_before,
            service_debt_count_after=debt_count_after,
            service_debt_value_before=debt_value_before,
            service_debt_value_after=debt_value_after,
            service_value_scale=self.value_scale,
            anticipated_unsafe_debt=self._anticipated_unsafe_debt,
            reliability_scenario_count=projected.scenario_count,
            reliability_required_passes=required_passes,
            reliability_attained_passes=selected_attained_passes,
            reliability_minimum_violations=(
                projected.minimum_violations
            ),
            reliability_violated_scenarios=(
                selected_violated
            ),
            reliability_changed_act_selection=(
                selected_act_requests != nominal_requests
            ),
            reliability_contract_attainable=contract_attainable,
            reliability_nominal_qualified=nominal_qualified,
            reliability_nominal_attained_passes=(
                nominal_attained_passes
            ),
            reliability_nominal_violated_scenarios=(
                nominal_violated
            ),
            reliability_intervention_distance=(
                intervention_distance
            ),
            reliability_due_reference_count=sum(
                (
                    due_through_slot is None
                    or row.due_slot <= due_through_slot
                )
                for row in self._reference_actions.values()
            ),
            reliability_unconstrained_act_requests=tuple(
                sorted(option.request_id for option in unconstrained.selected)
            ),
            reliability_required_count_by_scenario=tuple(
                scenario.required_count for scenario in scenarios
            ),
            reliability_required_value_by_scenario=tuple(
                scenario.required_value for scenario in scenarios
            ),
            reliability_selected_count_by_scenario=tuple(selected_counts),
            reliability_selected_value_by_scenario=tuple(selected_values),
            reliability_nominal_count_by_scenario=tuple(nominal_counts),
            reliability_nominal_value_by_scenario=tuple(nominal_values),
            nominal_expected_safe_count=nominal_expected_count,
            nominal_expected_safe_value=nominal_expected_value,
            nominal_expected_invalid_liability=(
                nominal_invalid_liability
            ),
            selected_expected_invalid_liability=(
                selected_invalid_liability
            ),
            service_escrow_mode=service_escrow_mode,
            service_reference_count_before=(
                reference_count_before
                if self.cumulative_service_retention is not None
                else None
            ),
            service_reference_value_before=(
                reference_value_before
                if self.cumulative_service_retention is not None
                else None
            ),
            service_reference_count_after=(
                reference_expected_count
                if self.cumulative_service_retention is not None
                else None
            ),
            service_reference_value_after=(
                reference_expected_value
                if self.cumulative_service_retention is not None
                else None
            ),
            service_reference_increment_count=(
                anchor_count
                if self.cumulative_service_retention is not None
                else None
            ),
            service_reference_increment_value=(
                anchor_value
                if self.cumulative_service_retention is not None
                else None
            ),
            service_repayment_anchor_count=(
                hard_anchor_count
                if self.cumulative_service_retention is not None
                else None
            ),
            service_repayment_anchor_value=(
                hard_anchor_value
                if self.cumulative_service_retention is not None
                else None
            ),
            service_realized_safe_count=(
                realized_safe_count
                if self.cumulative_service_retention is not None
                else None
            ),
            service_realized_safe_value=(
                realized_safe_value
                if self.cumulative_service_retention is not None
                else None
            ),
            service_pending_credit_count=(
                pending_credit_count
                if self.cumulative_service_retention is not None
                else None
            ),
            service_pending_credit_value=(
                pending_credit_value
                if self.cumulative_service_retention is not None
                else None
            ),
            service_pending_mean_count=(
                pending_mean_count
                if self.cumulative_service_retention is not None
                else None
            ),
            service_pending_mean_value=(
                pending_mean_value
                if self.cumulative_service_retention is not None
                else None
            ),
            service_pending_variance_count=(
                pending_variance_count
                if self.cumulative_service_retention is not None
                else None
            ),
            service_pending_variance_value=(
                pending_variance_value
                if self.cumulative_service_retention is not None
                else None
            ),
            service_pending_backed_count=(
                pending_credit_count
                if self.cumulative_service_retention is not None
                else None
            ),
            service_pending_backed_value=(
                pending_credit_value
                if self.cumulative_service_retention is not None
                else None
            ),
            service_pending_item_count=(
                len(pending_items)
                if self.cumulative_service_retention is not None
                else None
            ),
            service_credit_mode=(
                self.pending_credit_mode
                if self.cumulative_service_retention is not None
                else None
            ),
            service_credit_reliability=(
                self.credit_reliability
                if self.pending_credit_mode == "exact_lower_quantile"
                else None
            ),
            service_credit_tail_budget=(
                pending_certificate_before.tail_budget_per_coordinate
                if pending_certificate_before is not None
                else None
            ),
            service_solvency_price_gain=(
                self.solvency_price_gain
                if self.cumulative_service_retention is not None
                else None
            ),
            service_solvency_deficit_count=(
                solvency_deficit_count
                if self.cumulative_service_retention is not None
                else None
            ),
            service_solvency_deficit_value=(
                solvency_deficit_value
                if self.cumulative_service_retention is not None
                else None
            ),
            service_solvency_selected_bonus=(
                selected_solvency_bonus
                if self.cumulative_service_retention is not None
                else None
            ),
            service_set_drift_utility_weight=(
                self.exact_set_drift_utility_weight
            ),
            service_set_drift_active=(
                set_drift_active
                if self.exact_set_drift_utility_weight is not None
                else None
            ),
            service_set_drift_objective=(
                set_drift_audit.drift_objective
                if set_drift_audit is not None
                else (
                    self.exact_set_drift_utility_weight
                    * selected_act_objective
                    / self.value_scale
                    if self.exact_set_drift_utility_weight is not None
                    else None
                )
            ),
            service_set_drift_reward=(
                set_drift_audit.drift_reward
                if set_drift_audit is not None
                else (
                    0.0
                    if self.exact_set_drift_utility_weight is not None
                    else None
                )
            ),
            service_set_credit_gain_count=(
                set_drift_audit.credit_gain_count
                if set_drift_audit is not None
                else None
            ),
            service_set_credit_gain_value=(
                set_drift_audit.credit_gain_value
                if set_drift_audit is not None
                else None
            ),
            service_set_drift_enumerated_subsets=(
                set_drift_audit.enumerated_subsets
                if set_drift_audit is not None
                else (
                    0
                    if self.exact_set_drift_utility_weight is not None
                    else None
                )
            ),
            service_set_drift_resource_feasible_subsets=(
                set_drift_audit.resource_feasible_subsets
                if set_drift_audit is not None
                else (
                    0
                    if self.exact_set_drift_utility_weight is not None
                    else None
                )
            ),
            service_set_drift_admissible_subsets=(
                set_drift_audit.admissible_subsets
                if set_drift_audit is not None
                else (
                    0
                    if self.exact_set_drift_utility_weight is not None
                    else None
                )
            ),
            service_set_drift_solver_mode=(
                set_drift_audit.solver_mode
                if set_drift_audit is not None
                else self.exact_set_drift_solver_mode
                if self.exact_set_drift_utility_weight is not None
                else None
            ),
            service_set_drift_explored_nodes=(
                set_drift_audit.explored_nodes
                if set_drift_audit is not None
                else 0
                if self.exact_set_drift_utility_weight is not None
                else None
            ),
            service_set_drift_bound_pruned_nodes=(
                set_drift_audit.bound_pruned_nodes
                if set_drift_audit is not None
                else 0
                if self.exact_set_drift_utility_weight is not None
                else None
            ),
            service_set_drift_feasibility_pruned_nodes=(
                set_drift_audit.feasibility_pruned_nodes
                if set_drift_audit is not None
                else 0
                if self.exact_set_drift_utility_weight is not None
                else None
            ),
            service_set_drift_dominance_pruned_nodes=(
                set_drift_audit.dominance_pruned_nodes
                if set_drift_audit is not None
                else 0
                if self.exact_set_drift_utility_weight is not None
                else None
            ),
            service_set_drift_certificate_evaluations=(
                set_drift_audit.certificate_evaluations
                if set_drift_audit is not None
                else 0
                if self.exact_set_drift_utility_weight is not None
                else None
            ),
            service_headroom_count_before=headroom_count_before,
            service_headroom_value_before=headroom_value_before,
            service_headroom_count_after=headroom_count_after,
            service_headroom_value_after=headroom_value_after,
            service_requested_floor_count=(
                requested_floor_count
                if self.cumulative_service_retention is not None
                else None
            ),
            service_requested_floor_value=(
                requested_floor_value
                if self.cumulative_service_retention is not None
                else None
            ),
            service_action_certificate_reliability=(
                self.reliability_target
                if exact_action_audit is not None
                else None
            ),
            service_action_backed_count=(
                exact_action_audit.applied_floor_count
                if exact_action_audit is not None
                else None
            ),
            service_action_backed_value=(
                exact_action_audit.applied_floor_value
                if exact_action_audit is not None
                else None
            ),
            service_action_requested_joint_probability=(
                exact_action_audit.requested_joint_probability
                if exact_action_audit is not None
                else None
            ),
            service_action_certified_joint_probability=(
                exact_action_audit.certified_joint_probability
                if exact_action_audit is not None
                else None
            ),
            service_action_numerical_mass_error=(
                exact_action_audit.numerical_mass_error
                if exact_action_audit is not None
                else None
            ),
            service_action_certificate_qualified=(
                exact_action_audit.qualified
                if exact_action_audit is not None
                else None
            ),
            service_action_service_scale=(
                exact_action_audit.service_scale
                if exact_action_audit is not None
                else None
            ),
            service_unattainable_deficit_count=(
                exact_action_audit.unattainable_deficit_count
                if exact_action_audit is not None
                else None
            ),
            service_unattainable_deficit_value=(
                exact_action_audit.unattainable_deficit_value
                if exact_action_audit is not None
                else None
            ),
            service_action_enumerated_subsets=(
                exact_action_audit.enumerated_subsets
                if exact_action_audit is not None
                else None
            ),
            service_action_resource_feasible_subsets=(
                exact_action_audit.resource_feasible_subsets
                if exact_action_audit is not None
                else None
            ),
            service_residual_insolvency_count=(
                residual_insolvency_count
            ),
            service_residual_insolvency_value=(
                residual_insolvency_value
            ),
            service_negative_correction_count=(
                self._negative_correction_count
                if self.cumulative_service_retention is not None
                else None
            ),
            service_negative_correction_value=(
                self._negative_correction_value
                if self.cumulative_service_retention is not None
                else None
            ),
            service_escrow_scenario_mode=(
                self.escrow_risk_mode
                if self.cumulative_service_retention is not None
                else None
            ),
            service_escrow_shortfall_normalizer_count=(
                max(1.0, hard_anchor_count)
                if self.escrow_risk_mode == "dynamic_floor_cvar"
                else max(
                    1.0,
                    self.cumulative_service_retention
                    * reference_expected_count,
                )
                if self.escrow_risk_mode
                in {
                    "postclosure_debt_cvar",
                    "postclosure_anchor_qualified_cvar",
                }
                else None
            ),
            service_escrow_shortfall_normalizer_value=(
                max(self.value_scale, hard_anchor_value)
                if self.escrow_risk_mode == "dynamic_floor_cvar"
                else max(
                    self.value_scale,
                    self.cumulative_service_retention
                    * reference_expected_value,
                )
                if self.escrow_risk_mode
                in {
                    "postclosure_debt_cvar",
                    "postclosure_anchor_qualified_cvar",
                }
                else None
            ),
            service_escrow_cvar_confidence=(
                projected.escrow_cvar_confidence
            ),
            service_escrow_cvar_optimum=(
                projected.escrow_cvar_optimum
            ),
            service_escrow_cvar_selected=(
                projected.escrow_cvar_selected
            ),
            service_escrow_cvar_enforced_cap=(
                projected.escrow_cvar_enforced_cap
            ),
            service_escrow_cvar_eta=projected.escrow_cvar_eta,
            service_escrow_scenario_losses=(
                projected.escrow_scenario_losses
            ),
            service_escrow_tail_excesses=(
                projected.escrow_tail_excesses
            ),
            service_escrow_utility_optimum=(
                projected.utility_optimum
            ),
            service_escrow_postclosure_end_slot=(
                postclosure_end_slot
            ),
            service_escrow_postclosure_pending_count=(
                postclosure_pending_count
            ),
            service_escrow_postclosure_target_count=(
                postclosure_target_count
            ),
            service_escrow_postclosure_target_value=(
                postclosure_target_value
            ),
            service_escrow_hidden_truth_used=(
                False
                if self.escrow_risk_mode
                in {
                    "postclosure_debt_cvar",
                    "postclosure_anchor_qualified_cvar",
                }
                else None
            ),
            service_escrow_future_arrivals_simulated=(
                False
                if self.escrow_risk_mode
                in {
                    "postclosure_debt_cvar",
                    "postclosure_anchor_qualified_cvar",
                }
                else None
            ),
            service_escrow_anchor_cvar=(
                anchor_projection.escrow_cvar_selected
                if anchor_projection is not None
                else None
            ),
            service_escrow_anchor_utility=(
                anchor_projection.objective
                if anchor_projection is not None
                else None
            ),
            service_escrow_anchor_floor_count=anchor_floor_count,
            service_escrow_anchor_floor_value=anchor_floor_value,
            service_anchor_chance_qualified=(
                self.chance_qualified_service_anchor
            ),
            service_anchor_attained_passes=(
                chance_service_anchor.attained_passes
                if chance_service_anchor is not None
                else None
            ),
            service_anchor_minimum_violations=(
                chance_service_anchor.minimum_violations
                if chance_service_anchor is not None
                else None
            ),
            residual_verify_preserved_act=(
                residual_verify_preserved_act
            ),
        )


def make_chance_viability_commitment_factory(
    *,
    service_fraction: float,
    reliability_target: float,
    scenario_count: int,
    scenario_bank_id: str = "CVCC_PUBLIC_SCENARIO_V1",
    risk_budget: float,
    risk_gain: float,
    verification_delay_penalty: float = 0.0,
    value_scale: float = 12.0,
    controller_tag: str = "CVCC",
) -> Callable[[], ControllerHooks]:
    """Create independent empirical-reliability state for each episode."""

    def factory() -> ControllerHooks:
        controller = _ChanceViabilityCommitmentController(
            service_fraction=service_fraction,
            reliability_target=reliability_target,
            scenario_count=scenario_count,
            scenario_bank_id=scenario_bank_id,
            risk_budget=risk_budget,
            risk_gain=risk_gain,
            verification_delay_penalty=verification_delay_penalty,
            value_scale=value_scale,
            controller_tag=controller_tag,
        )
        return ControllerHooks(
            candidate_builder=controller.build,
            option_selector=controller.select,
        )

    return factory


def make_cumulative_service_escrow_factory(
    *,
    cumulative_service_retention: float,
    service_fraction: float,
    reliability_target: float,
    scenario_count: int,
    risk_budget: float,
    risk_gain: float,
    verification_delay_penalty: float = 0.0,
    value_scale: float = 12.0,
    binary_escrow_floor: bool = False,
    escrow_risk_mode: str = "fixed_alpha_pass_count",
    joint_act_verify: bool = True,
    chance_qualified_service_anchor: bool = False,
    pending_credit_mode: str = "mean",
    credit_reliability: float | None = None,
    exact_action_certificate: bool = False,
    exact_action_max_options: int = 18,
    solvency_price_gain: float = 0.0,
    exact_set_drift_utility_weight: float | None = None,
    exact_set_drift_max_options: int = 18,
    exact_set_drift_nonbankable_quadratic: bool = False,
    exact_set_drift_solver_mode: str = "enumeration",
) -> Callable[[], ControllerHooks]:
    """Create independent cumulative service-escrow state per episode."""

    def factory() -> ControllerHooks:
        if exact_action_certificate:
            controller_tag = "SGCC_EXACT_ACTION_ACT_FIRST"
        elif exact_set_drift_utility_weight is not None:
            controller_tag = (
                "CSDC_CDBB"
                if exact_set_drift_solver_mode == "certificate_frontier"
                else "CSDC_EXACT_SET"
                if exact_set_drift_nonbankable_quadratic
                else "SCDC_EXACT_SET"
            )
        elif solvency_price_gain > 0.0:
            controller_tag = (
                "SPCC_EXACT"
                if pending_credit_mode == "exact_lower_quantile"
                else "SPCC_MEAN"
            )
        elif escrow_risk_mode == "direct_floor_pass_count":
            controller_tag = (
                "SGCC_DF_SCENARIO_JOINT"
                if joint_act_verify
                else "SGCC_DF_SCENARIO_ACT_FIRST"
            )
        elif pending_credit_mode == "exact_lower_quantile":
            controller_tag = (
                "SGCC_JOINT"
                if joint_act_verify
                else "SGCC_ACT_FIRST"
            )
        elif chance_qualified_service_anchor:
            controller_tag = (
                "CSEC_CQSA_BINARY_JOINT"
                if joint_act_verify
                else "CSEC_CQSA_BINARY_ACT_FIRST"
            )
        elif not joint_act_verify:
            controller_tag = (
                "CSEC_BINARY_ACT_FIRST"
                if binary_escrow_floor
                else "CSEC_ACT_FIRST"
            )
        elif escrow_risk_mode == "postclosure_anchor_qualified_cvar":
            controller_tag = "CSEC_ANCHOR_QUALIFIED_POSTCLOSURE_CVAR"
        elif escrow_risk_mode == "postclosure_debt_cvar":
            controller_tag = (
                "CSEC_BINARY_POSTCLOSURE_CVAR"
                if binary_escrow_floor
                else "CSEC_POSTCLOSURE_CVAR"
            )
        elif escrow_risk_mode == "dynamic_floor_cvar":
            controller_tag = (
                "CSEC_BINARY_CVAR"
                if binary_escrow_floor
                else "CSEC_CVAR"
            )
        else:
            controller_tag = (
                "CSEC_BINARY" if binary_escrow_floor else "CSEC"
            )
        controller = _ChanceViabilityCommitmentController(
            service_fraction=service_fraction,
            reliability_target=reliability_target,
            scenario_count=scenario_count,
            risk_budget=risk_budget,
            risk_gain=risk_gain,
            verification_delay_penalty=verification_delay_penalty,
            value_scale=value_scale,
            controller_tag=controller_tag,
            cumulative_service_retention=(
                cumulative_service_retention
            ),
            joint_act_verify=joint_act_verify,
            final_commitment_tiebreak=True,
            binary_escrow_floor=binary_escrow_floor,
            escrow_risk_mode=escrow_risk_mode,
            chance_qualified_service_anchor=(
                chance_qualified_service_anchor
            ),
            pending_credit_mode=pending_credit_mode,
            credit_reliability=credit_reliability,
            exact_action_certificate=exact_action_certificate,
            exact_action_max_options=exact_action_max_options,
            solvency_price_gain=solvency_price_gain,
            exact_set_drift_utility_weight=(
                exact_set_drift_utility_weight
            ),
            exact_set_drift_max_options=exact_set_drift_max_options,
            exact_set_drift_nonbankable_quadratic=(
                exact_set_drift_nonbankable_quadratic
            ),
            exact_set_drift_solver_mode=exact_set_drift_solver_mode,
        )
        return ControllerHooks(
            candidate_builder=controller.build,
            option_selector=controller.select,
        )

    return factory


def make_hard_anchored_chance_commitment_factory(
    *,
    hard_service_retention: float,
    service_fraction: float,
    reliability_target: float,
    scenario_count: int,
    risk_budget: float,
    risk_gain: float,
    verification_delay_penalty: float = 0.0,
    value_scale: float = 12.0,
) -> Callable[[], ControllerHooks]:
    """Intersect a deterministic service floor with chance reliability."""

    def factory() -> ControllerHooks:
        controller = _ChanceViabilityCommitmentController(
            service_fraction=service_fraction,
            reliability_target=reliability_target,
            scenario_count=scenario_count,
            risk_budget=risk_budget,
            risk_gain=risk_gain,
            verification_delay_penalty=verification_delay_penalty,
            value_scale=value_scale,
            hard_service_retention=hard_service_retention,
            controller_tag="HACC",
        )
        return ControllerHooks(
            candidate_builder=controller.build,
            option_selector=controller.select,
        )

    return factory


def make_service_preserving_chance_shield_factory(
    *,
    hard_service_retention: float,
    service_fraction: float,
    reliability_target: float,
    scenario_count: int,
    risk_budget: float,
    risk_gain: float,
    value_scale: float = 12.0,
) -> Callable[[], ControllerHooks]:
    """Project SACC only when reliability can improve without regression."""

    def factory() -> ControllerHooks:
        controller = _ChanceViabilityCommitmentController(
            service_fraction=service_fraction,
            reliability_target=reliability_target,
            scenario_count=scenario_count,
            risk_budget=risk_budget,
            risk_gain=risk_gain,
            verification_delay_penalty=0.0,
            value_scale=value_scale,
            minimum_intervention=True,
            skip_unattainable_override=True,
            hard_service_retention=hard_service_retention,
            controller_tag="SPCS",
            preserve_intrinsic_invalid_loss=True,
            nominal_uses_hard_service_floor=True,
            preserve_nominal_service=True,
            preserve_nominal_invalid_liability=True,
            act_only=True,
        )
        return ControllerHooks(
            candidate_builder=controller.build,
            option_selector=controller.select,
        )

    return factory


def make_deadline_reliability_shield_factory(
    *,
    service_fraction: float,
    reliability_target: float,
    scenario_count: int,
    risk_budget: float,
    risk_gain: float,
    verification_delay_penalty: float = 0.0,
    value_scale: float = 12.0,
) -> Callable[[], ControllerHooks]:
    """Create a deadline-aware minimum-intervention reliability shield."""

    def factory() -> ControllerHooks:
        controller = _ChanceViabilityCommitmentController(
            service_fraction=service_fraction,
            reliability_target=reliability_target,
            scenario_count=scenario_count,
            risk_budget=risk_budget,
            risk_gain=risk_gain,
            verification_delay_penalty=verification_delay_penalty,
            value_scale=value_scale,
            deadline_aware=True,
            minimum_intervention=True,
            skip_unattainable_override=True,
            controller_tag="DRCS",
        )
        return ControllerHooks(
            candidate_builder=controller.build,
            option_selector=controller.select,
        )

    return factory


class _BackwardCommitmentViabilityController(
    _ChanceViabilityCommitmentController
):
    """Receding-horizon projection onto public commitment viability."""

    def _scheduled_act_options(
        self,
        current_options: tuple[CandidateOption, ...],
        *,
        existing_obligations: tuple[Obligation, ...],
        current_slot: int,
        config: RuntimeConfig,
    ) -> tuple[ScheduledActOption, ...]:
        scoring_config = replace(
            config,
            controller=replace(
                config.controller,
                invalid_loss_weight=(
                    self.risk_gain * self._anticipated_unsafe_debt
                ),
                verification_delay_penalty=(
                    self.verification_delay_penalty
                ),
            ),
        )
        prices = queue_prices(
            existing_obligations,
            action_used=0,
            config=scoring_config,
        )
        current_by_request = {
            option.request_id: option for option in current_options
        }
        rows = []
        for state in sorted(
            self._requests,
            key=lambda row: row.spec.request_id,
        ):
            if (
                state.status is not RequestStatus.PENDING
                or state.certificate is CertificateState.INVALID
            ):
                continue
            for act_slot in range(
                current_slot,
                min(state.spec.latest_act_slot, config.horizon - 1) + 1,
            ):
                if act_slot == current_slot:
                    current = current_by_request.get(
                        state.spec.request_id
                    )
                    if current is not None:
                        rows.append(
                            ScheduledActOption(
                                act_slot=act_slot,
                                option=current,
                            )
                        )
                    continue
                if not _act_structurally_available(
                    state,
                    slot=act_slot,
                    config=scoring_config,
                ):
                    continue
                score, probability, commitment = _act_score(
                    state,
                    slot=act_slot,
                    prices=prices,
                    config=scoring_config,
                )
                rows.append(
                    ScheduledActOption(
                        act_slot=act_slot,
                        option=CandidateOption(
                            request_id=state.spec.request_id,
                            lineage_id=state.spec.lineage_id,
                            action=DecisionAction.ACT,
                            score=score,
                            action_units=state.spec.action_units,
                            templates=_act_templates(
                                state,
                                slot=act_slot,
                            ),
                            predicted_validity=probability,
                            expected_commitment_work=commitment,
                            expected_safe_count=probability,
                            expected_safe_value=(
                                probability * state.spec.value
                            ),
                        ),
                    )
                )
        return tuple(
            sorted(
                rows,
                key=lambda row: (
                    row.act_slot,
                    row.option.request_id,
                ),
            )
        )

    def _trajectory_scenarios(
        self,
        options: tuple[ScheduledActOption, ...],
        *,
        current_slot: int,
    ) -> tuple[TrajectoryServiceScenario, ...]:
        all_deadlines = tuple(
            sorted(
                {
                    row.due_slot
                    for row in self._reference_actions.values()
                }
            )
        )
        deadlines = tuple(
            deadline
            for deadline in all_deadlines
            if deadline >= current_slot
        )
        acted = tuple(
            state for state in self._requests if state.acted_slot is not None
        )
        request_values = {
            state.spec.request_id: state.spec.value
            for state in self._requests
        }
        scenarios = []
        for scenario_index in range(self.scenario_count):
            historically_violated = False
            for deadline_slot in all_deadlines:
                if deadline_slot >= current_slot:
                    break
                references = tuple(
                    row
                    for row in self._reference_actions.values()
                    if row.due_slot <= deadline_slot
                )
                historical_actions = tuple(
                    state
                    for state in acted
                    if (
                        state.acted_slot is not None
                        and state.acted_slot <= deadline_slot
                    )
                )
                reference_count = sum(
                    _public_scenario_safe(
                        row.request_id,
                        row.predicted_validity,
                        scenario_index,
                    )
                    for row in references
                )
                reference_value = sum(
                    row.value
                    * _public_scenario_safe(
                        row.request_id,
                        row.predicted_validity,
                        scenario_index,
                    )
                    for row in references
                )
                historical_count = sum(
                    self._past_policy_safe(state, scenario_index)
                    for state in historical_actions
                )
                historical_value = sum(
                    state.spec.value
                    * self._past_policy_safe(state, scenario_index)
                    for state in historical_actions
                )
                if (
                    historical_count + 1e-7
                    < self.service_fraction * reference_count
                    or historical_value + 1e-7
                    < self.service_fraction * reference_value
                ):
                    historically_violated = True
                    break

            past_count = sum(
                self._past_policy_safe(state, scenario_index)
                for state in acted
            )
            past_value = sum(
                state.spec.value
                * self._past_policy_safe(state, scenario_index)
                for state in acted
            )
            floors = []
            for deadline_slot in deadlines:
                references = tuple(
                    row
                    for row in self._reference_actions.values()
                    if row.due_slot <= deadline_slot
                )
                reference_count = sum(
                    _public_scenario_safe(
                        row.request_id,
                        row.predicted_validity,
                        scenario_index,
                    )
                    for row in references
                )
                reference_value = sum(
                    row.value
                    * _public_scenario_safe(
                        row.request_id,
                        row.predicted_validity,
                        scenario_index,
                    )
                    for row in references
                )
                option_count = tuple(
                    (
                        _public_scenario_safe(
                            row.option.request_id,
                            row.option.predicted_validity,
                            scenario_index,
                        )
                        if row.act_slot <= deadline_slot
                        else 0.0
                    )
                    for row in options
                )
                option_value = tuple(
                    count * request_values[row.option.request_id]
                    for row, count in zip(
                        options,
                        option_count,
                        strict=True,
                    )
                )
                floors.append(
                    DeadlineServiceFloor(
                        deadline_slot=deadline_slot,
                        option_safe_count=option_count,
                        option_safe_value=option_value,
                        required_count=max(
                            0.0,
                            (
                                self.service_fraction
                                * reference_count
                                - past_count
                            ),
                        ),
                        required_value=max(
                            0.0,
                            (
                                self.service_fraction
                                * reference_value
                                - past_value
                            ),
                        ),
                    )
                )
            scenarios.append(
                TrajectoryServiceScenario(
                    tuple(floors),
                    historically_violated=historically_violated,
                )
            )
        return tuple(scenarios)

    def select(
        self,
        options: tuple[CandidateOption, ...],
        *,
        existing_obligations: tuple[Obligation, ...],
        open_lineages: frozenset[str],
        current_slot: int,
        config: RuntimeConfig,
        exact_max_requests: int,
    ) -> SelectionResult:
        del exact_max_requests
        if current_slot != self._last_built_slot:
            raise RuntimeError(
                "backward-viability selection must follow construction"
            )
        start = perf_counter()
        common = {
            "existing_obligations": existing_obligations,
            "open_lineages": open_lineages,
            "current_slot": current_slot,
            "config": config,
        }
        request_states = {
            state.spec.request_id: state for state in self._requests
        }
        ingress_options = tuple(
            replace(option, score=option.ingress_safe_value)
            for option in options
            if (
                option.action is DecisionAction.ACT
                and option.ingress_safe_value > 0.0
            )
        )
        if ingress_options:
            anchor = time_indexed_milp_audit(
                ingress_options,
                **common,
            )
            for option in anchor.selected:
                if option.request_id in self._reference_actions:
                    raise RuntimeError(
                        "reference action admitted more than once"
                    )
                state = request_states[option.request_id]
                self._reference_actions[option.request_id] = (
                    _PublicReferenceAction(
                        request_id=option.request_id,
                        predicted_validity=option.predicted_validity,
                        value=state.spec.value,
                        due_slot=state.spec.latest_act_slot,
                    )
                )
            anchor_count = sum(
                option.ingress_safe_count for option in anchor.selected
            )
            anchor_value = sum(
                option.ingress_safe_value for option in anchor.selected
            )
        else:
            anchor_count = 0.0
            anchor_value = 0.0

        act_options = tuple(
            option
            for option in options
            if option.action is DecisionAction.ACT
        )
        nominal = time_indexed_milp_audit(act_options, **common)
        nominal_requests = frozenset(
            option.request_id for option in nominal.selected
        )
        scheduled = self._scheduled_act_options(
            act_options,
            existing_obligations=existing_obligations,
            current_slot=current_slot,
            config=config,
        )
        scenarios = self._trajectory_scenarios(
            scheduled,
            current_slot=current_slot,
        )
        required_passes = ceil(
            self.reliability_target * self.scenario_count
        )
        nominal_viability = time_indexed_trajectory_viability_audit(
            scheduled,
            scenarios=scenarios,
            required_passes=required_passes,
            fixed_current_requests=nominal_requests,
            viability_only=True,
            **common,
        )
        projected = None
        if nominal_viability.contract_attainable:
            selected_act = nominal.selected
            selected_trajectory = nominal_viability
            global_minimum_violations = (
                nominal_viability.minimum_violations
            )
            contract_attainable = True
            mode = "NOMINAL_VIABLE"
        else:
            projected = time_indexed_trajectory_viability_audit(
                scheduled,
                scenarios=scenarios,
                required_passes=required_passes,
                nominal_current_requests=nominal_requests,
                **common,
            )
            global_minimum_violations = projected.minimum_violations
            contract_attainable = projected.contract_attainable
            if contract_attainable:
                selected_act = projected.selected_current
                selected_trajectory = projected
                mode = "BACKWARD_VIABILITY_PROJECTION"
            else:
                selected_act = nominal.selected
                selected_trajectory = nominal_viability
                mode = "CONTRACT_INFEASIBLE"

        selected_act_requests = frozenset(
            option.request_id for option in selected_act
        )
        intervention_distance = len(
            selected_act_requests ^ nominal_requests
        )
        if mode == "NOMINAL_VIABLE" and intervention_distance:
            raise RuntimeError("viable nominal action was changed")
        if mode == "CONTRACT_INFEASIBLE" and intervention_distance:
            raise RuntimeError("unattainable contract changed nominal action")
        if (
            mode == "BACKWARD_VIABILITY_PROJECTION"
            and projected is not None
            and intervention_distance != projected.intervention_distance
        ):
            raise RuntimeError("projection distance does not match")
        if not selection_feasible(selected_act, **common):
            raise RuntimeError(
                "backward-viability controller returned infeasible ACT"
            )

        act_jobs = _instantiate_option_jobs(
            selected_act,
            tag_prefix=f"BCVF_ACT_AT_{current_slot}",
        )
        act_lineages = frozenset(
            option.lineage_id for option in selected_act
        )
        verify_options = tuple(
            option
            for option in options
            if (
                option.action is DecisionAction.VERIFY
                and option.score > 0.0
            )
        )
        verify_relaxation = select_options(
            verify_options,
            existing_obligations=existing_obligations + act_jobs,
            open_lineages=open_lineages | act_lineages,
            current_slot=current_slot,
            config=config,
            exact_max_requests=0,
        )
        relaxed_keys = {
            (option.request_id, option.action)
            for option in verify_relaxation.selected
        }
        selected = selected_act
        for option in sorted(
            verify_options,
            key=lambda row: (
                (
                    0
                    if (row.request_id, row.action) in relaxed_keys
                    else 1
                ),
                -row.score,
                row.request_id,
            ),
        ):
            candidate = selected + (option,)
            if not selection_feasible(candidate, **common):
                continue
            if not _joint_recourse_feasible(candidate, **common):
                continue
            selected = candidate
        selected = tuple(
            sorted(
                selected,
                key=lambda option: (
                    option.request_id,
                    0 if option.action is DecisionAction.ACT else 1,
                ),
            )
        )
        if not selection_feasible(selected, **common):
            raise RuntimeError(
                "backward-viability controller returned infeasible selection"
            )

        selected_expected_count = sum(
            option.expected_safe_count for option in selected_act
        )
        selected_expected_value = sum(
            option.expected_safe_value for option in selected_act
        )
        reference_expected_count = sum(
            row.predicted_validity
            for row in self._reference_actions.values()
        )
        reference_expected_value = sum(
            row.predicted_validity * row.value
            for row in self._reference_actions.values()
        )
        covered_count, covered_value = _anticipated_safe_coverage(
            self._requests
        )
        debt_count = max(
            0.0,
            (
                self.service_fraction * reference_expected_count
                - covered_count
            ),
        )
        debt_value = max(
            0.0,
            (
                self.service_fraction * reference_expected_value
                - covered_value
            )
            / self.value_scale,
        )
        objective = sum(option.score for option in selected)
        return SelectionResult(
            selected=selected,
            objective=objective,
            lp_upper_bound=objective,
            lp_surrogate_gap=0.0,
            static_objective=objective,
            static_gap=0.0,
            solve_seconds=perf_counter() - start,
            lp_status=(
                "BCVF_EXACT: "
                f"alpha={self.service_fraction:.3f}; "
                f"gamma={self.reliability_target:.3f}; "
                f"scenarios={self.scenario_count}; "
                f"mode={mode}; "
                f"nominal_min_violations="
                f"{nominal_viability.minimum_violations}; "
                f"global_min_violations="
                f"{global_minimum_violations}; "
                f"{selected_trajectory.solver_status}"
            ),
            service_anchor_count=anchor_count,
            service_anchor_value=anchor_value,
            selected_expected_safe_count=selected_expected_count,
            selected_expected_safe_value=selected_expected_value,
            service_target_count=self.service_fraction * anchor_count,
            service_target_value=self.service_fraction * anchor_value,
            service_debt_count_before=debt_count,
            service_debt_count_after=debt_count,
            service_debt_value_before=debt_value,
            service_debt_value_after=debt_value,
            service_value_scale=self.value_scale,
            anticipated_unsafe_debt=self._anticipated_unsafe_debt,
            reliability_scenario_count=self.scenario_count,
            reliability_required_passes=required_passes,
            reliability_attained_passes=(
                selected_trajectory.attained_passes
            ),
            reliability_minimum_violations=(
                global_minimum_violations
            ),
            reliability_violated_scenarios=(
                selected_trajectory.violated_scenarios
            ),
            reliability_changed_act_selection=(
                selected_act_requests != nominal_requests
            ),
            reliability_contract_attainable=contract_attainable,
            reliability_nominal_qualified=(
                nominal_viability.contract_attainable
            ),
            reliability_nominal_attained_passes=(
                nominal_viability.attained_passes
            ),
            reliability_intervention_distance=intervention_distance,
            reliability_due_reference_count=len(
                self._reference_actions
            ),
            reliability_unconstrained_act_requests=tuple(
                sorted(nominal_requests)
            ),
            viability_mode=mode,
            viability_nominal_minimum_violations=(
                nominal_viability.minimum_violations
            ),
            viability_selected_schedule=(
                selected_trajectory.selected_schedule
            ),
            viability_future_option_count=len(scheduled),
            viability_deadline_count=max(
                (
                    len(scenario.floors)
                    for scenario in scenarios
                ),
                default=0,
            ),
            viability_historical_violations=tuple(
                index
                for index, scenario in enumerate(scenarios)
                if scenario.historically_violated
            ),
        )


def make_backward_commitment_viability_factory(
    *,
    service_fraction: float,
    reliability_target: float,
    scenario_count: int,
    risk_budget: float,
    risk_gain: float,
    value_scale: float = 12.0,
) -> Callable[[], ControllerHooks]:
    """Create independent backward-viability state for each episode."""

    def factory() -> ControllerHooks:
        controller = _BackwardCommitmentViabilityController(
            service_fraction=service_fraction,
            reliability_target=reliability_target,
            scenario_count=scenario_count,
            risk_budget=risk_budget,
            risk_gain=risk_gain,
            verification_delay_penalty=0.0,
            value_scale=value_scale,
            controller_tag="BCVF",
        )
        return ControllerHooks(
            candidate_builder=controller.build,
            option_selector=controller.select,
        )

    return factory


def _project_public_obligations(
    obligations: tuple[Obligation, ...],
    *,
    current_slot: int,
    target_slot: int,
    config: RuntimeConfig,
) -> tuple[Obligation, ...]:
    """Project currently active public work without future arrivals."""

    if target_slot < current_slot:
        raise ValueError("projection target precedes current slot")
    projected = obligations
    for service_slot in range(current_slot, target_slot):
        active = tuple(
            row
            for row in projected
            if row.state is ObligationState.ACTIVE
        )
        inactive = tuple(
            row
            for row in projected
            if row.state is not ObligationState.ACTIVE
        )
        if active:
            plan = current_service_plan(
                active,
                capacities=config.capacities,
                current_slot=service_slot,
                horizon=config.horizon,
            )
            active = consume_allocations(
                active,
                chain.from_iterable(plan.values()),
            )
        projected = tuple(
            sorted(active + inactive, key=lambda row: row.obligation_id)
        )
    return projected


def _mpc_request_action_values(
    state: RequestState,
    obligations: tuple[Obligation, ...],
    *,
    slot: int,
    action_used: int,
    config: RuntimeConfig,
    lookahead_slots: int,
) -> dict[str, float]:
    """Return public-belief ACT/VERIFY/HOLD values for one request."""

    if lookahead_slots <= 0:
        raise ValueError("MPC lookahead must be positive")
    end_slot = min(
        config.horizon,
        state.spec.latest_act_slot + 1,
        slot + lookahead_slots,
    )

    @lru_cache(maxsize=None)
    def projected(at_slot: int) -> tuple[Obligation, ...]:
        return _project_public_obligations(
            obligations,
            current_slot=slot,
            target_slot=at_slot,
            config=config,
        )

    def act_value(
        at_slot: int,
        *,
        forced_validity: float | None = None,
    ) -> float:
        if not _act_structurally_available(
            state,
            slot=at_slot,
            config=config,
        ):
            return float("-inf")
        public_obligations = projected(at_slot)
        jobs = instantiate_templates(
            request_id=state.spec.request_id,
            action_tag=f"MPS_MPC_ACT_AT_{at_slot}",
            templates=_act_templates(state, slot=at_slot),
        )
        if not envelope_feasible(
            public_obligations + jobs,
            capacities=config.capacities,
            current_slot=at_slot,
            horizon=config.horizon,
        ):
            return float("-inf")
        prices = queue_prices(
            public_obligations,
            action_used=(action_used if at_slot == slot else 0),
            config=config,
        )
        score, _, _ = _act_score(
            state,
            slot=at_slot,
            prices=prices,
            config=config,
            forced_validity=forced_validity,
        )
        return score

    @lru_cache(maxsize=None)
    def verified_value(at_slot: int, sample_slot: int) -> float:
        if (
            at_slot >= end_slot
            or at_slot > state.spec.latest_act_slot
            or at_slot
            > sample_slot + state.spec.certificate_ttl_slots
        ):
            return 0.0
        probability = exp(
            -state.spec.hazard_per_slot * (at_slot - sample_slot)
        )
        return max(
            0.0,
            act_value(at_slot, forced_validity=probability),
            verified_value(at_slot + 1, sample_slot),
        )

    def verify_value(at_slot: int) -> float:
        needs_verification = (
            state.certificate is CertificateState.UNKNOWN
            or (
                state.certificate is CertificateState.VALID
                and not state.certificate_fresh(at_slot)
            )
        )
        if not needs_verification:
            return float("-inf")
        verification = _verify_templates(
            state,
            slot=at_slot,
            config=config,
        )
        if verification is None:
            return float("-inf")
        templates, sample_slot, observation_slot = verification
        if observation_slot >= end_slot:
            return float("-inf")
        public_obligations = projected(at_slot)
        jobs = instantiate_templates(
            request_id=state.spec.request_id,
            action_tag=f"MPS_MPC_VERIFY_AT_{at_slot}",
            templates=templates,
        )
        if not envelope_feasible(
            public_obligations + jobs,
            capacities=config.capacities,
            current_slot=at_slot,
            horizon=config.horizon,
        ):
            return float("-inf")
        prices = queue_prices(
            public_obligations,
            action_used=(action_used if at_slot == slot else 0),
            config=config,
        )
        delay = observation_slot - at_slot
        immediate = -(
            prices.network
            * (
                state.spec.verification_packet_units
                + state.spec.verification_response_packet_units
            )
            + prices.verifier * state.spec.verification_units
            + config.controller.verification_delay_penalty * delay
        )
        probability_valid = state.belief_valid(sample_slot)
        return (
            immediate
            + probability_valid
            * verified_value(observation_slot, sample_slot)
        )

    @lru_cache(maxsize=None)
    def pending_value(at_slot: int) -> float:
        if (
            at_slot >= end_slot
            or at_slot > state.spec.latest_act_slot
        ):
            return 0.0
        return max(
            0.0,
            act_value(at_slot),
            verify_value(at_slot),
            pending_value(at_slot + 1),
        )

    return {
        "ACT": act_value(slot),
        "VERIFY": verify_value(slot),
        "HOLD": pending_value(slot + 1),
    }


def make_mps_mpc_builder(
    *,
    risk_budget: float,
    dual_gain: float,
    lookahead_slots: int,
    state_mode: str = "full",
) -> CandidateBuilder:
    """Create a matched public-state separable receding controller."""

    if lookahead_slots <= 0:
        raise ValueError("MPC lookahead must be positive")
    if not 0.0 <= risk_budget < 1.0:
        raise ValueError("risk budget must lie in [0, 1)")
    if dual_gain <= 0.0:
        raise ValueError("dual gain must be positive")
    _adaptive_policy_requests((), state_mode=state_mode)

    def builder(
        requests: tuple[RequestState, ...],
        obligations: tuple[Obligation, ...],
        *,
        slot: int,
        action_used: int,
        config: RuntimeConfig,
    ) -> tuple[CandidateOption, ...]:
        policy_requests = _adaptive_policy_requests(
            requests,
            state_mode=state_mode,
        )
        risk_debt = _adaptive_risk_debt(
            policy_requests,
            risk_budget=risk_budget,
        )
        scoring_config = _risk_scoring_config(
            config,
            invalid_loss_weight=dual_gain * risk_debt,
        )
        base = build_candidates(
            policy_requests,
            obligations,
            slot=slot,
            action_used=action_used,
            config=scoring_config,
        )
        by_request = {
            state.spec.request_id: state for state in policy_requests
        }
        values_by_request = {
            request_id: _mpc_request_action_values(
                state,
                obligations,
                slot=slot,
                action_used=action_used,
                config=scoring_config,
                lookahead_slots=lookahead_slots,
            )
            for request_id, state in by_request.items()
            if state.status is RequestStatus.PENDING
        }
        output = []
        for option in base:
            values = values_by_request[option.request_id]
            action_value = values[option.action.value]
            hold_value = values["HOLD"]
            if action_value == float("-inf"):
                continue
            advantage = action_value - hold_value
            output.append(
                replace(
                    option,
                    score=advantage,
                    continuation_baseline=hold_value,
                    diagnostic_voi=(
                        advantage
                        if option.action is DecisionAction.VERIFY
                        else option.diagnostic_voi
                    ),
                )
            )
        return tuple(output)

    builder.__name__ = (
        "mps_mpc_builder_"
        f"b{int(round(100 * risk_budget)):03d}_"
        f"k{int(round(100 * dual_gain)):03d}_"
        f"h{lookahead_slots}_"
        f"{state_mode}"
    )
    return builder


def make_adaptive_recourse_voi_builder(
    *,
    risk_budget: float,
    dual_gain: float,
    verification_delay_penalty: float,
    state_mode: str = "full",
) -> CandidateBuilder:
    """Combine empirical excess risk with recourse-feasible VERIFY.

    The same public risk price scores both immediate ACT and the post-VERIFY
    continuation. VERIFY remains available only when its incremental value
    is positive and a later ACT fits the guaranteed resource envelope.
    """

    if not 0.0 <= risk_budget < 1.0:
        raise ValueError("risk budget must lie in [0, 1)")
    if dual_gain <= 0.0:
        raise ValueError("dual gain must be positive")
    if verification_delay_penalty < 0.0:
        raise ValueError("verification delay penalty must be nonnegative")
    _adaptive_policy_requests((), state_mode=state_mode)

    def builder(
        requests: tuple[RequestState, ...],
        obligations: tuple[Obligation, ...],
        *,
        slot: int,
        action_used: int,
        config: RuntimeConfig,
    ) -> tuple[CandidateOption, ...]:
        policy_requests = _adaptive_policy_requests(
            requests,
            state_mode=state_mode,
        )
        risk_debt = _adaptive_risk_debt(
            policy_requests,
            risk_budget=risk_budget,
        )
        scoring_config = replace(
            config,
            controller=replace(
                config.controller,
                invalid_loss_weight=dual_gain * risk_debt,
                verification_delay_penalty=(
                    verification_delay_penalty
                ),
            ),
        )
        base = build_candidates(
            policy_requests,
            obligations,
            slot=slot,
            action_used=action_used,
            config=scoring_config,
        )
        return _retain_recourse_voi_options(
            base,
            policy_requests,
            obligations,
            slot=slot,
            config=scoring_config,
        )

    builder.__name__ = (
        "adaptive_recourse_voi_builder_"
        f"b{int(round(100 * risk_budget)):03d}_"
        f"k{int(round(100 * dual_gain)):03d}_"
        f"d{int(round(100 * verification_delay_penalty)):03d}_"
        f"{state_mode}"
    )
    return builder


def make_adaptive_blocked_recourse_voi_builder(
    *,
    risk_budget: float,
    dual_gain: float,
    verification_delay_penalty: float,
    state_mode: str = "full",
) -> CandidateBuilder:
    """Use VERIFY only as recourse for a risk-blocked immediate ACT.

    This preserves the adaptive ACT rule whenever its current score is
    positive. A request can consume verifier resources only after the same
    empirical risk price makes immediate ACT nonpositive, and only when a
    later certified ACT has positive incremental value and feasible recourse.
    """

    if not 0.0 <= risk_budget < 1.0:
        raise ValueError("risk budget must lie in [0, 1)")
    if dual_gain <= 0.0:
        raise ValueError("dual gain must be positive")
    if verification_delay_penalty < 0.0:
        raise ValueError("verification delay penalty must be nonnegative")
    _adaptive_policy_requests((), state_mode=state_mode)

    def builder(
        requests: tuple[RequestState, ...],
        obligations: tuple[Obligation, ...],
        *,
        slot: int,
        action_used: int,
        config: RuntimeConfig,
    ) -> tuple[CandidateOption, ...]:
        policy_requests = _adaptive_policy_requests(
            requests,
            state_mode=state_mode,
        )
        risk_debt = _adaptive_risk_debt(
            policy_requests,
            risk_budget=risk_budget,
        )
        scoring_config = replace(
            config,
            controller=replace(
                config.controller,
                invalid_loss_weight=dual_gain * risk_debt,
                verification_delay_penalty=(
                    verification_delay_penalty
                ),
            ),
        )
        base = build_candidates(
            policy_requests,
            obligations,
            slot=slot,
            action_used=action_used,
            config=scoring_config,
        )
        return _retain_recourse_voi_options(
            base,
            policy_requests,
            obligations,
            slot=slot,
            config=scoring_config,
            require_blocked_act=True,
        )

    builder.__name__ = (
        "adaptive_blocked_recourse_voi_builder_"
        f"b{int(round(100 * risk_budget)):03d}_"
        f"k{int(round(100 * dual_gain)):03d}_"
        f"d{int(round(100 * verification_delay_penalty)):03d}_"
        f"{state_mode}"
    )
    return builder


def make_non_displacing_recourse_builder(
    *,
    risk_budget: float,
    dual_gain: float,
    verification_delay_penalty: float,
    state_mode: str = "full",
) -> CandidateBuilder:
    """Expose risk-caused blocked ACTs to residual VERIFY admission."""

    if not 0.0 <= risk_budget < 1.0:
        raise ValueError("risk budget must lie in [0, 1)")
    if dual_gain <= 0.0:
        raise ValueError("dual gain must be positive")
    if verification_delay_penalty < 0.0:
        raise ValueError("verification delay penalty must be nonnegative")
    _adaptive_policy_requests((), state_mode=state_mode)

    def builder(
        requests: tuple[RequestState, ...],
        obligations: tuple[Obligation, ...],
        *,
        slot: int,
        action_used: int,
        config: RuntimeConfig,
    ) -> tuple[CandidateOption, ...]:
        policy_requests = _adaptive_policy_requests(
            requests,
            state_mode=state_mode,
        )
        risk_debt = _adaptive_risk_debt(
            policy_requests,
            risk_budget=risk_budget,
        )
        scoring_config = replace(
            config,
            controller=replace(
                config.controller,
                invalid_loss_weight=dual_gain * risk_debt,
                verification_delay_penalty=(
                    verification_delay_penalty
                ),
            ),
        )
        unpriced_config = replace(
            scoring_config,
            controller=replace(
                scoring_config.controller,
                invalid_loss_weight=0.0,
            ),
        )
        unpriced_act_scores = {
            option.request_id: option.score
            for option in build_candidates(
                policy_requests,
                obligations,
                slot=slot,
                action_used=action_used,
                config=unpriced_config,
            )
            if option.action is DecisionAction.ACT
        }
        base = build_candidates(
            policy_requests,
            obligations,
            slot=slot,
            action_used=action_used,
            config=scoring_config,
        )
        return _retain_recourse_voi_options(
            base,
            policy_requests,
            obligations,
            slot=slot,
            config=scoring_config,
            require_blocked_act=True,
            unpriced_act_scores=unpriced_act_scores,
        )

    builder.__name__ = (
        "non_displacing_recourse_builder_"
        f"b{int(round(100 * risk_budget)):03d}_"
        f"k{int(round(100 * dual_gain)):03d}_"
        f"d{int(round(100 * verification_delay_penalty)):03d}_"
        f"{state_mode}"
    )
    return builder


def make_chance_act_builder(
    max_invalid_probability: float,
) -> CandidateBuilder:
    """Create a public-belief chance-constrained ACT controller."""

    if not 0.0 <= max_invalid_probability <= 1.0:
        raise ValueError("chance bound must lie in [0, 1]")

    def builder(
        requests: tuple[RequestState, ...],
        obligations: tuple[Obligation, ...],
        *,
        slot: int,
        action_used: int,
        config: RuntimeConfig,
    ) -> tuple[CandidateOption, ...]:
        progress_config = _risk_scoring_config(
            config,
            invalid_loss_weight=0.0,
        )
        return tuple(
            option
            for option in build_candidates(
                requests,
                obligations,
                slot=slot,
                action_used=action_used,
                config=progress_config,
            )
            if option.action is DecisionAction.ACT
            and (
                1.0 - option.predicted_validity
                <= max_invalid_probability + 1e-12
            )
        )

    builder.__name__ = (
        "chance_act_builder_"
        f"{int(round(100 * max_invalid_probability)):03d}"
    )
    return builder


R7B_LP = BaselineMethod(
    name="R7B_LP",
    candidate_builder=r7b_default_builder,
    option_selector=r7b_default_selector,
)
R7B_EXACT = BaselineMethod(
    name="R7B_EXACT",
    candidate_builder=r7b_default_builder,
    option_selector=exact_milp_selector,
)
ACT_ONLY_EXACT = BaselineMethod(
    name="ACT_ONLY_EXACT",
    candidate_builder=act_only_builder,
    option_selector=exact_milp_selector,
)
PROGRESS_EXACT = BaselineMethod(
    name="PROGRESS_EXACT",
    candidate_builder=expected_progress_builder,
    option_selector=exact_milp_selector,
)
VERIFY_FIRST_EXACT = BaselineMethod(
    name="VERIFY_FIRST_EXACT",
    candidate_builder=verify_first_builder,
    option_selector=exact_milp_selector,
)
AGGREGATE_BINDING_EXACT = BaselineMethod(
    name="AGGREGATE_BINDING_EXACT",
    candidate_builder=aggregate_binding_builder,
    option_selector=exact_milp_selector,
)
NO_CONDITIONAL_RELEASE_EXACT = BaselineMethod(
    name="NO_CONDITIONAL_RELEASE_EXACT",
    candidate_builder=r7b_default_builder,
    option_selector=exact_milp_selector,
    liability_mode=LiabilityResolutionMode.EXECUTE_ALL_BRANCHES,
)
RISK_ACT_EXACT_METHODS = tuple(
    BaselineMethod(
        name=f"RISK_ACT_R{int(round(100 * weight)):03d}_EXACT",
        candidate_builder=make_risk_act_builder(weight),
        option_selector=exact_milp_selector,
    )
    for weight in RISK_WEIGHT_GRID
)
RFVOI_EXACT_METHODS = tuple(
    BaselineMethod(
        name=f"RFVOI_R{int(round(100 * weight)):03d}_EXACT",
        candidate_builder=make_recourse_voi_builder(weight),
        option_selector=exact_milp_selector,
    )
    for weight in RISK_WEIGHT_GRID
)
ADAPTIVE_RISK_EXACT_METHODS = tuple(
    BaselineMethod(
        name=(
            f"ADAPT_B{int(round(100 * budget)):03d}_"
            f"K{int(round(100 * gain)):03d}_EXACT"
        ),
        candidate_builder=make_adaptive_risk_act_builder(
            risk_budget=budget,
            dual_gain=gain,
        ),
        option_selector=exact_milp_selector,
    )
    for budget in RISK_BUDGET_GRID
    for gain in DUAL_GAIN_GRID
)
SERVICE_RETENTION_GRID = (0.80, 0.85, 0.90)
SERVICE_ANCHORED_EXACT_METHODS = tuple(
    BaselineMethod(
        name=(
            f"SACC_A{int(round(100 * retention)):03d}_"
            f"B{int(round(100 * budget)):03d}_"
            "K010_EXACT"
        ),
        candidate_builder=make_service_anchored_risk_builder(
            risk_budget=budget,
            dual_gain=0.10,
        ),
        option_selector=make_service_anchored_exact_selector(retention),
    )
    for retention in SERVICE_RETENTION_GRID
    for budget in RISK_BUDGET_GRID
)
SERVICE_ANCHORED_V26_RETENTION_GRID = (0.60, 0.70, 0.80)
SERVICE_ANCHORED_V26_GAIN_GRID = (0.10, 0.50, 1.00)
SERVICE_ANCHORED_V26_EXACT_METHODS = tuple(
    BaselineMethod(
        name=(
            f"SACC_A{int(round(100 * retention)):03d}_"
            "B010_"
            f"K{int(round(100 * gain)):03d}_EXACT"
        ),
        candidate_builder=make_service_anchored_risk_builder(
            risk_budget=0.10,
            dual_gain=gain,
        ),
        option_selector=make_service_anchored_exact_selector(retention),
    )
    for retention in SERVICE_ANCHORED_V26_RETENTION_GRID
    for gain in SERVICE_ANCHORED_V26_GAIN_GRID
)
SERVICE_ANCHORED_FACTORIAL_METHODS = tuple(
    BaselineMethod(
        name=(
            f"SACC_A{int(round(100 * retention)):03d}_"
            "B010_"
            f"K{int(round(100 * gain)):03d}_EXACT"
        ),
        candidate_builder=make_service_anchored_risk_builder(
            risk_budget=0.10,
            dual_gain=gain,
        ),
        option_selector=make_service_anchored_exact_selector(retention),
    )
    for retention in (0.0, 0.60)
    for gain in (0.0, 0.10)
)
DUAL_LIABILITY_UTILITY_WEIGHT_GRID = (0.50, 1.00, 2.00)


def _make_dual_liability_method(
    utility_weight: float,
    *,
    service_contract: float = 0.60,
) -> BaselineMethod:
    factory = make_dual_liability_controller_factory(
        service_contract=service_contract,
        risk_budget=0.05,
        risk_gain=0.10,
        utility_weight=utility_weight,
        value_scale=12.0,
    )
    hooks = factory()
    return BaselineMethod(
        name=(
            f"VDLC_R{int(round(100 * service_contract)):03d}_"
            "B005_K010_"
            f"O{int(round(100 * utility_weight)):03d}_EXACT"
        ),
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


DUAL_LIABILITY_EXACT_METHODS = tuple(
    _make_dual_liability_method(utility_weight)
    for utility_weight in DUAL_LIABILITY_UTILITY_WEIGHT_GRID
)
DUAL_LIABILITY_V30_EXACT_METHODS = (
    _make_dual_liability_method(
        2.00,
        service_contract=0.80,
    ),
)


def _make_reconciled_liability_method() -> BaselineMethod:
    factory = make_dual_liability_controller_factory(
        service_contract=0.80,
        risk_budget=0.05,
        risk_gain=0.10,
        utility_weight=2.00,
        value_scale=12.0,
        feedback_reconciliation=True,
    )
    hooks = factory()
    return BaselineMethod(
        name="RCLC_R080_B005_K010_O200_EXACT",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


RECONCILED_LIABILITY_EXACT_METHODS = (
    _make_reconciled_liability_method(),
)


def _make_deadline_liability_guard_method() -> BaselineMethod:
    factory = make_deadline_liability_guard_factory(
        service_contract=0.80,
        risk_budget=0.05,
        risk_gain=0.10,
        value_scale=12.0,
        verification_delay_penalty=0.0,
    )
    hooks = factory()
    return BaselineMethod(
        name="DLCG_R080_B005_K010_RC",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


DEADLINE_LIABILITY_GUARD_METHODS = (
    _make_deadline_liability_guard_method(),
)


def _make_chance_viability_commitment_method() -> BaselineMethod:
    factory = make_chance_viability_commitment_factory(
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
    )
    hooks = factory()
    return BaselineMethod(
        name="CVCC_A080_G080_S032_B005_K010_RC",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


CHANCE_VIABILITY_COMMITMENT_METHODS = (
    _make_chance_viability_commitment_method(),
)


SVCC_SCENARIO_BANKS = (
    ("A", "CVCC_PUBLIC_SCENARIO_V1"),
    ("B", "SVCC_PUBLIC_SCENARIO_BANK_B_V1"),
    ("C", "SVCC_PUBLIC_SCENARIO_BANK_C_V1"),
)


def _make_scenario_viability_commitment_method(
    bank_label: str,
    scenario_bank_id: str,
) -> BaselineMethod:
    factory = make_chance_viability_commitment_factory(
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        scenario_bank_id=scenario_bank_id,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        controller_tag="SVCC",
    )
    hooks = factory()
    return BaselineMethod(
        name=(
            "SVCC_A080_G080_S032_B005_K010_RC_"
            f"BANK_{bank_label}"
        ),
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


SCENARIO_VIABILITY_COMMITMENT_METHODS = tuple(
    _make_scenario_viability_commitment_method(label, bank_id)
    for label, bank_id in SVCC_SCENARIO_BANKS
)


def _make_cumulative_service_escrow_method() -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.60,
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
    )
    hooks = factory()
    return BaselineMethod(
        name="CSEC_R060_A080_G080_S032_B005_K010_RC",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


def _make_binary_service_escrow_method() -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.60,
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        binary_escrow_floor=True,
    )
    hooks = factory()
    return BaselineMethod(
        name="CSEC_BINARY_SWITCH_R060_A080_G080",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


def _make_sla_cumulative_service_escrow_method() -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.80,
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
    )
    hooks = factory()
    return BaselineMethod(
        name="CSEC_Q080_A080_G080_S032_B005_K010_RC",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


def _make_binary_sla_service_escrow_method() -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.80,
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        binary_escrow_floor=True,
    )
    hooks = factory()
    return BaselineMethod(
        name="CSEC_BINARY_SWITCH_Q080_A080_G080_S032",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


def _make_act_first_sla_service_escrow_method() -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.80,
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        joint_act_verify=False,
    )
    hooks = factory()
    return BaselineMethod(
        name="CSEC_ACT_FIRST_Q080_A080_G080_S032_B005_K010_RC",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


def _make_cqsa_act_first_method() -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.80,
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        binary_escrow_floor=True,
        joint_act_verify=False,
        chance_qualified_service_anchor=True,
    )
    hooks = factory()
    return BaselineMethod(
        name="CSEC_CQSA_ACT_FIRST_Q080_A080_G080_S032_B005_K010_RC",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


def _make_cqsa_joint_method() -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.80,
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        binary_escrow_floor=True,
        joint_act_verify=True,
        chance_qualified_service_anchor=True,
    )
    hooks = factory()
    return BaselineMethod(
        name="CSEC_CQSA_JOINT_Q080_A080_G080_S032_B005_K010_RC",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


def _make_cvar_service_escrow_method() -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.60,
        service_fraction=0.60,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        escrow_risk_mode="dynamic_floor_cvar",
    )
    hooks = factory()
    return BaselineMethod(
        name="CSEC_CVAR_R060_G080_S032_B005_K010_RC",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


def _make_binary_cvar_service_escrow_method() -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.60,
        service_fraction=0.60,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        binary_escrow_floor=True,
        escrow_risk_mode="dynamic_floor_cvar",
    )
    hooks = factory()
    return BaselineMethod(
        name="CSEC_BINARY_CVAR_R060_G080_S032",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


def _make_postclosure_cvar_service_escrow_method() -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.60,
        service_fraction=0.60,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        escrow_risk_mode="postclosure_debt_cvar",
    )
    hooks = factory()
    return BaselineMethod(
        name="CSEC_PCVAR_R060_G080_S032_B005_K010_RC",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


def _make_binary_postclosure_cvar_service_escrow_method() -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.60,
        service_fraction=0.60,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        binary_escrow_floor=True,
        escrow_risk_mode="postclosure_debt_cvar",
    )
    hooks = factory()
    return BaselineMethod(
        name="CSEC_BINARY_PCVAR_R060_G080_S032",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


def _make_sla_postclosure_cvar_service_escrow_method() -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.80,
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        escrow_risk_mode="postclosure_debt_cvar",
    )
    hooks = factory()
    return BaselineMethod(
        name="CSEC_PCVAR_Q080_G080_S032_B005_K010_RC",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


def _make_binary_sla_postclosure_cvar_service_escrow_method(
) -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.80,
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        binary_escrow_floor=True,
        escrow_risk_mode="postclosure_debt_cvar",
    )
    hooks = factory()
    return BaselineMethod(
        name="CSEC_BINARY_PCVAR_Q080_G080_S032",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


def _make_anchor_qualified_postclosure_cvar_method() -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.80,
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        escrow_risk_mode="postclosure_anchor_qualified_cvar",
    )
    hooks = factory()
    return BaselineMethod(
        name="CSEC_AQ_PCVAR_Q080_G080_S032_B005_K010_RC",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


def _make_solvency_gated_commitment_method() -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.80,
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        pending_credit_mode="exact_lower_quantile",
        credit_reliability=0.80,
    )
    hooks = factory()
    return BaselineMethod(
        name="SGCC_Q080_A080_G080_S032_C080_EXACT",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


def _make_act_first_solvency_gated_commitment_method() -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.80,
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        joint_act_verify=False,
        pending_credit_mode="exact_lower_quantile",
        credit_reliability=0.80,
    )
    hooks = factory()
    return BaselineMethod(
        name="SGCC_ACT_FIRST_Q080_A080_G080_S032_C080_EXACT",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


def _make_composed_risk_solvency_method(
    *,
    action_reliability: float,
    credit_reliability: float,
) -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.80,
        service_fraction=0.80,
        reliability_target=action_reliability,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        joint_act_verify=False,
        pending_credit_mode="exact_lower_quantile",
        credit_reliability=credit_reliability,
    )
    hooks = factory()
    return BaselineMethod(
        name=(
            "SGCC_ACT_FIRST_Q080_A080_"
            f"G{int(round(100 * action_reliability)):03d}_S032_"
            f"C{int(round(100 * credit_reliability)):03d}_EXACT"
        ),
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


COMPOSED_RISK_SOLVENCY_METHODS = tuple(
    _make_composed_risk_solvency_method(
        action_reliability=action_reliability,
        credit_reliability=credit_reliability,
    )
    for action_reliability, credit_reliability in (
        (0.90, 0.80),
        (0.80, 0.90),
        (0.90, 0.90),
    )
)


def _make_exact_action_composed_risk_method(
    *,
    action_reliability: float,
    credit_reliability: float,
) -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.80,
        service_fraction=0.80,
        reliability_target=action_reliability,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        joint_act_verify=False,
        escrow_risk_mode="direct_floor_exact",
        pending_credit_mode="exact_lower_quantile",
        credit_reliability=credit_reliability,
        exact_action_certificate=True,
        exact_action_max_options=20,
    )
    hooks = factory()
    return BaselineMethod(
        name=(
            "SGCC_DF_ACT_FIRST_R080_"
            f"A{int(round(100 * action_reliability)):03d}_"
            f"C{int(round(100 * credit_reliability)):03d}_EXACT"
        ),
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


EXACT_ACTION_COMPOSED_RISK_METHODS = tuple(
    _make_exact_action_composed_risk_method(
        action_reliability=action_reliability,
        credit_reliability=credit_reliability,
    )
    for action_reliability, credit_reliability in (
        (0.80, 0.80),
        (0.90, 0.80),
        (0.80, 0.90),
        (0.90, 0.90),
        (0.85, 0.95),
        (0.95, 0.85),
    )
)


def _make_direct_floor_scenario_method() -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.80,
        service_fraction=0.80,
        reliability_target=0.90,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        joint_act_verify=False,
        escrow_risk_mode="direct_floor_pass_count",
        pending_credit_mode="exact_lower_quantile",
        credit_reliability=0.90,
    )
    hooks = factory()
    return BaselineMethod(
        name="SGCC_DF_SCENARIO_R080_A090_C090_S032",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


DIRECT_FLOOR_SCENARIO_METHODS = (
    _make_direct_floor_scenario_method(),
)


def _make_solvency_priced_commitment_method(
    *,
    gain: float,
    pending_credit_mode: str,
) -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.80,
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        pending_credit_mode=pending_credit_mode,
        credit_reliability=(
            0.80
            if pending_credit_mode == "exact_lower_quantile"
            else None
        ),
        solvency_price_gain=gain,
    )
    hooks = factory()
    mode = (
        "EXACT"
        if pending_credit_mode == "exact_lower_quantile"
        else "MEAN"
    )
    credit = "_C080" if mode == "EXACT" else ""
    return BaselineMethod(
        name=(
            f"SPCC_{mode}_ETA{int(round(100 * gain)):03d}_"
            f"Q080_A080_G080_S032{credit}"
        ),
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


SOLVENCY_PRICED_COMMITMENT_METHODS = tuple(
    _make_solvency_priced_commitment_method(
        gain=gain,
        pending_credit_mode=credit_mode,
    )
    for credit_mode in ("mean", "exact_lower_quantile")
    for gain in (0.25, 0.50, 1.00)
)


def _make_set_credit_drift_method(
    *,
    utility_weight: float,
    nonbankable_quadratic: bool = False,
    solver_mode: str = "enumeration",
) -> BaselineMethod:
    factory = make_cumulative_service_escrow_factory(
        cumulative_service_retention=0.80,
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
        joint_act_verify=False,
        pending_credit_mode="exact_lower_quantile",
        credit_reliability=0.80,
        exact_set_drift_utility_weight=utility_weight,
        exact_set_drift_max_options=(
            32 if solver_mode == "certificate_frontier" else 18
        ),
        exact_set_drift_nonbankable_quadratic=nonbankable_quadratic,
        exact_set_drift_solver_mode=solver_mode,
    )
    hooks = factory()
    return BaselineMethod(
        name=(
            (
                "CSDC_CDBB_"
                if solver_mode == "certificate_frontier"
                else "CSDC_"
                if nonbankable_quadratic
                else "SCDC_"
            )
            + f"U{int(round(100 * utility_weight)):03d}_"
            "Q080_A080_G080_S032_C080"
        ),
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


SET_CREDIT_DRIFT_METHODS = tuple(
    _make_set_credit_drift_method(utility_weight=utility_weight)
    for utility_weight in (0.25, 0.50, 1.00, 2.00, 4.00)
)

CAPPED_SOLVENCY_DRIFT_METHODS = tuple(
    _make_set_credit_drift_method(
        utility_weight=utility_weight,
        nonbankable_quadratic=True,
    )
    for utility_weight in (0.25, 0.50, 1.00, 2.00, 4.00)
)

CERTIFICATE_DOMINANCE_METHODS = tuple(
    _make_set_credit_drift_method(
        utility_weight=utility_weight,
        nonbankable_quadratic=True,
        solver_mode="certificate_frontier",
    )
    for utility_weight in (0.25, 0.50, 1.00, 2.00, 4.00)
)


CUMULATIVE_SERVICE_ESCROW_METHODS = (
    _make_cumulative_service_escrow_method(),
    _make_binary_service_escrow_method(),
    _make_sla_cumulative_service_escrow_method(),
    _make_binary_sla_service_escrow_method(),
    _make_act_first_sla_service_escrow_method(),
    _make_cqsa_act_first_method(),
    _make_cqsa_joint_method(),
    _make_cvar_service_escrow_method(),
    _make_binary_cvar_service_escrow_method(),
    _make_postclosure_cvar_service_escrow_method(),
    _make_binary_postclosure_cvar_service_escrow_method(),
    _make_sla_postclosure_cvar_service_escrow_method(),
    _make_binary_sla_postclosure_cvar_service_escrow_method(),
    _make_anchor_qualified_postclosure_cvar_method(),
    _make_solvency_gated_commitment_method(),
    _make_act_first_solvency_gated_commitment_method(),
    *COMPOSED_RISK_SOLVENCY_METHODS,
    *DIRECT_FLOOR_SCENARIO_METHODS,
    *EXACT_ACTION_COMPOSED_RISK_METHODS,
    *SOLVENCY_PRICED_COMMITMENT_METHODS,
    *SET_CREDIT_DRIFT_METHODS,
    *CAPPED_SOLVENCY_DRIFT_METHODS,
    *CERTIFICATE_DOMINANCE_METHODS,
)


def _make_hard_anchored_chance_commitment_method() -> BaselineMethod:
    factory = make_hard_anchored_chance_commitment_factory(
        hard_service_retention=0.60,
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
    )
    hooks = factory()
    return BaselineMethod(
        name="HACC_A060_G080_S032_B005_K010_RC",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


def _make_sla_hard_anchored_chance_commitment_method() -> BaselineMethod:
    factory = make_hard_anchored_chance_commitment_factory(
        hard_service_retention=0.80,
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
    )
    hooks = factory()
    return BaselineMethod(
        name="HACC_A080_G080_S032_B005_K010_RC",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


HARD_ANCHORED_CHANCE_COMMITMENT_METHODS = (
    _make_hard_anchored_chance_commitment_method(),
    _make_sla_hard_anchored_chance_commitment_method(),
)


def _make_service_preserving_chance_shield_method() -> BaselineMethod:
    factory = make_service_preserving_chance_shield_factory(
        hard_service_retention=0.60,
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.10,
        risk_gain=0.0,
        value_scale=12.0,
    )
    hooks = factory()
    return BaselineMethod(
        name="SPCS_A060_G080_S032_B010_K000_MI_EXACT",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


SERVICE_PRESERVING_CHANCE_SHIELD_METHODS = (
    _make_service_preserving_chance_shield_method(),
)


def _make_deadline_reliability_shield_method() -> BaselineMethod:
    factory = make_deadline_reliability_shield_factory(
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        verification_delay_penalty=0.0,
        value_scale=12.0,
    )
    hooks = factory()
    return BaselineMethod(
        name="DRCS_A080_G080_S032_B005_K010_RC",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


DEADLINE_RELIABILITY_SHIELD_METHODS = (
    _make_deadline_reliability_shield_method(),
)


def _make_backward_commitment_viability_method() -> BaselineMethod:
    factory = make_backward_commitment_viability_factory(
        service_fraction=0.80,
        reliability_target=0.80,
        scenario_count=32,
        risk_budget=0.05,
        risk_gain=0.10,
        value_scale=12.0,
    )
    hooks = factory()
    return BaselineMethod(
        name="BCVF_A080_G080_S032_B005_K010_RC",
        candidate_builder=hooks.candidate_builder,
        option_selector=hooks.option_selector,
        controller_factory=factory,
    )


BACKWARD_COMMITMENT_VIABILITY_METHODS = (
    _make_backward_commitment_viability_method(),
)
MPS_MPC_H7_EXACT_METHODS = tuple(
    BaselineMethod(
        name=(
            f"MPS_MPC_B{int(round(100 * budget)):03d}_"
            f"K{int(round(100 * gain)):03d}_H7_EXACT"
        ),
        candidate_builder=make_mps_mpc_builder(
            risk_budget=budget,
            dual_gain=gain,
            lookahead_slots=7,
        ),
        option_selector=exact_milp_selector,
    )
    for budget in RISK_BUDGET_GRID
    for gain in DUAL_GAIN_GRID
)
MPS_MPC_B010_K010_H7_EXACT = next(
    method
    for method in MPS_MPC_H7_EXACT_METHODS
    if method.name == "MPS_MPC_B010_K010_H7_EXACT"
)
CHANCE_ACT_EXACT_METHODS = tuple(
    BaselineMethod(
        name=(
            f"CHANCE_E{int(round(100 * epsilon)):03d}_EXACT"
        ),
        candidate_builder=make_chance_act_builder(epsilon),
        option_selector=exact_milp_selector,
    )
    for epsilon in CHANCE_RISK_GRID
)
ADAPTIVE_WINNER = next(
    row
    for row in ADAPTIVE_RISK_EXACT_METHODS
    if row.name == "ADAPT_B015_K010_EXACT"
)
# Final framework-default point selected by the frozen V17--V19 gate.
# ADAPTIVE_WINNER above is retained as the legacy V7/V8 development winner.
ADAPTIVE_FRAMEWORK_DEFAULT_EXACT = next(
    row
    for row in ADAPTIVE_RISK_EXACT_METHODS
    if row.name == "ADAPT_B010_K010_EXACT"
)
ADAPTIVE_WINNER_AGGREGATE = BaselineMethod(
    name="ADAPT_WINNER_AGG_BINDING_EXACT",
    candidate_builder=make_adaptive_risk_act_builder(
        risk_budget=0.15,
        dual_gain=0.10,
        state_mode="aggregate",
    ),
    option_selector=exact_milp_selector,
)
ADAPTIVE_WINNER_FRESHNESS_BLIND = BaselineMethod(
    name="ADAPT_WINNER_FRESHNESS_BLIND_EXACT",
    candidate_builder=make_adaptive_risk_act_builder(
        risk_budget=0.15,
        dual_gain=0.10,
        state_mode="freshness_blind",
    ),
    option_selector=exact_milp_selector,
)
ADAPTIVE_WINNER_NO_RELEASE = BaselineMethod(
    name="ADAPT_WINNER_NO_CONDITIONAL_RELEASE_EXACT",
    candidate_builder=ADAPTIVE_WINNER.candidate_builder,
    option_selector=exact_milp_selector,
    liability_mode=LiabilityResolutionMode.EXECUTE_ALL_BRANCHES,
)


def _lp_variant(method: BaselineMethod) -> BaselineMethod:
    """Use one policy's public scoring with the scalable LP selector."""

    if not method.name.endswith("_EXACT"):
        raise ValueError("LP variants require an _EXACT source method")
    return BaselineMethod(
        name=f"{method.name.removesuffix('_EXACT')}_LP",
        candidate_builder=method.candidate_builder,
        option_selector=r7b_default_selector,
        liability_mode=method.liability_mode,
    )


PROGRESS_LP = _lp_variant(PROGRESS_EXACT)
RISK_ACT_LP_METHODS = tuple(
    _lp_variant(method) for method in RISK_ACT_EXACT_METHODS
)
CHANCE_ACT_LP_METHODS = tuple(
    _lp_variant(method) for method in CHANCE_ACT_EXACT_METHODS
)
ADAPTIVE_WINNER_LP = _lp_variant(ADAPTIVE_WINNER)
ADAPTIVE_FRAMEWORK_DEFAULT_LP = _lp_variant(
    ADAPTIVE_FRAMEWORK_DEFAULT_EXACT
)
SELECTED_EXACT_REFERENCE = ADAPTIVE_FRAMEWORK_DEFAULT_EXACT
SELECTED_CONTROLLER = ADAPTIVE_FRAMEWORK_DEFAULT_LP
ADAPTIVE_WINNER_AGGREGATE_LP = _lp_variant(
    ADAPTIVE_WINNER_AGGREGATE
)
ADAPTIVE_WINNER_FRESHNESS_BLIND_LP = _lp_variant(
    ADAPTIVE_WINNER_FRESHNESS_BLIND
)
ADAPTIVE_WINNER_NO_RELEASE_LP = _lp_variant(
    ADAPTIVE_WINNER_NO_RELEASE
)
ADAPTIVE_RISK_LP_METHODS = tuple(
    _lp_variant(method) for method in ADAPTIVE_RISK_EXACT_METHODS
)
FULL_VOI_LP_METHODS = tuple(
    BaselineMethod(
        name=(
            f"FULLVOI_W{int(round(100 * risk_weight)):03d}_"
            f"D{int(round(100 * delay_penalty)):03d}_LP"
        ),
        candidate_builder=make_full_voi_builder(
            invalid_loss_weight=risk_weight,
            verification_delay_penalty=delay_penalty,
        ),
        option_selector=r7b_default_selector,
    )
    for risk_weight in FULL_VOI_RISK_GRID
    for delay_penalty in FULL_VOI_DELAY_GRID
)
ADAPTIVE_RECOURSE_LP_METHODS = tuple(
    BaselineMethod(
        name=(
            f"ARVOI_B{int(round(100 * budget)):03d}_"
            f"K{int(round(100 * gain)):03d}_"
            f"D{int(round(100 * delay_penalty)):03d}_LP"
        ),
        candidate_builder=make_adaptive_recourse_voi_builder(
            risk_budget=budget,
            dual_gain=gain,
            verification_delay_penalty=delay_penalty,
        ),
        option_selector=r7b_default_selector,
    )
    for budget in RISK_BUDGET_GRID
    for gain in DUAL_GAIN_GRID
    for delay_penalty in ADAPTIVE_RECOURSE_DELAY_GRID
)
ADAPTIVE_RECOURSE_L9_METHODS = tuple(
    next(
        method
        for method in ADAPTIVE_RECOURSE_LP_METHODS
        if method.name
        == (
            f"ARVOI_B{int(round(100 * budget)):03d}_"
            f"K{int(round(100 * gain)):03d}_"
            f"D{int(round(100 * delay_penalty)):03d}_LP"
        )
    )
    for budget, gain, delay_penalty in ADAPTIVE_RECOURSE_L9_POINTS
)
BLOCKED_RECOURSE_LP_METHODS = tuple(
    BaselineMethod(
        name=(
            f"ABRVOI_B{int(round(100 * budget)):03d}_"
            f"K{int(round(100 * gain)):03d}_"
            f"D{int(round(100 * delay_penalty)):03d}_LP"
        ),
        candidate_builder=make_adaptive_blocked_recourse_voi_builder(
            risk_budget=budget,
            dual_gain=gain,
            verification_delay_penalty=delay_penalty,
        ),
        option_selector=r7b_default_selector,
    )
    for budget in RISK_BUDGET_GRID
    for gain in DUAL_GAIN_GRID
    for delay_penalty in ADAPTIVE_RECOURSE_DELAY_GRID
)
BLOCKED_RECOURSE_L9_METHODS = tuple(
    next(
        method
        for method in BLOCKED_RECOURSE_LP_METHODS
        if method.name
        == (
            f"ABRVOI_B{int(round(100 * budget)):03d}_"
            f"K{int(round(100 * gain)):03d}_"
            f"D{int(round(100 * delay_penalty)):03d}_LP"
        )
    )
    for budget, gain, delay_penalty in ADAPTIVE_RECOURSE_L9_POINTS
)
NONDISPLACING_RECOURSE_METHODS = tuple(
    BaselineMethod(
        name=(
            f"NDRVOI_B{int(round(100 * budget)):03d}_"
            f"K{int(round(100 * gain)):03d}_"
            f"D{int(round(100 * delay_penalty)):03d}_RC"
        ),
        candidate_builder=make_non_displacing_recourse_builder(
            risk_budget=budget,
            dual_gain=gain,
            verification_delay_penalty=delay_penalty,
        ),
        option_selector=residual_recourse_selector,
    )
    for budget in RISK_BUDGET_GRID
    for gain in DUAL_GAIN_GRID
    for delay_penalty in ADAPTIVE_RECOURSE_DELAY_GRID
)
NONDISPLACING_RECOURSE_L9_METHODS = tuple(
    next(
        method
        for method in NONDISPLACING_RECOURSE_METHODS
        if method.name
        == (
            f"NDRVOI_B{int(round(100 * budget)):03d}_"
            f"K{int(round(100 * gain)):03d}_"
            f"D{int(round(100 * delay_penalty)):03d}_RC"
        )
    )
    for budget, gain, delay_penalty in ADAPTIVE_RECOURSE_L9_POINTS
)
V8_ADAPT_WINNER_EXACT = next(
    method
    for method in ADAPTIVE_RISK_EXACT_METHODS
    if method.name == "ADAPT_B015_K005_EXACT"
)
V8_ADAPT_WINNER_LP = next(
    method
    for method in ADAPTIVE_RISK_LP_METHODS
    if method.name == "ADAPT_B015_K005_LP"
)
V8_FULL_VOI_WINNER_LP = next(
    method
    for method in FULL_VOI_LP_METHODS
    if method.name == "FULLVOI_W000_D000_LP"
)
V8_ADAPT_AGGREGATE_LP = BaselineMethod(
    name="V8_ADAPT_AGG_BINDING_LP",
    candidate_builder=make_adaptive_risk_act_builder(
        risk_budget=0.15,
        dual_gain=0.05,
        state_mode="aggregate",
    ),
    option_selector=r7b_default_selector,
)
V8_ADAPT_FRESHNESS_BLIND_LP = BaselineMethod(
    name="V8_ADAPT_FRESHNESS_BLIND_LP",
    candidate_builder=make_adaptive_risk_act_builder(
        risk_budget=0.15,
        dual_gain=0.05,
        state_mode="freshness_blind",
    ),
    option_selector=r7b_default_selector,
)
V8_ADAPT_NO_RELEASE_LP = BaselineMethod(
    name="V8_ADAPT_NO_CONDITIONAL_RELEASE_LP",
    candidate_builder=V8_ADAPT_WINNER_LP.candidate_builder,
    option_selector=r7b_default_selector,
    liability_mode=LiabilityResolutionMode.EXECUTE_ALL_BRANCHES,
)


def baseline_methods() -> tuple[BaselineMethod, ...]:
    """Return the frozen protocol-order baseline registry."""

    return (
        R7B_LP,
        R7B_EXACT,
        ACT_ONLY_EXACT,
        PROGRESS_EXACT,
        VERIFY_FIRST_EXACT,
        AGGREGATE_BINDING_EXACT,
        NO_CONDITIONAL_RELEASE_EXACT,
    )


def candidate_controller_methods() -> tuple[BaselineMethod, ...]:
    """Frozen V3 selection suite with matched no-VERIFY comparators."""

    return (
        PROGRESS_EXACT,
        R7B_EXACT,
        *RISK_ACT_EXACT_METHODS,
        *RFVOI_EXACT_METHODS,
    )


def adaptive_controller_methods() -> tuple[BaselineMethod, ...]:
    """Frozen V4 adaptive-risk selection suite."""

    risk_zero = next(
        row
        for row in RISK_ACT_EXACT_METHODS
        if row.name == "RISK_ACT_R000_EXACT"
    )
    risk_quarter = next(
        row
        for row in RISK_ACT_EXACT_METHODS
        if row.name == "RISK_ACT_R025_EXACT"
    )
    return (
        PROGRESS_EXACT,
        risk_zero,
        risk_quarter,
        *ADAPTIVE_RISK_EXACT_METHODS,
    )


def final_holdout_methods() -> tuple[BaselineMethod, ...]:
    """Frozen primary holdout suite around the V4 winner."""

    return (
        ADAPTIVE_WINNER,
        PROGRESS_EXACT,
        R7B_EXACT,
        *RISK_ACT_EXACT_METHODS,
        *CHANCE_ACT_EXACT_METHODS,
        ADAPTIVE_WINNER_AGGREGATE,
        ADAPTIVE_WINNER_FRESHNESS_BLIND,
        ADAPTIVE_WINNER_NO_RELEASE,
    )


def final_lp_holdout_methods() -> tuple[BaselineMethod, ...]:
    """Frozen LP-alignment suite with the exact winner as an oracle."""

    return (
        ADAPTIVE_WINNER_LP,
        ADAPTIVE_WINNER,
        PROGRESS_LP,
        R7B_LP,
        *RISK_ACT_LP_METHODS,
        *CHANCE_ACT_LP_METHODS,
        ADAPTIVE_WINNER_AGGREGATE_LP,
        ADAPTIVE_WINNER_FRESHNESS_BLIND_LP,
        ADAPTIVE_WINNER_NO_RELEASE_LP,
    )


def fair_family_selection_methods() -> tuple[BaselineMethod, ...]:
    """Frozen V8 equal-budget adaptive/full-state selection suite."""

    return (
        *ADAPTIVE_RISK_LP_METHODS,
        *FULL_VOI_LP_METHODS,
        PROGRESS_LP,
    )


def fresh_family_holdout_methods() -> tuple[BaselineMethod, ...]:
    """Frozen V9 fresh comparison around both V8 family winners."""

    risk_quarter = next(
        method
        for method in RISK_ACT_LP_METHODS
        if method.name == "RISK_ACT_R025_LP"
    )
    risk_half = next(
        method
        for method in RISK_ACT_LP_METHODS
        if method.name == "RISK_ACT_R050_LP"
    )
    chance_four_tenths = next(
        method
        for method in CHANCE_ACT_LP_METHODS
        if method.name == "CHANCE_E040_LP"
    )
    previous_adaptive = next(
        method
        for method in ADAPTIVE_RISK_LP_METHODS
        if method.name == "ADAPT_B015_K010_LP"
    )
    return (
        V8_ADAPT_WINNER_LP,
        V8_FULL_VOI_WINNER_LP,
        PROGRESS_LP,
        R7B_LP,
        risk_quarter,
        risk_half,
        chance_four_tenths,
        previous_adaptive,
        V8_ADAPT_AGGREGATE_LP,
        V8_ADAPT_FRESHNESS_BLIND_LP,
        V8_ADAPT_NO_RELEASE_LP,
        V8_ADAPT_WINNER_EXACT,
    )


def primary_controller_selection_methods() -> tuple[BaselineMethod, ...]:
    """Return the matched-budget V11B family-selection suite."""

    return (
        *ADAPTIVE_RECOURSE_L9_METHODS,
        *ADAPTIVE_RISK_LP_METHODS,
        *FULL_VOI_LP_METHODS,
        *RISK_ACT_LP_METHODS,
        *CHANCE_ACT_LP_METHODS,
        R7B_LP,
        PROGRESS_LP,
    )


def blocked_recourse_selection_methods() -> tuple[BaselineMethod, ...]:
    """Return the matched-budget V12 blocked-recourse suite."""

    return (
        *BLOCKED_RECOURSE_L9_METHODS,
        *ADAPTIVE_RISK_LP_METHODS,
        *FULL_VOI_LP_METHODS,
        *RISK_ACT_LP_METHODS,
        *CHANCE_ACT_LP_METHODS,
        R7B_LP,
        PROGRESS_LP,
    )


def non_displacing_recourse_selection_methods(
) -> tuple[BaselineMethod, ...]:
    """Return the matched-budget V13 residual-recourse suite."""

    return (
        *NONDISPLACING_RECOURSE_L9_METHODS,
        *ADAPTIVE_RISK_LP_METHODS,
        *FULL_VOI_LP_METHODS,
        *RISK_ACT_LP_METHODS,
        *CHANCE_ACT_LP_METHODS,
        R7B_LP,
        PROGRESS_LP,
    )


def receding_control_methods() -> tuple[BaselineMethod, ...]:
    """Return the equal-budget public-state receding-control grid."""

    return MPS_MPC_H7_EXACT_METHODS


def service_anchored_controller_methods() -> tuple[BaselineMethod, ...]:
    """Return the frozen V25 service-anchored development grid."""

    return SERVICE_ANCHORED_EXACT_METHODS


def service_anchored_followup_methods() -> tuple[BaselineMethod, ...]:
    """Return the frozen V26 service/risk follow-up grid."""

    return SERVICE_ANCHORED_V26_EXACT_METHODS


def service_anchored_factorial_methods() -> tuple[BaselineMethod, ...]:
    """Return the frozen V27 anchor/debt factorial."""

    return SERVICE_ANCHORED_FACTORIAL_METHODS


def dual_liability_controller_methods() -> tuple[BaselineMethod, ...]:
    """Return the V29 drift-coupled dual-liability development grid."""

    return (
        DUAL_LIABILITY_EXACT_METHODS
        + DUAL_LIABILITY_V30_EXACT_METHODS
        + RECONCILED_LIABILITY_EXACT_METHODS
        + DEADLINE_LIABILITY_GUARD_METHODS
    )


def chance_viability_controller_methods() -> tuple[BaselineMethod, ...]:
    """Return the frozen V33 empirical chance-viability controller."""

    return (
        CHANCE_VIABILITY_COMMITMENT_METHODS
        + SCENARIO_VIABILITY_COMMITMENT_METHODS
    )


def cumulative_service_escrow_methods() -> tuple[BaselineMethod, ...]:
    """Return the one-shot V41 cumulative service-escrow controller."""

    return CUMULATIVE_SERVICE_ESCROW_METHODS


def hard_anchored_chance_commitment_methods() -> tuple[BaselineMethod, ...]:
    """Return the one-shot V37 hard-service/chance controller."""

    return HARD_ANCHORED_CHANCE_COMMITMENT_METHODS


def service_preserving_chance_shield_methods() -> tuple[BaselineMethod, ...]:
    """Return the one-shot V38 SACC-preserving chance shield."""

    return SERVICE_PRESERVING_CHANCE_SHIELD_METHODS


def deadline_reliability_shield_methods() -> tuple[BaselineMethod, ...]:
    """Return the V34 deadline-aware minimum-intervention shield."""

    return DEADLINE_RELIABILITY_SHIELD_METHODS


def backward_commitment_viability_methods() -> tuple[BaselineMethod, ...]:
    """Return the V35 backward commitment-viability filter."""

    return BACKWARD_COMMITMENT_VIABILITY_METHODS


def all_methods() -> tuple[BaselineMethod, ...]:
    """Return every registered method without duplicate names."""

    rows = (
        baseline_methods()
        + candidate_controller_methods()
        + adaptive_controller_methods()
        + final_holdout_methods()
        + final_lp_holdout_methods()
        + fair_family_selection_methods()
        + fresh_family_holdout_methods()
        + primary_controller_selection_methods()
        + blocked_recourse_selection_methods()
        + non_displacing_recourse_selection_methods()
        + receding_control_methods()
        + service_anchored_controller_methods()
        + service_anchored_followup_methods()
        + service_anchored_factorial_methods()
        + dual_liability_controller_methods()
        + chance_viability_controller_methods()
        + cumulative_service_escrow_methods()
        + hard_anchored_chance_commitment_methods()
        + service_preserving_chance_shield_methods()
        + deadline_reliability_shield_methods()
        + backward_commitment_viability_methods()
    )
    by_name = {row.name: row for row in rows}
    return tuple(by_name[name] for name in sorted(by_name))


# Backward-compatible aliases for the first development runner.
PolicyHooks = BaselineMethod
R7B_DEFAULT = R7B_LP
R7B_EXACT_MILP = R7B_EXACT
PROGRESS_GREEDY_EXACT = PROGRESS_EXACT
FAIR_POLICY_SUITE = baseline_methods()

# Compatibility for imports from the engineering pilot.
progress_greedy_builder = expected_progress_builder
