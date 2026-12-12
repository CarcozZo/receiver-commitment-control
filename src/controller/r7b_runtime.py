"""Causal multi-request runtime for the R7B development gate."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil
from time import perf_counter
from typing import Protocol

from .r7b_controller import build_candidates
from .r7b_hidden_world import HiddenWorld
from .r7b_ledger import (
    consume_allocations,
    current_service_plan,
    envelope_feasible,
    instantiate_templates,
    release_expired_best_effort,
    set_obligation_state,
)
from .r7b_model import (
    CandidateOption,
    CertificateState,
    DecisionAction,
    LiabilityResolutionMode,
    Obligation,
    ObligationKind,
    ObligationState,
    ObligationTemplate,
    RequestSpec,
    RequestState,
    RequestStatus,
    Resource,
    RuntimeConfig,
    ServiceClass,
)
from .r7b_optimizer import SelectionResult, select_options


class CandidateBuilder(Protocol):
    def __call__(
        self,
        requests: tuple[RequestState, ...],
        obligations: tuple[Obligation, ...],
        *,
        slot: int,
        action_used: int,
        config: RuntimeConfig,
    ) -> tuple[CandidateOption, ...]:
        ...


class OptionSelector(Protocol):
    def __call__(
        self,
        options: tuple[CandidateOption, ...],
        *,
        existing_obligations: tuple[Obligation, ...],
        open_lineages: frozenset[str],
        current_slot: int,
        config: RuntimeConfig,
        exact_max_requests: int,
    ) -> SelectionResult:
        ...


@dataclass(frozen=True, slots=True)
class RuntimeMetrics:
    safe_progress: float = 0.0
    unsafe_closures: int = 0
    expired_or_rejected: int = 0
    best_effort_drops: int = 0
    verification_decisions: int = 0
    act_decisions: int = 0
    network_service: int = 0
    verifier_service: int = 0
    repair_service: int = 0
    network_queue_area: int = 0
    verifier_queue_area: int = 0
    commitment_area: int = 0
    interface_bytes: int = 0
    envelope_violations: int = 0
    lp_surrogate_gap: float = 0.0
    static_scheduler_gap: float = 0.0
    static_slots: int = 0
    builder_seconds: float = 0.0
    selector_seconds: float = 0.0
    controller_seconds: float = 0.0
    service_anchor_slots: int = 0
    service_anchor_count: float = 0.0
    service_anchor_value: float = 0.0
    service_floor_count: float = 0.0
    service_floor_value: float = 0.0
    selected_expected_safe_count: float = 0.0
    selected_expected_safe_value: float = 0.0
    service_target_count: float = 0.0
    service_target_value: float = 0.0
    service_floor_violations: int = 0
    reliability_control_slots: int = 0
    reliability_shortfall_slots: int = 0
    reliability_changed_act_slots: int = 0
    reliability_unattainable_slots: int = 0
    reliability_intervention_edits: int = 0

    def add(self, **changes: float | int) -> RuntimeMetrics:
        values = {
            field: getattr(self, field)
            for field in self.__dataclass_fields__
        }
        for key, value in changes.items():
            values[key] += value
        return RuntimeMetrics(**values)


@dataclass(frozen=True, slots=True)
class SlotRecord:
    slot: int
    selected: tuple[tuple[str, str], ...]
    objective: float
    lp_upper_bound: float
    static_objective: float | None
    network_outstanding: int
    verifier_outstanding: int
    commitment_outstanding: int
    open_lineages: tuple[str, ...]
    envelope_feasible: bool
    builder_seconds: float
    selector_seconds: float
    controller_seconds: float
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


@dataclass(frozen=True, slots=True)
class VerificationPayload:
    request_id: str
    sample_slot: int
    valid_at_sample: bool


@dataclass(frozen=True, slots=True)
class RuntimeState:
    slot: int
    requests: tuple[RequestState, ...]
    obligations: tuple[Obligation, ...]
    metrics: RuntimeMetrics
    records: tuple[SlotRecord, ...] = ()
    verification_payloads: tuple[VerificationPayload, ...] = ()


def initial_state(
    specs: tuple[RequestSpec, ...],
    config: RuntimeConfig,
) -> RuntimeState:
    if len({row.request_id for row in specs}) != len(specs):
        raise ValueError("request identifiers must be unique")
    if any(row.repair_deadline >= config.horizon for row in specs):
        raise ValueError("all repair deadlines must lie inside the horizon")
    requests = tuple(
        RequestState(
            spec=row,
            status=RequestStatus.NOT_ARRIVED,
            receiver_visible_slot=None,
        )
        for row in sorted(specs, key=lambda item: item.request_id)
    )
    return RuntimeState(
        slot=0,
        requests=requests,
        obligations=(),
        metrics=RuntimeMetrics(),
    )


def _request_map(
    requests: tuple[RequestState, ...],
) -> dict[str, RequestState]:
    return {row.spec.request_id: row for row in requests}


def _replace_request(
    requests: dict[str, RequestState],
    state: RequestState,
) -> None:
    requests[state.spec.request_id] = state


def _open_lineages(
    requests: tuple[RequestState, ...],
    obligations: tuple[Obligation, ...],
) -> frozenset[str]:
    by_request = _request_map(requests)
    return frozenset(
        by_request[row.request_id].spec.lineage_id
        for row in obligations
        if row.outstanding
        and row.kind
        in {
            ObligationKind.CLOSURE_PACKET,
            ObligationKind.ROLLBACK_PACKET,
            ObligationKind.REPAIR_SERVICE,
        }
    )


def _activate_arrivals(
    state: RuntimeState,
    config: RuntimeConfig,
) -> tuple[
    tuple[RequestState, ...],
    tuple[Obligation, ...],
    RuntimeMetrics,
]:
    requests = _request_map(state.requests)
    obligations = list(state.obligations)
    metrics = state.metrics
    for row in state.requests:
        spec = row.spec
        if (
            row.status is RequestStatus.NOT_ARRIVED
            and spec.generation_slot == state.slot
        ):
            _replace_request(
                requests,
                replace(row, status=RequestStatus.INGRESS),
            )
            units = ceil(
                spec.interface_bytes
                / config.interface_bytes_per_network_unit
            )
            template = ObligationTemplate(
                resource=Resource.NETWORK,
                kind=ObligationKind.INTERFACE_PACKET,
                units=units,
                release_slot=state.slot,
                deadline_slot=spec.latest_act_slot - 1,
                service_class=ServiceClass.BEST_EFFORT,
            )
            obligations.extend(
                instantiate_templates(
                    request_id=spec.request_id,
                    action_tag="INGRESS",
                    templates=(template,),
                )
            )
            metrics = metrics.add(interface_bytes=spec.interface_bytes)
    return (
        tuple(sorted(requests.values(), key=lambda row: row.spec.request_id)),
        tuple(obligations),
        metrics,
    )


def _expire_requests_and_drop_traffic(
    requests: tuple[RequestState, ...],
    obligations: tuple[Obligation, ...],
    *,
    slot: int,
) -> tuple[
    tuple[RequestState, ...],
    tuple[Obligation, ...],
    int,
    int,
]:
    obligations, dropped = release_expired_best_effort(
        obligations,
        current_slot=slot,
    )
    output = []
    expired = 0
    for row in requests:
        should_expire = (
            row.status is RequestStatus.INGRESS
            and row.spec.request_id in dropped
        ) or (
            row.status in {
                RequestStatus.INGRESS,
                RequestStatus.PENDING,
            }
            and slot > row.spec.latest_act_slot
        )
        if should_expire:
            output.append(replace(row, status=RequestStatus.EXPIRED))
            expired += 1
        else:
            output.append(row)
    return tuple(output), obligations, expired, len(dropped)


def _apply_selection(
    requests: tuple[RequestState, ...],
    obligations: tuple[Obligation, ...],
    selection: SelectionResult,
    *,
    slot: int,
) -> tuple[
    tuple[RequestState, ...],
    tuple[Obligation, ...],
    int,
    int,
]:
    by_request = _request_map(requests)
    rows = list(obligations)
    verify_count = 0
    act_count = 0
    for option in selection.selected:
        state = by_request[option.request_id]
        if state.status is not RequestStatus.PENDING:
            raise RuntimeError("selected request is not pending")
        rows.extend(
            instantiate_templates(
                request_id=option.request_id,
                action_tag=option.action.value,
                templates=option.templates,
            )
        )
        if option.action is DecisionAction.ACT:
            act_count += 1
            by_request[option.request_id] = replace(
                state,
                status=RequestStatus.ACT_PENDING,
                acted_slot=slot,
                acted_predicted_validity=option.predicted_validity,
            )
        else:
            verify_count += 1
            by_request[option.request_id] = replace(
                state,
                status=RequestStatus.VERIFYING,
            )
    return (
        tuple(sorted(by_request.values(), key=lambda row: row.spec.request_id)),
        tuple(rows),
        verify_count,
        act_count,
    )


def _completed_kinds(
    before: tuple[Obligation, ...],
    after: tuple[Obligation, ...],
) -> tuple[Obligation, ...]:
    old = {row.obligation_id: row for row in before}
    return tuple(
        row
        for row in after
        if row.state is ObligationState.DONE
        and old[row.obligation_id].state is not ObligationState.DONE
    )


def _outstanding_kinds(
    obligations: tuple[Obligation, ...],
    *,
    request_id: str,
    kinds: frozenset[ObligationKind],
) -> frozenset[ObligationKind]:
    return frozenset(
        row.kind
        for row in obligations
        if row.request_id == request_id
        and row.kind in kinds
        and row.outstanding
    )


def _freeze_verification_payloads(
    requests: tuple[RequestState, ...],
    obligations: tuple[Obligation, ...],
    payloads: tuple[VerificationPayload, ...],
    hidden_world: HiddenWorld,
    *,
    slot: int,
) -> tuple[VerificationPayload, ...]:
    by_request = _request_map(requests)
    existing = {payload.request_id for payload in payloads}
    output = list(payloads)
    response_jobs = sorted(
        (
            row
            for row in obligations
            if row.outstanding
            and row.kind is ObligationKind.VERIFY_RESPONSE_PACKET
            and row.release_slot == slot
        ),
        key=lambda row: row.obligation_id,
    )
    for response in response_jobs:
        if response.request_id in existing:
            raise RuntimeError("duplicate verification payload")
        state = by_request[response.request_id]
        if state.status is not RequestStatus.VERIFYING:
            raise RuntimeError("verification payload in wrong request state")
        output.append(
            VerificationPayload(
                request_id=response.request_id,
                sample_slot=slot,
                valid_at_sample=hidden_world.valid_at(
                    response.request_id,
                    slot,
                ),
            )
        )
        existing.add(response.request_id)
    return tuple(
        sorted(output, key=lambda payload: payload.request_id)
    )


def _process_completions(
    requests: tuple[RequestState, ...],
    obligations: tuple[Obligation, ...],
    completed: tuple[Obligation, ...],
    verification_payloads: tuple[VerificationPayload, ...],
    hidden_world: HiddenWorld,
    *,
    slot: int,
    liability_mode: LiabilityResolutionMode,
) -> tuple[
    tuple[RequestState, ...],
    tuple[Obligation, ...],
    tuple[VerificationPayload, ...],
    float,
    int,
    int,
]:
    by_request = _request_map(requests)
    payload_by_request = {
        payload.request_id: payload
        for payload in verification_payloads
    }
    rows = obligations
    safe_progress = 0.0
    unsafe_closures = 0
    rejected = 0
    for obligation in completed:
        state = by_request[obligation.request_id]
        if obligation.kind is ObligationKind.INTERFACE_PACKET:
            if state.status is RequestStatus.INGRESS:
                by_request[state.spec.request_id] = replace(
                    state,
                    status=RequestStatus.PENDING,
                    receiver_visible_slot=(
                        slot
                        + 1
                        + state.spec.receiver_inference_slots
                    ),
                )
        elif obligation.kind is ObligationKind.VERIFY_RESPONSE_PACKET:
            if state.status is not RequestStatus.VERIFYING:
                raise RuntimeError("verification response in wrong state")
            try:
                payload = payload_by_request.pop(
                    state.spec.request_id
                )
            except KeyError as error:
                raise RuntimeError(
                    "verification response lacks frozen payload"
                ) from error
            observed_slot = slot + 1
            valid = payload.valid_at_sample
            certificate = (
                CertificateState.VALID
                if valid
                else CertificateState.INVALID
            )
            by_request[state.spec.request_id] = replace(
                state,
                status=(
                    RequestStatus.PENDING
                    if valid
                    else RequestStatus.REJECTED
                ),
                certificate=certificate,
                certificate_lineage_id=state.spec.lineage_id,
                certificate_source_version=state.spec.source_version,
                certificate_issued_slot=payload.sample_slot,
                certificate_observed_slot=observed_slot,
                certificate_expires_slot=(
                    payload.sample_slot
                    + state.spec.certificate_ttl_slots
                ),
            )
            if not valid:
                rejected += 1
        elif obligation.kind is ObligationKind.CLOSURE_PACKET:
            if state.status is not RequestStatus.ACT_PENDING:
                raise RuntimeError("closure completed in wrong state")
            if state.acted_slot is None:
                raise RuntimeError("action lacks commit slot")
            valid = hidden_world.valid_at(
                state.spec.request_id,
                state.acted_slot,
            )
            state = replace(state, closure_valid=valid)
            branch_kinds = _outstanding_kinds(
                rows,
                request_id=state.spec.request_id,
                kinds=frozenset(
                    {
                        ObligationKind.ROLLBACK_PACKET,
                        ObligationKind.REPAIR_SERVICE,
                    }
                ),
            )
            if valid:
                safe_progress += state.spec.value
                if (
                    liability_mode
                    is LiabilityResolutionMode.CONDITIONAL_RELEASE
                ):
                    by_request[state.spec.request_id] = replace(
                        state,
                        status=RequestStatus.CLOSED_SAFE,
                    )
                    if branch_kinds:
                        rows = set_obligation_state(
                            rows,
                            request_id=state.spec.request_id,
                            kinds=branch_kinds,
                            state=ObligationState.RELEASED,
                        )
                else:
                    if (
                        ObligationKind.ROLLBACK_PACKET
                        in branch_kinds
                    ):
                        by_request[state.spec.request_id] = replace(
                            state,
                            status=RequestStatus.ROLLING_BACK,
                        )
                        rows = set_obligation_state(
                            rows,
                            request_id=state.spec.request_id,
                            kinds=frozenset(
                                {ObligationKind.ROLLBACK_PACKET}
                            ),
                            state=ObligationState.ACTIVE,
                        )
                    elif (
                        ObligationKind.REPAIR_SERVICE in branch_kinds
                    ):
                        by_request[state.spec.request_id] = replace(
                            state,
                            status=RequestStatus.REPAIRING,
                        )
                        rows = set_obligation_state(
                            rows,
                            request_id=state.spec.request_id,
                            kinds=frozenset(
                                {ObligationKind.REPAIR_SERVICE}
                            ),
                            state=ObligationState.ACTIVE,
                        )
                    else:
                        by_request[state.spec.request_id] = replace(
                            state,
                            status=RequestStatus.CLOSED_SAFE,
                        )
            else:
                unsafe_closures += 1
                if ObligationKind.ROLLBACK_PACKET in branch_kinds:
                    by_request[state.spec.request_id] = replace(
                        state,
                        status=RequestStatus.ROLLING_BACK,
                    )
                    rows = set_obligation_state(
                        rows,
                        request_id=state.spec.request_id,
                        kinds=frozenset(
                            {ObligationKind.ROLLBACK_PACKET}
                        ),
                        state=ObligationState.ACTIVE,
                    )
                elif ObligationKind.REPAIR_SERVICE in branch_kinds:
                    by_request[state.spec.request_id] = replace(
                        state,
                        status=RequestStatus.REPAIRING,
                    )
                    rows = set_obligation_state(
                        rows,
                        request_id=state.spec.request_id,
                        kinds=frozenset(
                            {ObligationKind.REPAIR_SERVICE}
                        ),
                        state=ObligationState.ACTIVE,
                    )
                else:
                    by_request[state.spec.request_id] = replace(
                        state,
                        status=RequestStatus.CLOSED_UNSAFE,
                    )
        elif obligation.kind is ObligationKind.ROLLBACK_PACKET:
            if state.status is not RequestStatus.ROLLING_BACK:
                raise RuntimeError("rollback completed in wrong state")
            repair_kinds = _outstanding_kinds(
                rows,
                request_id=state.spec.request_id,
                kinds=frozenset({ObligationKind.REPAIR_SERVICE}),
            )
            if repair_kinds:
                by_request[state.spec.request_id] = replace(
                    state,
                    status=RequestStatus.REPAIRING,
                )
                rows = set_obligation_state(
                    rows,
                    request_id=state.spec.request_id,
                    kinds=repair_kinds,
                    state=ObligationState.ACTIVE,
                )
            else:
                by_request[state.spec.request_id] = replace(
                    state,
                    status=(
                        RequestStatus.CLOSED_SAFE
                        if state.closure_valid
                        else RequestStatus.CLOSED_UNSAFE
                    ),
                )
        elif obligation.kind is ObligationKind.REPAIR_SERVICE:
            if state.status is not RequestStatus.REPAIRING:
                raise RuntimeError("repair completed in wrong state")
            by_request[state.spec.request_id] = replace(
                state,
                status=(
                    RequestStatus.CLOSED_SAFE
                    if state.closure_valid
                    else RequestStatus.CLOSED_UNSAFE
                ),
            )
    return (
        tuple(sorted(by_request.values(), key=lambda row: row.spec.request_id)),
        rows,
        tuple(
            sorted(
                payload_by_request.values(),
                key=lambda payload: payload.request_id,
            )
        ),
        safe_progress,
        unsafe_closures,
        rejected,
    )


def _areas(
    obligations: tuple[Obligation, ...],
) -> tuple[int, int, int]:
    network_queue = sum(
        row.units_remaining
        for row in obligations
        if row.resource is Resource.NETWORK
        and row.state is ObligationState.ACTIVE
    )
    verifier_queue = sum(
        row.units_remaining
        for row in obligations
        if row.resource is Resource.VERIFIER
        and row.state is ObligationState.ACTIVE
    )
    commitment = sum(
        row.units_remaining
        for row in obligations
        if row.outstanding
        and row.kind
        in {
            ObligationKind.CLOSURE_PACKET,
            ObligationKind.ROLLBACK_PACKET,
            ObligationKind.REPAIR_SERVICE,
        }
    )
    return network_queue, verifier_queue, commitment


def step(
    state: RuntimeState,
    hidden_world: HiddenWorld,
    config: RuntimeConfig,
    *,
    candidate_builder: CandidateBuilder = build_candidates,
    option_selector: OptionSelector = select_options,
    liability_mode: LiabilityResolutionMode = (
        LiabilityResolutionMode.CONDITIONAL_RELEASE
    ),
) -> RuntimeState:
    if state.slot >= config.horizon:
        raise RuntimeError("cannot step beyond the horizon")

    requests, obligations, metrics = _activate_arrivals(state, config)
    requests, obligations, newly_expired, dropped = (
        _expire_requests_and_drop_traffic(
            requests,
            obligations,
            slot=state.slot,
        )
    )
    metrics = metrics.add(
        expired_or_rejected=newly_expired,
        best_effort_drops=dropped,
    )
    verification_payloads = _freeze_verification_payloads(
        requests,
        obligations,
        state.verification_payloads,
        hidden_world,
        slot=state.slot,
    )

    open_lineages = _open_lineages(requests, obligations)
    observable_requests = tuple(
        row
        for row in requests
        if row.receiver_visible_slot is not None
        and row.receiver_visible_slot <= state.slot
    )
    controller_start = perf_counter()
    builder_start = controller_start
    candidates = candidate_builder(
        observable_requests,
        obligations,
        slot=state.slot,
        action_used=0,
        config=config,
    )
    builder_seconds = perf_counter() - builder_start
    selector_start = perf_counter()
    selection = option_selector(
        candidates,
        existing_obligations=obligations,
        open_lineages=open_lineages,
        current_slot=state.slot,
        config=config,
        exact_max_requests=config.static_exact_max_requests,
    )
    selector_seconds = perf_counter() - selector_start
    controller_seconds = perf_counter() - controller_start
    requests, obligations, verify_count, act_count = _apply_selection(
        requests,
        obligations,
        selection,
        slot=state.slot,
    )

    before_feasible = envelope_feasible(
        obligations,
        capacities=config.capacities,
        current_slot=state.slot,
        horizon=config.horizon,
    )
    if not before_feasible:
        raise RuntimeError("controller admitted an infeasible envelope")

    network_area, verifier_area, commitment_area = _areas(obligations)
    plans = current_service_plan(
        obligations,
        capacities=config.capacities,
        current_slot=state.slot,
        horizon=config.horizon,
    )
    serviced = obligations
    service_totals = {}
    for resource in Resource:
        allocations = plans[resource]
        service_totals[resource] = sum(
            units for _, units in allocations
        )
        serviced = consume_allocations(serviced, allocations)

    completed = _completed_kinds(obligations, serviced)
    (
        requests,
        serviced,
        verification_payloads,
        safe_progress,
        unsafe_closures,
        newly_rejected,
    ) = _process_completions(
        requests,
        serviced,
        completed,
        verification_payloads,
        hidden_world,
        slot=state.slot,
        liability_mode=liability_mode,
    )

    next_slot = state.slot + 1
    after_feasible = True
    if next_slot < config.horizon:
        after_feasible = envelope_feasible(
            serviced,
            capacities=config.capacities,
            current_slot=next_slot,
            horizon=config.horizon,
        )
    if not after_feasible:
        raise RuntimeError("liability transition broke the envelope")

    metrics = metrics.add(
        safe_progress=safe_progress,
        unsafe_closures=unsafe_closures,
        expired_or_rejected=newly_rejected,
        verification_decisions=verify_count,
        act_decisions=act_count,
        network_service=service_totals[Resource.NETWORK],
        verifier_service=service_totals[Resource.VERIFIER],
        repair_service=service_totals[Resource.REPAIR],
        network_queue_area=network_area,
        verifier_queue_area=verifier_area,
        commitment_area=commitment_area,
        lp_surrogate_gap=selection.lp_surrogate_gap,
        static_scheduler_gap=selection.static_gap or 0.0,
        static_slots=int(selection.static_objective is not None),
        builder_seconds=builder_seconds,
        selector_seconds=selector_seconds,
        controller_seconds=controller_seconds,
        service_anchor_slots=int(
            selection.service_anchor_count is not None
        ),
        service_anchor_count=selection.service_anchor_count or 0.0,
        service_anchor_value=selection.service_anchor_value or 0.0,
        service_floor_count=selection.service_floor_count or 0.0,
        service_floor_value=selection.service_floor_value or 0.0,
        selected_expected_safe_count=(
            selection.selected_expected_safe_count or 0.0
        ),
        selected_expected_safe_value=(
            selection.selected_expected_safe_value or 0.0
        ),
        service_target_count=selection.service_target_count or 0.0,
        service_target_value=selection.service_target_value or 0.0,
        service_floor_violations=int(
            selection.service_floor_count is not None
            and (
                (selection.selected_expected_safe_count or 0.0)
                + 1e-7
                < (selection.service_floor_count or 0.0)
                or (selection.selected_expected_safe_value or 0.0)
                + 1e-7
                < (selection.service_floor_value or 0.0)
            )
        ),
        reliability_control_slots=int(
            selection.reliability_scenario_count is not None
        ),
        reliability_shortfall_slots=int(
            selection.reliability_attained_passes is not None
            and selection.reliability_required_passes is not None
            and (
                selection.reliability_attained_passes
                < selection.reliability_required_passes
            )
        ),
        reliability_changed_act_slots=int(
            selection.reliability_changed_act_selection is True
        ),
        reliability_unattainable_slots=int(
            selection.reliability_contract_attainable is False
        ),
        reliability_intervention_edits=(
            selection.reliability_intervention_distance or 0
        ),
    )
    record = SlotRecord(
        slot=state.slot,
        selected=tuple(
            (row.request_id, row.action.value)
            for row in selection.selected
        ),
        objective=selection.objective,
        lp_upper_bound=selection.lp_upper_bound,
        static_objective=selection.static_objective,
        network_outstanding=network_area,
        verifier_outstanding=verifier_area,
        commitment_outstanding=commitment_area,
        open_lineages=tuple(sorted(open_lineages)),
        envelope_feasible=before_feasible and after_feasible,
        builder_seconds=builder_seconds,
        selector_seconds=selector_seconds,
        controller_seconds=controller_seconds,
        service_anchor_count=selection.service_anchor_count,
        service_anchor_value=selection.service_anchor_value,
        service_floor_count=selection.service_floor_count,
        service_floor_value=selection.service_floor_value,
        selected_expected_safe_count=(
            selection.selected_expected_safe_count
        ),
        selected_expected_safe_value=(
            selection.selected_expected_safe_value
        ),
        service_target_count=selection.service_target_count,
        service_target_value=selection.service_target_value,
        service_debt_count_before=selection.service_debt_count_before,
        service_debt_count_after=selection.service_debt_count_after,
        service_debt_value_before=selection.service_debt_value_before,
        service_debt_value_after=selection.service_debt_value_after,
        service_value_scale=selection.service_value_scale,
        anticipated_unsafe_debt=selection.anticipated_unsafe_debt,
        reliability_scenario_count=selection.reliability_scenario_count,
        reliability_required_passes=selection.reliability_required_passes,
        reliability_attained_passes=selection.reliability_attained_passes,
        reliability_minimum_violations=(
            selection.reliability_minimum_violations
        ),
        reliability_violated_scenarios=(
            selection.reliability_violated_scenarios
        ),
        reliability_changed_act_selection=(
            selection.reliability_changed_act_selection
        ),
        reliability_contract_attainable=(
            selection.reliability_contract_attainable
        ),
        reliability_nominal_qualified=(
            selection.reliability_nominal_qualified
        ),
        reliability_nominal_attained_passes=(
            selection.reliability_nominal_attained_passes
        ),
        reliability_nominal_violated_scenarios=(
            selection.reliability_nominal_violated_scenarios
        ),
        reliability_intervention_distance=(
            selection.reliability_intervention_distance
        ),
        reliability_due_reference_count=(
            selection.reliability_due_reference_count
        ),
        reliability_unconstrained_act_requests=(
            selection.reliability_unconstrained_act_requests
        ),
        reliability_required_count_by_scenario=(
            selection.reliability_required_count_by_scenario
        ),
        reliability_required_value_by_scenario=(
            selection.reliability_required_value_by_scenario
        ),
        reliability_selected_count_by_scenario=(
            selection.reliability_selected_count_by_scenario
        ),
        reliability_selected_value_by_scenario=(
            selection.reliability_selected_value_by_scenario
        ),
        reliability_nominal_count_by_scenario=(
            selection.reliability_nominal_count_by_scenario
        ),
        reliability_nominal_value_by_scenario=(
            selection.reliability_nominal_value_by_scenario
        ),
        nominal_expected_safe_count=(
            selection.nominal_expected_safe_count
        ),
        nominal_expected_safe_value=(
            selection.nominal_expected_safe_value
        ),
        nominal_expected_invalid_liability=(
            selection.nominal_expected_invalid_liability
        ),
        selected_expected_invalid_liability=(
            selection.selected_expected_invalid_liability
        ),
        viability_mode=selection.viability_mode,
        viability_nominal_minimum_violations=(
            selection.viability_nominal_minimum_violations
        ),
        viability_selected_schedule=(
            selection.viability_selected_schedule
        ),
        viability_future_option_count=(
            selection.viability_future_option_count
        ),
        viability_deadline_count=selection.viability_deadline_count,
        viability_historical_violations=(
            selection.viability_historical_violations
        ),
        service_escrow_mode=selection.service_escrow_mode,
        service_reference_count_before=(
            selection.service_reference_count_before
        ),
        service_reference_value_before=(
            selection.service_reference_value_before
        ),
        service_reference_count_after=(
            selection.service_reference_count_after
        ),
        service_reference_value_after=(
            selection.service_reference_value_after
        ),
        service_reference_increment_count=(
            selection.service_reference_increment_count
        ),
        service_reference_increment_value=(
            selection.service_reference_increment_value
        ),
        service_repayment_anchor_count=(
            selection.service_repayment_anchor_count
        ),
        service_repayment_anchor_value=(
            selection.service_repayment_anchor_value
        ),
        service_realized_safe_count=(
            selection.service_realized_safe_count
        ),
        service_realized_safe_value=(
            selection.service_realized_safe_value
        ),
        service_pending_credit_count=(
            selection.service_pending_credit_count
        ),
        service_pending_credit_value=(
            selection.service_pending_credit_value
        ),
        service_pending_mean_count=(
            selection.service_pending_mean_count
        ),
        service_pending_mean_value=(
            selection.service_pending_mean_value
        ),
        service_pending_variance_count=(
            selection.service_pending_variance_count
        ),
        service_pending_variance_value=(
            selection.service_pending_variance_value
        ),
        service_pending_backed_count=(
            selection.service_pending_backed_count
        ),
        service_pending_backed_value=(
            selection.service_pending_backed_value
        ),
        service_pending_item_count=(
            selection.service_pending_item_count
        ),
        service_credit_mode=selection.service_credit_mode,
        service_credit_reliability=(
            selection.service_credit_reliability
        ),
        service_credit_tail_budget=(
            selection.service_credit_tail_budget
        ),
        service_solvency_price_gain=(
            selection.service_solvency_price_gain
        ),
        service_solvency_deficit_count=(
            selection.service_solvency_deficit_count
        ),
        service_solvency_deficit_value=(
            selection.service_solvency_deficit_value
        ),
        service_solvency_selected_bonus=(
            selection.service_solvency_selected_bonus
        ),
        service_set_drift_utility_weight=(
            selection.service_set_drift_utility_weight
        ),
        service_set_drift_active=(
            selection.service_set_drift_active
        ),
        service_set_drift_objective=(
            selection.service_set_drift_objective
        ),
        service_set_drift_reward=(
            selection.service_set_drift_reward
        ),
        service_set_credit_gain_count=(
            selection.service_set_credit_gain_count
        ),
        service_set_credit_gain_value=(
            selection.service_set_credit_gain_value
        ),
        service_set_drift_enumerated_subsets=(
            selection.service_set_drift_enumerated_subsets
        ),
        service_set_drift_resource_feasible_subsets=(
            selection.service_set_drift_resource_feasible_subsets
        ),
        service_set_drift_admissible_subsets=(
            selection.service_set_drift_admissible_subsets
        ),
        service_set_drift_solver_mode=(
            selection.service_set_drift_solver_mode
        ),
        service_set_drift_explored_nodes=(
            selection.service_set_drift_explored_nodes
        ),
        service_set_drift_bound_pruned_nodes=(
            selection.service_set_drift_bound_pruned_nodes
        ),
        service_set_drift_feasibility_pruned_nodes=(
            selection.service_set_drift_feasibility_pruned_nodes
        ),
        service_set_drift_dominance_pruned_nodes=(
            selection.service_set_drift_dominance_pruned_nodes
        ),
        service_set_drift_certificate_evaluations=(
            selection.service_set_drift_certificate_evaluations
        ),
        service_headroom_count_before=(
            selection.service_headroom_count_before
        ),
        service_headroom_value_before=(
            selection.service_headroom_value_before
        ),
        service_headroom_count_after=(
            selection.service_headroom_count_after
        ),
        service_headroom_value_after=(
            selection.service_headroom_value_after
        ),
        service_requested_floor_count=(
            selection.service_requested_floor_count
        ),
        service_requested_floor_value=(
            selection.service_requested_floor_value
        ),
        service_action_certificate_reliability=(
            selection.service_action_certificate_reliability
        ),
        service_action_backed_count=(
            selection.service_action_backed_count
        ),
        service_action_backed_value=(
            selection.service_action_backed_value
        ),
        service_action_requested_joint_probability=(
            selection.service_action_requested_joint_probability
        ),
        service_action_certified_joint_probability=(
            selection.service_action_certified_joint_probability
        ),
        service_action_numerical_mass_error=(
            selection.service_action_numerical_mass_error
        ),
        service_action_certificate_qualified=(
            selection.service_action_certificate_qualified
        ),
        service_action_service_scale=(
            selection.service_action_service_scale
        ),
        service_unattainable_deficit_count=(
            selection.service_unattainable_deficit_count
        ),
        service_unattainable_deficit_value=(
            selection.service_unattainable_deficit_value
        ),
        service_action_enumerated_subsets=(
            selection.service_action_enumerated_subsets
        ),
        service_action_resource_feasible_subsets=(
            selection.service_action_resource_feasible_subsets
        ),
        service_residual_insolvency_count=(
            selection.service_residual_insolvency_count
        ),
        service_residual_insolvency_value=(
            selection.service_residual_insolvency_value
        ),
        service_negative_correction_count=(
            selection.service_negative_correction_count
        ),
        service_negative_correction_value=(
            selection.service_negative_correction_value
        ),
        service_escrow_scenario_mode=(
            selection.service_escrow_scenario_mode
        ),
        service_escrow_shortfall_normalizer_count=(
            selection.service_escrow_shortfall_normalizer_count
        ),
        service_escrow_shortfall_normalizer_value=(
            selection.service_escrow_shortfall_normalizer_value
        ),
        service_escrow_cvar_confidence=(
            selection.service_escrow_cvar_confidence
        ),
        service_escrow_cvar_optimum=(
            selection.service_escrow_cvar_optimum
        ),
        service_escrow_cvar_selected=(
            selection.service_escrow_cvar_selected
        ),
        service_escrow_cvar_enforced_cap=(
            selection.service_escrow_cvar_enforced_cap
        ),
        service_escrow_cvar_eta=selection.service_escrow_cvar_eta,
        service_escrow_scenario_losses=(
            selection.service_escrow_scenario_losses
        ),
        service_escrow_tail_excesses=(
            selection.service_escrow_tail_excesses
        ),
        service_escrow_utility_optimum=(
            selection.service_escrow_utility_optimum
        ),
        service_escrow_postclosure_end_slot=(
            selection.service_escrow_postclosure_end_slot
        ),
        service_escrow_postclosure_pending_count=(
            selection.service_escrow_postclosure_pending_count
        ),
        service_escrow_postclosure_target_count=(
            selection.service_escrow_postclosure_target_count
        ),
        service_escrow_postclosure_target_value=(
            selection.service_escrow_postclosure_target_value
        ),
        service_escrow_hidden_truth_used=(
            selection.service_escrow_hidden_truth_used
        ),
        service_escrow_future_arrivals_simulated=(
            selection.service_escrow_future_arrivals_simulated
        ),
        service_escrow_anchor_cvar=(
            selection.service_escrow_anchor_cvar
        ),
        service_escrow_anchor_utility=(
            selection.service_escrow_anchor_utility
        ),
        service_escrow_anchor_floor_count=(
            selection.service_escrow_anchor_floor_count
        ),
        service_escrow_anchor_floor_value=(
            selection.service_escrow_anchor_floor_value
        ),
        service_anchor_chance_qualified=(
            selection.service_anchor_chance_qualified
        ),
        service_anchor_attained_passes=(
            selection.service_anchor_attained_passes
        ),
        service_anchor_minimum_violations=(
            selection.service_anchor_minimum_violations
        ),
        residual_verify_preserved_act=(
            selection.residual_verify_preserved_act
        ),
    )
    return RuntimeState(
        slot=next_slot,
        requests=requests,
        obligations=serviced,
        metrics=metrics,
        records=state.records + (record,),
        verification_payloads=verification_payloads,
    )


def run_episode(
    specs: tuple[RequestSpec, ...],
    hidden_world: HiddenWorld,
    config: RuntimeConfig,
    *,
    candidate_builder: CandidateBuilder = build_candidates,
    option_selector: OptionSelector = select_options,
    liability_mode: LiabilityResolutionMode = (
        LiabilityResolutionMode.CONDITIONAL_RELEASE
    ),
) -> RuntimeState:
    request_ids = frozenset(spec.request_id for spec in specs)
    if hidden_world.request_ids() != request_ids:
        raise ValueError("hidden world must cover exactly the public requests")
    state = initial_state(specs, config)
    while state.slot < config.horizon:
        state = step(
            state,
            hidden_world,
            config,
            candidate_builder=candidate_builder,
            option_selector=option_selector,
            liability_mode=liability_mode,
        )
    if any(row.outstanding for row in state.obligations):
        raise RuntimeError("terminal liability remains after drain horizon")
    if state.verification_payloads:
        raise RuntimeError("terminal verification payload remains")
    if any(not row.terminal for row in state.requests):
        raise RuntimeError("nonterminal request remains after drain horizon")
    return state
