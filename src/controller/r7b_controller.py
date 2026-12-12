"""Framework-derived option construction using only public state."""

from __future__ import annotations

from math import ceil, exp

from .r7b_ledger import (
    envelope_feasible,
    instantiate_templates,
)
from .r7b_model import (
    CandidateOption,
    CertificateState,
    DecisionAction,
    Obligation,
    ObligationKind,
    ObligationState,
    ObligationTemplate,
    QueuePrices,
    RequestState,
    RequestStatus,
    Resource,
    RuntimeConfig,
)


_ACTION_ORDER = {
    DecisionAction.ACT: 0,
    DecisionAction.VERIFY: 1,
}


def queue_prices(
    obligations: tuple[Obligation, ...],
    *,
    action_used: int,
    config: RuntimeConfig,
) -> QueuePrices:
    active_network = sum(
        row.units_remaining
        for row in obligations
        if row.resource is Resource.NETWORK
        and row.state is ObligationState.ACTIVE
    )
    active_verifier = sum(
        row.units_remaining
        for row in obligations
        if row.resource is Resource.VERIFIER
        and row.state is ObligationState.ACTIVE
    )
    active_repair = sum(
        row.units_remaining
        for row in obligations
        if row.resource is Resource.REPAIR
        and row.state is ObligationState.ACTIVE
    )
    gains = config.controller
    return QueuePrices(
        network=gains.network_price_gain * active_network,
        verifier=gains.verifier_price_gain * active_verifier,
        action=gains.action_price_gain * action_used,
        repair=gains.repair_price_gain * active_repair,
    )


def _act_score(
    state: RequestState,
    *,
    slot: int,
    prices: QueuePrices,
    config: RuntimeConfig,
    forced_validity: float | None = None,
) -> tuple[float, float, float]:
    spec = state.spec
    safe_probability = (
        state.belief_valid(slot)
        if forced_validity is None
        else forced_validity
    )
    expected_rollback = (
        (1.0 - safe_probability) * spec.rollback_packet_units
    )
    expected_repair = (
        (1.0 - safe_probability) * spec.repair_units
    )
    expected_commitment = (
        spec.closure_packet_units
        + expected_rollback
        + expected_repair
    )
    utility = config.controller.utility_weight * (
        safe_probability * spec.value
        - config.controller.invalid_loss_weight
        * (1.0 - safe_probability)
        * spec.invalid_loss
    )
    resource_cost = (
        prices.network
        * (spec.closure_packet_units + expected_rollback)
        + prices.action * spec.action_units
        + prices.repair * expected_repair
    )
    return (
        utility - resource_cost,
        safe_probability,
        expected_commitment,
    )


def _act_templates(
    state: RequestState,
    *,
    slot: int,
) -> tuple[ObligationTemplate, ...]:
    spec = state.spec
    templates = [
        ObligationTemplate(
            resource=Resource.NETWORK,
            kind=ObligationKind.CLOSURE_PACKET,
            units=spec.closure_packet_units,
            release_slot=slot + spec.closure_release_delay_slots,
            deadline_slot=spec.closure_deadline,
        ),
    ]
    if spec.rollback_packet_units:
        templates.append(
            ObligationTemplate(
                resource=Resource.NETWORK,
                kind=ObligationKind.ROLLBACK_PACKET,
                units=spec.rollback_packet_units,
                release_slot=spec.closure_deadline + 1,
                deadline_slot=spec.rollback_deadline,
                potential=True,
            )
        )
    if spec.repair_units:
        templates.append(
            ObligationTemplate(
                resource=Resource.REPAIR,
                kind=ObligationKind.REPAIR_SERVICE,
                units=spec.repair_units,
                release_slot=spec.rollback_deadline + 1,
                deadline_slot=spec.repair_deadline,
                potential=True,
            )
        )
    return tuple(templates)


def _act_structurally_available(
    state: RequestState,
    *,
    slot: int,
    config: RuntimeConfig,
) -> bool:
    spec = state.spec
    if (
        slot > spec.latest_act_slot
        or spec.action_units > config.capacities.action_per_slot
        or (
            slot + spec.closure_release_delay_slots
            > spec.closure_deadline
        )
    ):
        return False
    obligations = instantiate_templates(
        request_id=spec.request_id,
        action_tag="INTRINSIC_ACT_CHECK",
        templates=_act_templates(state, slot=slot),
    )
    return envelope_feasible(
        obligations,
        capacities=config.capacities,
        current_slot=slot,
        horizon=config.horizon,
    )


def recourse_act_feasible(
    state: RequestState,
    obligations: tuple[Obligation, ...],
    *,
    decision_slot: int,
    act_slot: int,
    open_lineages: frozenset[str],
    config: RuntimeConfig,
) -> bool:
    """Return a current-state witness for a later ACT continuation.

    This is a conservative feasibility check, not a reservation: it adds the
    hypothetical future ACT liabilities to the current guaranteed ledger and
    asks whether the combined envelope can still be scheduled.
    """

    if state.spec.lineage_id in open_lineages:
        return False
    if not _act_structurally_available(
        state,
        slot=act_slot,
        config=config,
    ):
        return False
    hypothetical = instantiate_templates(
        request_id=state.spec.request_id,
        action_tag=f"RECOURSE_AT_{act_slot}",
        templates=_act_templates(state, slot=act_slot),
    )
    return envelope_feasible(
        obligations + hypothetical,
        capacities=config.capacities,
        current_slot=decision_slot,
        horizon=config.horizon,
    )


def _verify_templates(
    state: RequestState,
    *,
    slot: int,
    config: RuntimeConfig,
) -> tuple[tuple[ObligationTemplate, ...], int, int] | None:
    spec = state.spec
    verifier_slots = ceil(
        spec.verification_units
        / config.capacities.verifier_per_slot
    )
    response_slots = ceil(
        spec.verification_response_packet_units
        / config.capacities.network_per_slot
    )
    request_slots = ceil(
        spec.verification_packet_units
        / config.capacities.network_per_slot
    )

    request_deadline = slot + request_slots - 1
    verifier_release = request_deadline + 1
    verifier_deadline = verifier_release + verifier_slots - 1
    response_release = (
        verifier_deadline + spec.verification_inference_slots + 1
    )
    response_deadline = response_release + response_slots - 1
    predicted_observation_slot = response_deadline + 1
    if predicted_observation_slot > spec.latest_act_slot:
        return None

    templates = (
        ObligationTemplate(
            resource=Resource.NETWORK,
            kind=ObligationKind.VERIFY_PACKET,
            units=spec.verification_packet_units,
            release_slot=slot,
            deadline_slot=request_deadline,
        ),
        ObligationTemplate(
            resource=Resource.VERIFIER,
            kind=ObligationKind.VERIFY_SERVICE,
            units=spec.verification_units,
            release_slot=verifier_release,
            deadline_slot=verifier_deadline,
        ),
        ObligationTemplate(
            resource=Resource.NETWORK,
            kind=ObligationKind.VERIFY_RESPONSE_PACKET,
            units=spec.verification_response_packet_units,
            release_slot=response_release,
            deadline_slot=response_deadline,
        ),
    )
    sample_slot = response_release
    return templates, sample_slot, predicted_observation_slot


def build_candidates(
    requests: tuple[RequestState, ...],
    obligations: tuple[Obligation, ...],
    *,
    slot: int,
    action_used: int,
    config: RuntimeConfig,
) -> tuple[CandidateOption, ...]:
    prices = queue_prices(
        obligations,
        action_used=action_used,
        config=config,
    )
    rows: list[CandidateOption] = []
    for state in requests:
        if state.status is not RequestStatus.PENDING:
            continue
        spec = state.spec
        if slot > spec.latest_act_slot:
            continue
        if state.certificate is CertificateState.INVALID:
            continue

        act_score: float | None = None
        if _act_structurally_available(
            state,
            slot=slot,
            config=config,
        ):
            act_score, probability, commitment = _act_score(
                state,
                slot=slot,
                prices=prices,
                config=config,
            )
            rows.append(
                CandidateOption(
                    request_id=spec.request_id,
                    lineage_id=spec.lineage_id,
                    action=DecisionAction.ACT,
                    score=act_score,
                    action_units=spec.action_units,
                    templates=_act_templates(state, slot=slot),
                    predicted_validity=probability,
                    expected_commitment_work=commitment,
                    expected_safe_count=probability,
                    expected_safe_value=probability * spec.value,
                )
            )

        needs_verification = (
            state.certificate is CertificateState.UNKNOWN
            or (
                state.certificate is CertificateState.VALID
                and not state.certificate_fresh(slot)
            )
        )
        if needs_verification:
            verification = _verify_templates(
                state,
                slot=slot,
                config=config,
            )
            if verification is not None:
                (
                    templates,
                    sample_slot,
                    predicted_observation_slot,
                ) = verification
                if not _act_structurally_available(
                    state,
                    slot=predicted_observation_slot,
                    config=config,
                ):
                    continue
                validity_after_delivery = exp(
                    -spec.hazard_per_slot
                    * (
                        predicted_observation_slot
                        - sample_slot
                    )
                )
                post_score, _, _ = _act_score(
                    state,
                    slot=predicted_observation_slot,
                    prices=prices,
                    config=config,
                    forced_validity=validity_after_delivery,
                )
                probability = state.belief_valid(sample_slot)
                delay = predicted_observation_slot - slot
                verify_estimate = (
                    probability * max(0.0, post_score)
                    - prices.network
                    * (
                        spec.verification_packet_units
                        + spec.verification_response_packet_units
                    )
                    - prices.verifier * spec.verification_units
                    - config.controller.verification_delay_penalty * delay
                )
                continuation_baseline = max(0.0, act_score or 0.0)
                rows.append(
                    CandidateOption(
                        request_id=spec.request_id,
                        lineage_id=spec.lineage_id,
                        action=DecisionAction.VERIFY,
                        score=verify_estimate,
                        action_units=0,
                        templates=templates,
                        predicted_validity=probability,
                        expected_commitment_work=0.0,
                        expected_safe_count=0.0,
                        expected_safe_value=0.0,
                        continuation_baseline=continuation_baseline,
                        diagnostic_voi=(
                            verify_estimate - continuation_baseline
                        ),
                        recourse_act_slot=(
                            predicted_observation_slot
                        ),
                        recourse_action_units=spec.action_units,
                        recourse_templates=_act_templates(
                            state,
                            slot=predicted_observation_slot,
                        ),
                    )
                )
    return tuple(
        sorted(
            rows,
            key=lambda row: (
                row.request_id,
                _ACTION_ORDER[row.action],
            ),
        )
    )
