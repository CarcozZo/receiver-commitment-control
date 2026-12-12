"""Frozen development scenarios and metric definitions for R7B baselines."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from math import exp
from random import Random

from .r7b_hidden_world import HiddenRequestPath, HiddenWorld
from .r7b_model import (
    CertificateState,
    RequestSpec,
    RequestStatus,
    ResourceCapacities,
    RuntimeConfig,
)
from .r7b_runtime import RuntimeState


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    name: str
    generation_slots: int
    requests_per_slot: int
    decision_slack: int
    horizon: int
    capacities: ResourceCapacities
    verification_inference_slots: int
    high_quality: float
    low_quality: float
    hazard_per_slot: float
    interface_bytes_base: int
    receiver_inference_slots: int = 0
    zero_contingent_work: bool = False
    shuffle_public_binding: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("scenario name is required")
        positive = (
            self.generation_slots,
            self.requests_per_slot,
            self.decision_slack,
            self.horizon,
            self.interface_bytes_base,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("scenario counts and horizon must be positive")
        if (
            self.receiver_inference_slots < 0
            or self.verification_inference_slots < 0
        ):
            raise ValueError("inference delays must be nonnegative")
        if not 0.0 < self.low_quality <= self.high_quality < 1.0:
            raise ValueError("quality classes must be ordered in (0, 1)")
        if self.hazard_per_slot < 0.0:
            raise ValueError("hazard must be nonnegative")
        latest_generation = self.generation_slots - 1
        latest_repair = latest_generation + self.decision_slack + 6
        if latest_repair >= self.horizon:
            raise ValueError("scenario horizon does not include repair drain")
        minimum_slack = max(
            self.verification_inference_slots + 4,
            self.receiver_inference_slots + 1,
        )
        if self.decision_slack < minimum_slack:
            raise ValueError(
                "decision window cannot expose and process the request"
            )


@dataclass(frozen=True, slots=True)
class EpisodeInput:
    scenario: ScenarioSpec
    seed: int
    requests: tuple[RequestSpec, ...]
    hidden_world: HiddenWorld
    runtime: RuntimeConfig
    digest_sha256: str


@dataclass(frozen=True, slots=True)
class EpisodeMetrics:
    request_count: int
    safe_count: int
    unsafe_count: int
    expired_or_rejected_count: int
    verification_rejection_count: int
    expired_unknown_certificate_count: int
    expired_valid_certificate_count: int
    valid_certificate_count: int
    acted_after_valid_certificate_count: int
    valid_certificate_act_conversion_rate: float | None
    act_count: int
    verify_count: int
    safe_completion_rate: float
    weighted_safe_completion_rate: float
    unsafe_action_rate: float | None
    unsafe_closure_rate_per_request: float
    task_outcome_value: float
    network_utilization: float
    verifier_utilization: float
    repair_utilization: float
    commitment_area_per_request: float
    network_units_per_safe_value: float | None
    commitment_area_per_safe_value: float | None
    best_effort_drop_rate: float
    mean_lp_surrogate_gap: float
    max_lp_surrogate_gap: float
    mean_static_scheduler_gap: float
    max_static_scheduler_gap: float
    max_relative_static_scheduler_gap: float
    max_selector_seconds: float
    envelope_violations: int
    terminal_and_drained: bool
    expected_safe_count_retention: float | None = None
    expected_safe_value_retention: float | None = None
    service_floor_violations: int = 0
    service_target_count: float = 0.0
    service_target_value: float = 0.0
    final_service_count_debt: float = 0.0
    max_service_count_debt: float = 0.0
    final_normalized_service_value_debt: float = 0.0
    max_normalized_service_value_debt: float = 0.0
    max_anticipated_unsafe_debt: float = 0.0
    reliability_control_slots: int = 0
    reliability_shortfall_slots: int = 0
    reliability_changed_act_slots: int = 0
    reliability_unattainable_slots: int = 0
    reliability_intervention_edits: int = 0
    max_reliability_minimum_violations: int = 0
    max_builder_seconds: float = 0.0
    max_controller_seconds: float = 0.0


def frozen_scenarios() -> tuple[ScenarioSpec, ...]:
    return (
        ScenarioSpec(
            name="balanced",
            generation_slots=12,
            requests_per_slot=5,
            decision_slack=7,
            horizon=26,
            capacities=ResourceCapacities(7, 3, 4, 3),
            verification_inference_slots=1,
            high_quality=0.90,
            low_quality=0.55,
            hazard_per_slot=0.04,
            interface_bytes_base=48,
        ),
        ScenarioSpec(
            name="network_scarcity",
            generation_slots=12,
            requests_per_slot=6,
            decision_slack=7,
            horizon=26,
            capacities=ResourceCapacities(4, 3, 4, 3),
            verification_inference_slots=1,
            high_quality=0.90,
            low_quality=0.55,
            hazard_per_slot=0.04,
            interface_bytes_base=72,
        ),
        ScenarioSpec(
            name="delayed_verification",
            generation_slots=10,
            requests_per_slot=5,
            decision_slack=8,
            horizon=25,
            capacities=ResourceCapacities(7, 2, 4, 3),
            verification_inference_slots=3,
            high_quality=0.90,
            low_quality=0.55,
            hazard_per_slot=0.06,
            interface_bytes_base=48,
        ),
        ScenarioSpec(
            name="stale_burst",
            generation_slots=8,
            requests_per_slot=8,
            decision_slack=7,
            horizon=22,
            capacities=ResourceCapacities(6, 3, 4, 3),
            verification_inference_slots=1,
            high_quality=0.85,
            low_quality=0.45,
            hazard_per_slot=0.16,
            interface_bytes_base=64,
        ),
    )


def negative_control_scenarios() -> tuple[ScenarioSpec, ...]:
    base = frozen_scenarios()[0]
    equal_quality = (base.high_quality + base.low_quality) / 2.0
    return (
        replace(
            base,
            name="control_ample_capacity",
            capacities=ResourceCapacities(24, 12, 12, 12),
        ),
        replace(
            base,
            name="control_zero_inference_delay",
            verification_inference_slots=0,
        ),
        replace(
            base,
            name="control_zero_hazard",
            hazard_per_slot=0.0,
        ),
        replace(
            base,
            name="control_no_contingent_work",
            zero_contingent_work=True,
        ),
        replace(
            base,
            name="control_equal_quality",
            high_quality=equal_quality,
            low_quality=equal_quality,
        ),
        replace(
            base,
            name="control_shuffled_binding",
            shuffle_public_binding=True,
        ),
    )


def receiver_inference_stress_scenarios() -> tuple[ScenarioSpec, ...]:
    """Return real-trace-calibrated receiver-inference stress cells.

    One scheduling slot represents 1.5 seconds.  The 2/3/4/6-slot cells
    are rounded-up versions of the frozen real-LLM p25/median/p75/p95
    receiver-inference measurements; the zero-delay cell is the mechanism
    control.  Every cell keeps the same request, capacity, and hazard model
    within its parent scenario.
    """

    profiles = (
        ("rxinf_0", 0),
        ("rxinf_p25", 2),
        ("rxinf_p50", 3),
        ("rxinf_p75", 4),
        ("rxinf_p95", 6),
    )
    primary_bases = tuple(
        scenario
        for scenario in frozen_scenarios()
        if scenario.name
        in {
            "balanced",
            "network_scarcity",
            "delayed_verification",
        }
    )
    balanced = next(
        scenario
        for scenario in primary_bases
        if scenario.name == "balanced"
    )
    bases = primary_bases + (
        replace(
            balanced,
            name="balanced_nohazard",
            hazard_per_slot=0.0,
        ),
    )
    rows = []
    decision_slack = 10
    for base in bases:
        latest_generation = base.generation_slots - 1
        horizon = latest_generation + decision_slack + 8
        for label, delay_slots in profiles:
            rows.append(
                replace(
                    base,
                    name=f"{base.name}_{label}",
                    decision_slack=decision_slack,
                    horizon=horizon,
                    receiver_inference_slots=delay_slots,
                )
            )
    return tuple(rows)


def _sample_invalidation_slot(
    rng: Random,
    *,
    generation_slot: int,
    initial_quality: float,
    hazard_per_slot: float,
    horizon: int,
) -> int:
    if rng.random() > initial_quality:
        return generation_slot
    survival = exp(-hazard_per_slot)
    for slot in range(generation_slot + 1, horizon + 1):
        if rng.random() > survival:
            return slot
    return horizon + 1


def _digest_input(
    scenario: ScenarioSpec,
    requests: tuple[RequestSpec, ...],
    hidden_world: HiddenWorld,
    runtime: RuntimeConfig,
) -> str:
    payload = {
        "scenario": asdict(scenario),
        "requests": [asdict(row) for row in requests],
        "runtime": asdict(runtime),
        "hidden_world": [
            asdict(path) for path in hidden_world.paths
        ],
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def generate_episode(
    scenario: ScenarioSpec,
    *,
    seed: int,
) -> EpisodeInput:
    hidden_rng = Random(seed)
    lineage_rng = Random(seed ^ 0x31A7B)
    requests: list[RequestSpec] = []
    hidden_paths: list[HiddenRequestPath] = []
    total_requests = (
        scenario.generation_slots * scenario.requests_per_slot
    )
    lineage_count = (total_requests + 1) // 2
    high_count = (lineage_count + 1) // 2
    latent_high = [True] * high_count + [False] * (
        lineage_count - high_count
    )
    lineage_rng.shuffle(latent_high)
    public_high = list(latent_high)
    if scenario.shuffle_public_binding:
        public_rng = Random(seed ^ 0xB1D1A6)
        public_rng.shuffle(public_high)
    request_index = 0
    for generation_slot in range(scenario.generation_slots):
        for within_slot in range(scenario.requests_per_slot):
            lineage_index = request_index // 2
            source_version = request_index % 2 + 1
            latent_quality = (
                scenario.high_quality
                if latent_high[lineage_index]
                else scenario.low_quality
            )
            public_quality = (
                scenario.high_quality
                if public_high[lineage_index]
                else scenario.low_quality
            )
            latest_act = generation_slot + scenario.decision_slack
            closure_deadline = latest_act + 2
            rollback_deadline = closure_deadline + 2
            repair_deadline = rollback_deadline + 2
            request_id = (
                f"{scenario.name}-"
                f"t{generation_slot:02d}-{within_slot:02d}"
            )
            value = float(8 + 2 * (request_index % 3))
            invalid_loss = float(12 + 4 * (request_index % 3))
            request = RequestSpec(
                request_id=request_id,
                lineage_id=f"{scenario.name}-lineage-{lineage_index:03d}",
                source_version=source_version,
                generation_slot=generation_slot,
                latest_act_slot=latest_act,
                closure_deadline=closure_deadline,
                rollback_deadline=rollback_deadline,
                repair_deadline=repair_deadline,
                value=value,
                invalid_loss=invalid_loss,
                hazard_per_slot=scenario.hazard_per_slot,
                lineage_quality=public_quality,
                receiver_inference_slots=(
                    scenario.receiver_inference_slots
                ),
                action_units=1 + int(request_index % 11 == 0),
                closure_packet_units=1 + int(request_index % 7 == 0),
                rollback_packet_units=(
                    0
                    if scenario.zero_contingent_work
                    else 1 + int(request_index % 5 == 0)
                ),
                repair_units=(
                    0
                    if scenario.zero_contingent_work
                    else 1 + int(request_index % 6 == 0)
                ),
                verification_inference_slots=(
                    scenario.verification_inference_slots
                ),
                interface_bytes=(
                    scenario.interface_bytes_base
                    + 16 * (request_index % 3)
                ),
            )
            invalidation_slot = _sample_invalidation_slot(
                hidden_rng,
                generation_slot=generation_slot,
                initial_quality=latent_quality,
                hazard_per_slot=scenario.hazard_per_slot,
                horizon=scenario.horizon,
            )
            requests.append(request)
            hidden_paths.append(
                HiddenRequestPath(request_id, invalidation_slot)
            )
            request_index += 1

    public_requests = tuple(requests)
    hidden_world = HiddenWorld(tuple(hidden_paths))
    runtime = RuntimeConfig(
        horizon=scenario.horizon,
        capacities=scenario.capacities,
        static_exact_max_requests=8,
    )
    return EpisodeInput(
        scenario=scenario,
        seed=seed,
        requests=public_requests,
        hidden_world=hidden_world,
        runtime=runtime,
        digest_sha256=_digest_input(
            scenario,
            public_requests,
            hidden_world,
            runtime,
        ),
    )


def summarize_episode(
    episode: EpisodeInput,
    result: RuntimeState,
) -> EpisodeMetrics:
    if len(result.requests) != len(episode.requests):
        raise ValueError("result request population does not match input")
    safe = tuple(
        row
        for row in result.requests
        if row.status is RequestStatus.CLOSED_SAFE
    )
    unsafe = tuple(
        row
        for row in result.requests
        if row.status is RequestStatus.CLOSED_UNSAFE
    )
    expired_or_rejected = tuple(
        row
        for row in result.requests
        if row.status in {
            RequestStatus.EXPIRED,
            RequestStatus.REJECTED,
        }
    )
    verification_rejections = tuple(
        row
        for row in result.requests
        if row.status is RequestStatus.REJECTED
        and row.certificate is CertificateState.INVALID
    )
    expired_unknown = tuple(
        row
        for row in result.requests
        if row.status is RequestStatus.EXPIRED
        and row.certificate is CertificateState.UNKNOWN
    )
    expired_valid = tuple(
        row
        for row in result.requests
        if row.status is RequestStatus.EXPIRED
        and row.certificate is CertificateState.VALID
    )
    valid_certificates = tuple(
        row
        for row in result.requests
        if row.certificate is CertificateState.VALID
    )
    acted_after_valid = tuple(
        row for row in valid_certificates if row.acted_slot is not None
    )
    total_value = sum(row.value for row in episode.requests)
    invalid_loss = sum(row.spec.invalid_loss for row in unsafe)
    request_count = len(episode.requests)
    act_count = result.metrics.act_decisions
    network_capacity = (
        episode.runtime.capacities.network_per_slot
        * episode.runtime.horizon
    )
    verifier_capacity = (
        episode.runtime.capacities.verifier_per_slot
        * episode.runtime.horizon
    )
    repair_capacity = (
        episode.runtime.capacities.repair_per_slot
        * episode.runtime.horizon
    )
    terminal_and_drained = (
        all(row.terminal for row in result.requests)
        and not any(row.outstanding for row in result.obligations)
    )
    lp_gaps = tuple(
        max(0.0, row.lp_upper_bound - row.objective)
        for row in result.records
    )
    static_gaps = tuple(
        max(0.0, row.static_objective - row.objective)
        for row in result.records
        if row.static_objective is not None
    )
    relative_static_gaps = tuple(
        max(0.0, row.static_objective - row.objective)
        / row.static_objective
        for row in result.records
        if row.static_objective is not None
        and row.static_objective > 1e-12
    )
    service_count_debts = tuple(
        row.service_debt_count_after
        for row in result.records
        if row.service_debt_count_after is not None
    )
    service_value_debts = tuple(
        row.service_debt_value_after
        for row in result.records
        if row.service_debt_value_after is not None
    )
    unsafe_debts = tuple(
        row.anticipated_unsafe_debt
        for row in result.records
        if row.anticipated_unsafe_debt is not None
    )
    service_value_scales = tuple(
        row.service_value_scale
        for row in result.records
        if row.service_value_scale is not None
    )
    safe_value = result.metrics.safe_progress
    final_service_count_debt = (
        max(
            0.0,
            result.metrics.service_target_count - len(safe),
        )
        if result.metrics.service_target_count > 0.0
        else 0.0
    )
    service_value_scale = (
        service_value_scales[-1] if service_value_scales else 1.0
    )
    final_service_value_debt = (
        max(
            0.0,
            result.metrics.service_target_value - safe_value,
        )
        / service_value_scale
        if result.metrics.service_target_value > 0.0
        else 0.0
    )
    return EpisodeMetrics(
        request_count=request_count,
        safe_count=len(safe),
        unsafe_count=len(unsafe),
        expired_or_rejected_count=len(expired_or_rejected),
        verification_rejection_count=len(verification_rejections),
        expired_unknown_certificate_count=len(expired_unknown),
        expired_valid_certificate_count=len(expired_valid),
        valid_certificate_count=len(valid_certificates),
        acted_after_valid_certificate_count=len(acted_after_valid),
        valid_certificate_act_conversion_rate=(
            len(acted_after_valid) / len(valid_certificates)
            if valid_certificates
            else None
        ),
        act_count=act_count,
        verify_count=result.metrics.verification_decisions,
        safe_completion_rate=len(safe) / request_count,
        weighted_safe_completion_rate=(
            result.metrics.safe_progress / total_value
        ),
        unsafe_action_rate=(
            len(unsafe) / act_count if act_count else None
        ),
        unsafe_closure_rate_per_request=len(unsafe) / request_count,
        task_outcome_value=safe_value - invalid_loss,
        network_utilization=(
            result.metrics.network_service / network_capacity
        ),
        verifier_utilization=(
            result.metrics.verifier_service / verifier_capacity
        ),
        repair_utilization=(
            result.metrics.repair_service / repair_capacity
        ),
        commitment_area_per_request=(
            result.metrics.commitment_area / request_count
        ),
        network_units_per_safe_value=(
            result.metrics.network_service / safe_value
            if safe_value > 0
            else None
        ),
        commitment_area_per_safe_value=(
            result.metrics.commitment_area / safe_value
            if safe_value > 0
            else None
        ),
        best_effort_drop_rate=(
            result.metrics.best_effort_drops / request_count
        ),
        mean_lp_surrogate_gap=(
            sum(lp_gaps) / len(lp_gaps) if lp_gaps else 0.0
        ),
        max_lp_surrogate_gap=max(lp_gaps, default=0.0),
        mean_static_scheduler_gap=(
            sum(static_gaps) / len(static_gaps)
            if static_gaps
            else 0.0
        ),
        max_static_scheduler_gap=max(static_gaps, default=0.0),
        max_relative_static_scheduler_gap=max(
            relative_static_gaps,
            default=0.0,
        ),
        max_selector_seconds=max(
            record.selector_seconds for record in result.records
        ),
        envelope_violations=result.metrics.envelope_violations,
        terminal_and_drained=terminal_and_drained,
        expected_safe_count_retention=(
            result.metrics.selected_expected_safe_count
            / result.metrics.service_anchor_count
            if result.metrics.service_anchor_count > 0.0
            else None
        ),
        expected_safe_value_retention=(
            result.metrics.selected_expected_safe_value
            / result.metrics.service_anchor_value
            if result.metrics.service_anchor_value > 0.0
            else None
        ),
        service_floor_violations=(
            result.metrics.service_floor_violations
        ),
        service_target_count=result.metrics.service_target_count,
        service_target_value=result.metrics.service_target_value,
        final_service_count_debt=final_service_count_debt,
        max_service_count_debt=max(
            (*service_count_debts, final_service_count_debt),
            default=0.0,
        ),
        final_normalized_service_value_debt=final_service_value_debt,
        max_normalized_service_value_debt=max(
            (*service_value_debts, final_service_value_debt),
            default=0.0,
        ),
        max_anticipated_unsafe_debt=max(unsafe_debts, default=0.0),
        reliability_control_slots=result.metrics.reliability_control_slots,
        reliability_shortfall_slots=(
            result.metrics.reliability_shortfall_slots
        ),
        reliability_changed_act_slots=(
            result.metrics.reliability_changed_act_slots
        ),
        reliability_unattainable_slots=(
            result.metrics.reliability_unattainable_slots
        ),
        reliability_intervention_edits=(
            result.metrics.reliability_intervention_edits
        ),
        max_reliability_minimum_violations=max(
            (
                record.reliability_minimum_violations or 0
                for record in result.records
            ),
            default=0,
        ),
        max_builder_seconds=max(
            record.builder_seconds for record in result.records
        ),
        max_controller_seconds=max(
            record.controller_seconds for record in result.records
        ),
    )
