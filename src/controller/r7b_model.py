"""Public contracts for the multi-request R7B development model."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import exp


class DecisionAction(str, Enum):
    ACT = "ACT"
    VERIFY = "VERIFY"


class LiabilityResolutionMode(str, Enum):
    CONDITIONAL_RELEASE = "CONDITIONAL_RELEASE"
    EXECUTE_ALL_BRANCHES = "EXECUTE_ALL_BRANCHES"


class CertificateState(str, Enum):
    UNKNOWN = "UNKNOWN"
    VALID = "VALID"
    INVALID = "INVALID"


class RequestStatus(str, Enum):
    NOT_ARRIVED = "NOT_ARRIVED"
    INGRESS = "INGRESS"
    PENDING = "PENDING"
    VERIFYING = "VERIFYING"
    ACT_PENDING = "ACT_PENDING"
    ROLLING_BACK = "ROLLING_BACK"
    REPAIRING = "REPAIRING"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"
    CLOSED_SAFE = "CLOSED_SAFE"
    CLOSED_UNSAFE = "CLOSED_UNSAFE"


class Resource(str, Enum):
    NETWORK = "NETWORK"
    VERIFIER = "VERIFIER"
    REPAIR = "REPAIR"


class ObligationKind(str, Enum):
    INTERFACE_PACKET = "INTERFACE_PACKET"
    VERIFY_PACKET = "VERIFY_PACKET"
    VERIFY_SERVICE = "VERIFY_SERVICE"
    VERIFY_RESPONSE_PACKET = "VERIFY_RESPONSE_PACKET"
    CLOSURE_PACKET = "CLOSURE_PACKET"
    ROLLBACK_PACKET = "ROLLBACK_PACKET"
    REPAIR_SERVICE = "REPAIR_SERVICE"


class ObligationState(str, Enum):
    ACTIVE = "ACTIVE"
    RESERVED = "RESERVED"
    DONE = "DONE"
    RELEASED = "RELEASED"


class ServiceClass(str, Enum):
    GUARANTEED = "GUARANTEED"
    BEST_EFFORT = "BEST_EFFORT"


@dataclass(frozen=True, slots=True)
class ResourceCapacities:
    network_per_slot: int
    verifier_per_slot: int
    action_per_slot: int
    repair_per_slot: int

    def __post_init__(self) -> None:
        values = (
            self.network_per_slot,
            self.verifier_per_slot,
            self.action_per_slot,
            self.repair_per_slot,
        )
        if any(value <= 0 for value in values):
            raise ValueError("all resource capacities must be positive")

    def for_resource(self, resource: Resource) -> int:
        if resource is Resource.NETWORK:
            return self.network_per_slot
        if resource is Resource.VERIFIER:
            return self.verifier_per_slot
        return self.repair_per_slot


@dataclass(frozen=True, slots=True)
class RequestSpec:
    request_id: str
    lineage_id: str
    source_version: int
    generation_slot: int
    latest_act_slot: int
    closure_deadline: int
    rollback_deadline: int
    repair_deadline: int
    value: float
    invalid_loss: float
    hazard_per_slot: float
    lineage_quality: float
    receiver_inference_slots: int = 0
    action_units: int = 1
    closure_packet_units: int = 1
    rollback_packet_units: int = 1
    repair_units: int = 1
    verification_packet_units: int = 1
    verification_units: int = 1
    verification_response_packet_units: int = 1
    verification_inference_slots: int = 1
    closure_release_delay_slots: int = 1
    certificate_ttl_slots: int = 2
    interface_bytes: int = 48

    def __post_init__(self) -> None:
        if not self.request_id or not self.lineage_id:
            raise ValueError("request and lineage identifiers are required")
        slots = (
            self.source_version,
            self.generation_slot,
            self.latest_act_slot,
            self.closure_deadline,
            self.rollback_deadline,
            self.repair_deadline,
        )
        if any(slot < 0 for slot in slots):
            raise ValueError("versions and request slots must be nonnegative")
        if not (
            self.generation_slot
            < self.latest_act_slot
            < self.closure_deadline
            < self.rollback_deadline
            < self.repair_deadline
        ):
            raise ValueError("request deadlines must be strictly ordered")
        if self.value < 0 or self.invalid_loss < 0:
            raise ValueError("request values must be nonnegative")
        if self.hazard_per_slot < 0:
            raise ValueError("hazard must be nonnegative")
        if not 0 <= self.lineage_quality <= 1:
            raise ValueError("lineage_quality must lie in [0, 1]")
        positive_units = (
            self.action_units,
            self.closure_packet_units,
            self.verification_packet_units,
            self.verification_units,
            self.verification_response_packet_units,
            self.interface_bytes,
        )
        if any(value <= 0 for value in positive_units):
            raise ValueError(
                "action, closure, verification, and interface units "
                "must be positive"
            )
        if self.rollback_packet_units < 0 or self.repair_units < 0:
            raise ValueError("contingent branch units must be nonnegative")
        if (
            self.receiver_inference_slots < 0
            or self.verification_inference_slots < 0
        ):
            raise ValueError("inference delays must be nonnegative")
        if self.closure_release_delay_slots <= 0:
            raise ValueError("closure release delay must be positive")
        if self.certificate_ttl_slots < 0:
            raise ValueError("certificate TTL must be nonnegative")


@dataclass(frozen=True, slots=True)
class RequestState:
    spec: RequestSpec
    status: RequestStatus = RequestStatus.PENDING
    receiver_visible_slot: int | None = 0
    certificate: CertificateState = CertificateState.UNKNOWN
    certificate_lineage_id: str | None = None
    certificate_source_version: int | None = None
    certificate_issued_slot: int | None = None
    certificate_observed_slot: int | None = None
    certificate_expires_slot: int | None = None
    acted_slot: int | None = None
    acted_predicted_validity: float | None = None
    closure_valid: bool | None = None

    def __post_init__(self) -> None:
        if (
            self.receiver_visible_slot is not None
            and self.receiver_visible_slot < 0
        ):
            raise ValueError(
                "receiver-visible slot must be nonnegative"
            )
        if (
            self.status
            in {
                RequestStatus.NOT_ARRIVED,
                RequestStatus.INGRESS,
            }
            and self.receiver_visible_slot is not None
        ):
            raise ValueError(
                "pre-ingress request cannot be receiver-visible"
            )
        metadata = (
            self.certificate_lineage_id,
            self.certificate_source_version,
            self.certificate_issued_slot,
            self.certificate_observed_slot,
            self.certificate_expires_slot,
        )
        if self.certificate is CertificateState.UNKNOWN:
            if any(value is not None for value in metadata):
                raise ValueError("unknown certificate must not carry metadata")
        elif any(value is None for value in metadata):
            raise ValueError("resolved certificate requires binding metadata")
        else:
            if (
                self.certificate_source_version is None
                or self.certificate_issued_slot is None
                or self.certificate_observed_slot is None
                or self.certificate_expires_slot is None
            ):
                raise RuntimeError("resolved certificate metadata is incomplete")
            if min(
                self.certificate_source_version,
                self.certificate_issued_slot,
                self.certificate_observed_slot,
                self.certificate_expires_slot,
            ) < 0:
                raise ValueError(
                    "certificate version and slots must be nonnegative"
                )
            if self.certificate_issued_slot > self.certificate_observed_slot:
                raise ValueError(
                    "certificate sample cannot follow observation"
                )
            if self.certificate_issued_slot > self.certificate_expires_slot:
                raise ValueError(
                    "certificate expiry cannot precede sampling"
                )
        if self.acted_slot is not None and self.acted_slot < 0:
            raise ValueError("acted slot must be nonnegative")
        if self.acted_predicted_validity is not None:
            if self.acted_slot is None:
                raise ValueError(
                    "acted predicted validity requires an acted slot"
                )
            if not 0.0 <= self.acted_predicted_validity <= 1.0:
                raise ValueError(
                    "acted predicted validity must lie in [0, 1]"
                )
        if self.closure_valid is not None and self.acted_slot is None:
            raise ValueError("closure validity requires an acted slot")
        if (
            self.status is RequestStatus.ACT_PENDING
            and self.acted_slot is None
        ):
            raise ValueError("pending action needs an acted slot")

    def certificate_binding_matches(self) -> bool:
        return (
            self.certificate_lineage_id == self.spec.lineage_id
            and self.certificate_source_version == self.spec.source_version
        )

    def certificate_fresh(self, slot: int) -> bool:
        return (
            self.certificate is CertificateState.VALID
            and self.certificate_binding_matches()
            and self.certificate_observed_slot is not None
            and self.certificate_expires_slot is not None
            and self.certificate_observed_slot <= slot
            and slot <= self.certificate_expires_slot
        )

    def belief_valid(self, slot: int) -> float:
        if self.certificate is CertificateState.INVALID:
            return 0.0
        if (
            self.certificate is CertificateState.VALID
            and self.certificate_binding_matches()
        ):
            if self.certificate_issued_slot is None:
                raise RuntimeError("valid certificate lacks sample slot")
            age = max(0, slot - self.certificate_issued_slot)
            return exp(-self.spec.hazard_per_slot * age)
        age = max(0, slot - self.spec.generation_slot)
        return self.spec.lineage_quality * exp(
            -self.spec.hazard_per_slot * age
        )

    @property
    def terminal(self) -> bool:
        return self.status in {
            RequestStatus.REJECTED,
            RequestStatus.EXPIRED,
            RequestStatus.CLOSED_SAFE,
            RequestStatus.CLOSED_UNSAFE,
        }


@dataclass(frozen=True, slots=True)
class ObligationTemplate:
    resource: Resource
    kind: ObligationKind
    units: int
    release_slot: int
    deadline_slot: int
    potential: bool = False
    service_class: ServiceClass = ServiceClass.GUARANTEED

    def __post_init__(self) -> None:
        if self.units <= 0:
            raise ValueError("obligation units must be positive")
        if self.release_slot < 0:
            raise ValueError("obligation release must be nonnegative")
        if self.deadline_slot < self.release_slot:
            raise ValueError("obligation deadline precedes release")
        if self.potential and self.service_class is ServiceClass.BEST_EFFORT:
            raise ValueError("potential liability must be guaranteed")


@dataclass(frozen=True, slots=True)
class Obligation:
    obligation_id: str
    request_id: str
    resource: Resource
    kind: ObligationKind
    units_total: int
    units_remaining: int
    release_slot: int
    deadline_slot: int
    state: ObligationState
    service_class: ServiceClass

    def __post_init__(self) -> None:
        if not self.obligation_id or not self.request_id:
            raise ValueError("obligation identifiers are required")
        if self.units_total <= 0:
            raise ValueError("obligation total must be positive")
        if not 0 <= self.units_remaining <= self.units_total:
            raise ValueError("invalid remaining obligation units")
        if self.deadline_slot < self.release_slot:
            raise ValueError("obligation deadline precedes release")
        if (
            self.state in {ObligationState.DONE, ObligationState.RELEASED}
            and self.units_remaining
        ):
            raise ValueError("closed obligation must have zero remaining units")
        if (
            self.state is ObligationState.RESERVED
            and self.service_class is ServiceClass.BEST_EFFORT
        ):
            raise ValueError("best-effort work cannot be reserved")

    @property
    def outstanding(self) -> bool:
        return self.state in {
            ObligationState.ACTIVE,
            ObligationState.RESERVED,
        }


@dataclass(frozen=True, slots=True)
class CandidateOption:
    request_id: str
    lineage_id: str
    action: DecisionAction
    score: float
    action_units: int
    templates: tuple[ObligationTemplate, ...]
    predicted_validity: float
    expected_commitment_work: float
    expected_safe_count: float = 0.0
    expected_safe_value: float = 0.0
    ingress_safe_count: float = 0.0
    ingress_safe_value: float = 0.0
    continuation_baseline: float = 0.0
    diagnostic_voi: float | None = None
    recourse_act_slot: int | None = None
    recourse_action_units: int = 0
    recourse_templates: tuple[ObligationTemplate, ...] = ()

    def __post_init__(self) -> None:
        values = (
            self.score,
            self.expected_safe_count,
            self.expected_safe_value,
            self.ingress_safe_count,
            self.ingress_safe_value,
            self.continuation_baseline,
        )
        if any(value != value for value in values):
            raise ValueError("candidate values must not be NaN")
        if self.diagnostic_voi is not None and (
            self.diagnostic_voi != self.diagnostic_voi
        ):
            raise ValueError("diagnostic VOI must not be NaN")
        if self.action_units < 0:
            raise ValueError("action units must be nonnegative")
        if not 0 <= self.predicted_validity <= 1:
            raise ValueError("predicted validity must lie in [0, 1]")
        if self.expected_commitment_work < 0:
            raise ValueError("expected commitment must be nonnegative")
        if (
            self.expected_safe_count < 0
            or self.expected_safe_value < 0
            or self.ingress_safe_count < 0
            or self.ingress_safe_value < 0
        ):
            raise ValueError(
                "expected safe-service coordinates must be nonnegative"
            )
        if self.recourse_action_units < 0:
            raise ValueError("recourse action units must be nonnegative")
        has_recourse = self.recourse_act_slot is not None
        if has_recourse != bool(self.recourse_templates):
            raise ValueError(
                "recourse slot and templates must be specified together"
            )
        if not has_recourse and self.recourse_action_units:
            raise ValueError(
                "recourse action units require a recourse slot"
            )
        if (
            self.recourse_act_slot is not None
            and self.recourse_act_slot < 0
        ):
            raise ValueError("recourse action slot must be nonnegative")


@dataclass(frozen=True, slots=True)
class QueuePrices:
    network: float
    verifier: float
    action: float
    repair: float

    def __post_init__(self) -> None:
        if min(
            self.network,
            self.verifier,
            self.action,
            self.repair,
        ) < 0:
            raise ValueError("queue prices must be nonnegative")


@dataclass(frozen=True, slots=True)
class ControllerConfig:
    utility_weight: float = 10.0
    invalid_loss_weight: float = 1.0
    network_price_gain: float = 0.2
    verifier_price_gain: float = 0.2
    action_price_gain: float = 0.2
    repair_price_gain: float = 0.2
    verification_delay_penalty: float = 0.05

    def __post_init__(self) -> None:
        if self.utility_weight <= 0:
            raise ValueError("utility_weight must be positive")
        values = (
            self.invalid_loss_weight,
            self.network_price_gain,
            self.verifier_price_gain,
            self.action_price_gain,
            self.repair_price_gain,
            self.verification_delay_penalty,
        )
        if any(value < 0 for value in values):
            raise ValueError("controller gains must be nonnegative")


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    horizon: int
    capacities: ResourceCapacities
    controller: ControllerConfig = ControllerConfig()
    interface_bytes_per_network_unit: int = 64
    static_exact_max_requests: int = 8

    def __post_init__(self) -> None:
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")
        if self.interface_bytes_per_network_unit <= 0:
            raise ValueError(
                "interface_bytes_per_network_unit must be positive"
            )
        if self.static_exact_max_requests < 0:
            raise ValueError(
                "static_exact_max_requests must be nonnegative"
            )
