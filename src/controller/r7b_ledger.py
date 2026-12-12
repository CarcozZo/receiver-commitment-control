"""Pathwise guaranteed envelopes and best-effort shared-link service."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from heapq import heappop, heappush
from typing import Iterable

from .r7b_model import (
    Obligation,
    ObligationKind,
    ObligationState,
    ObligationTemplate,
    Resource,
    ResourceCapacities,
    ServiceClass,
)


def outstanding(
    obligations: Iterable[Obligation],
    *,
    resource: Resource | None = None,
    service_class: ServiceClass | None = None,
) -> tuple[Obligation, ...]:
    rows = tuple(
        obligation
        for obligation in obligations
        if obligation.outstanding
        and (resource is None or obligation.resource is resource)
        and (
            service_class is None
            or obligation.service_class is service_class
        )
    )
    return tuple(sorted(rows, key=lambda row: row.obligation_id))


def instantiate_templates(
    *,
    request_id: str,
    action_tag: str,
    templates: tuple[ObligationTemplate, ...],
) -> tuple[Obligation, ...]:
    rows = []
    for index, template in enumerate(templates):
        rows.append(
            Obligation(
                obligation_id=(
                    f"{request_id}:{action_tag}:{index}:"
                    f"{template.kind.value}"
                ),
                request_id=request_id,
                resource=template.resource,
                kind=template.kind,
                units_total=template.units,
                units_remaining=template.units,
                release_slot=template.release_slot,
                deadline_slot=template.deadline_slot,
                state=(
                    ObligationState.RESERVED
                    if template.potential
                    else ObligationState.ACTIVE
                ),
                service_class=template.service_class,
            )
        )
    return tuple(rows)


def edf_schedule(
    obligations: Iterable[Obligation],
    *,
    resource: Resource,
    capacity_per_slot: int,
    current_slot: int,
    horizon: int,
    service_class: ServiceClass = ServiceClass.GUARANTEED,
) -> tuple[bool, dict[int, tuple[tuple[str, int], ...]]]:
    """Construct a preemptive integer EDF schedule for one service class."""

    if capacity_per_slot <= 0:
        raise ValueError("capacity_per_slot must be positive")
    if not 0 <= current_slot < horizon:
        raise ValueError("current_slot must lie inside the horizon")

    rows = outstanding(
        obligations,
        resource=resource,
        service_class=service_class,
    )
    remaining = {
        row.obligation_id: row.units_remaining for row in rows
    }
    by_id = {row.obligation_id: row for row in rows}
    schedule: dict[int, tuple[tuple[str, int], ...]] = {}

    for slot in range(current_slot, horizon):
        if any(
            remaining[row.obligation_id] > 0
            and row.deadline_slot < slot
            for row in rows
        ):
            return False, schedule

        available = sorted(
            (
                row
                for row in rows
                if remaining[row.obligation_id] > 0
                and row.release_slot <= slot
            ),
            key=lambda row: (row.deadline_slot, row.obligation_id),
        )
        capacity = capacity_per_slot
        allocations: list[tuple[str, int]] = []
        for row in available:
            if capacity == 0:
                break
            units = min(capacity, remaining[row.obligation_id])
            if units:
                remaining[row.obligation_id] -= units
                capacity -= units
                allocations.append((row.obligation_id, units))
        if allocations:
            schedule[slot] = tuple(allocations)

        if any(
            remaining[row.obligation_id] > 0
            and row.deadline_slot == slot
            for row in rows
        ):
            return False, schedule

    feasible = all(value == 0 for value in remaining.values())
    if not feasible:
        return False, schedule

    scheduled = defaultdict(int)
    for allocations in schedule.values():
        for obligation_id, units in allocations:
            scheduled[obligation_id] += units
    for obligation_id, row in by_id.items():
        if scheduled[obligation_id] != row.units_remaining:
            raise RuntimeError("EDF schedule lost obligation work")
    return True, schedule


def _edf_feasible(
    obligations: Iterable[Obligation],
    *,
    resource: Resource,
    capacity_per_slot: int,
    current_slot: int,
    horizon: int,
    service_class: ServiceClass = ServiceClass.GUARANTEED,
) -> bool:
    """Check EDF feasibility without materializing a service schedule."""

    if capacity_per_slot <= 0:
        raise ValueError("capacity_per_slot must be positive")
    if not 0 <= current_slot < horizon:
        raise ValueError("current_slot must lie inside the horizon")

    rows = tuple(
        sorted(
            outstanding(
                obligations,
                resource=resource,
                service_class=service_class,
            ),
            key=lambda row: (
                row.release_slot,
                row.deadline_slot,
                row.obligation_id,
            ),
        )
    )
    available: list[tuple[int, str, int]] = []
    next_row = 0
    for slot in range(current_slot, horizon):
        while (
            next_row < len(rows)
            and rows[next_row].release_slot <= slot
        ):
            row = rows[next_row]
            heappush(
                available,
                (
                    row.deadline_slot,
                    row.obligation_id,
                    row.units_remaining,
                ),
            )
            next_row += 1
        if available and available[0][0] < slot:
            return False

        capacity = capacity_per_slot
        while capacity and available:
            deadline, obligation_id, remaining = heappop(available)
            served = min(capacity, remaining)
            capacity -= served
            remaining -= served
            if remaining:
                heappush(
                    available,
                    (deadline, obligation_id, remaining),
                )
        if available and available[0][0] == slot:
            return False

    return not available and next_row == len(rows)


def envelope_feasible(
    obligations: Iterable[Obligation],
    *,
    capacities: ResourceCapacities,
    current_slot: int,
    horizon: int,
) -> bool:
    """Check only guaranteed actual and contingent obligations."""

    rows = tuple(obligations)
    for resource in Resource:
        feasible = _edf_feasible(
            rows,
            resource=resource,
            capacity_per_slot=capacities.for_resource(resource),
            current_slot=current_slot,
            horizon=horizon,
            service_class=ServiceClass.GUARANTEED,
        )
        if not feasible:
            return False
    return True


def _best_effort_allocations(
    obligations: Iterable[Obligation],
    *,
    resource: Resource,
    current_slot: int,
    capacity: int,
) -> tuple[tuple[str, int], ...]:
    if capacity <= 0:
        return ()
    available = sorted(
        (
            row
            for row in outstanding(
                obligations,
                resource=resource,
                service_class=ServiceClass.BEST_EFFORT,
            )
            if row.state is ObligationState.ACTIVE
            and row.release_slot <= current_slot
            and row.deadline_slot >= current_slot
        ),
        key=lambda row: (row.deadline_slot, row.obligation_id),
    )
    allocations = []
    remaining_capacity = capacity
    for row in available:
        if remaining_capacity == 0:
            break
        units = min(row.units_remaining, remaining_capacity)
        if units:
            allocations.append((row.obligation_id, units))
            remaining_capacity -= units
    return tuple(allocations)


def current_service_plan(
    obligations: Iterable[Obligation],
    *,
    capacities: ResourceCapacities,
    current_slot: int,
    horizon: int,
) -> dict[Resource, tuple[tuple[str, int], ...]]:
    """Fund guaranteed jobs first, then use residual capacity best-effort."""

    rows = tuple(obligations)
    output = {}
    by_id = {row.obligation_id: row for row in rows}
    for resource in Resource:
        capacity = capacities.for_resource(resource)
        feasible, schedule = edf_schedule(
            rows,
            resource=resource,
            capacity_per_slot=capacity,
            current_slot=current_slot,
            horizon=horizon,
            service_class=ServiceClass.GUARANTEED,
        )
        if not feasible:
            raise RuntimeError(
                f"infeasible {resource.value} service envelope"
            )
        guaranteed = schedule.get(current_slot, ())
        if any(
            by_id[obligation_id].state is ObligationState.RESERVED
            for obligation_id, _ in guaranteed
        ):
            raise RuntimeError(
                "contingent liability reached service before resolution"
            )
        remaining = capacity - sum(units for _, units in guaranteed)
        best_effort = _best_effort_allocations(
            rows,
            resource=resource,
            current_slot=current_slot,
            capacity=remaining,
        )
        output[resource] = guaranteed + best_effort
    return output


def consume_allocations(
    obligations: tuple[Obligation, ...],
    allocations: Iterable[tuple[str, int]],
) -> tuple[Obligation, ...]:
    usage = defaultdict(int)
    for obligation_id, units in allocations:
        if units <= 0:
            raise ValueError("service allocation must be positive")
        usage[obligation_id] += units

    output = []
    seen = set()
    for row in obligations:
        units = usage.get(row.obligation_id, 0)
        if units:
            seen.add(row.obligation_id)
            if row.state is not ObligationState.ACTIVE:
                raise RuntimeError("only active work can receive service")
            if units > row.units_remaining:
                raise RuntimeError("service exceeds outstanding work")
            remaining = row.units_remaining - units
            output.append(
                replace(
                    row,
                    units_remaining=remaining,
                    state=(
                        ObligationState.DONE
                        if remaining == 0
                        else row.state
                    ),
                )
            )
        else:
            output.append(row)
    missing = set(usage) - seen
    if missing:
        raise KeyError(f"unknown obligation allocations: {sorted(missing)}")
    return tuple(output)


def set_obligation_state(
    obligations: tuple[Obligation, ...],
    *,
    request_id: str,
    kinds: frozenset[ObligationKind],
    state: ObligationState,
) -> tuple[Obligation, ...]:
    output = []
    matched = 0
    for row in obligations:
        if row.request_id == request_id and row.kind in kinds:
            matched += 1
            if not row.outstanding:
                raise RuntimeError("cannot transition a closed obligation")
            output.append(
                replace(
                    row,
                    units_remaining=(
                        0
                        if state
                        in {
                            ObligationState.DONE,
                            ObligationState.RELEASED,
                        }
                        else row.units_remaining
                    ),
                    state=state,
                )
            )
        else:
            output.append(row)
    if not matched:
        raise KeyError(
            f"no matching obligations for request {request_id}"
        )
    return tuple(output)


def release_expired_best_effort(
    obligations: tuple[Obligation, ...],
    *,
    current_slot: int,
) -> tuple[tuple[Obligation, ...], frozenset[str]]:
    """Drop best-effort jobs that missed their observable-use deadline."""

    output = []
    dropped_requests = set()
    for row in obligations:
        if (
            row.outstanding
            and row.service_class is ServiceClass.BEST_EFFORT
            and row.deadline_slot < current_slot
        ):
            output.append(
                replace(
                    row,
                    units_remaining=0,
                    state=ObligationState.RELEASED,
                )
            )
            dropped_requests.add(row.request_id)
        else:
            output.append(row)
    return tuple(output), frozenset(dropped_requests)


def prefix_capacity_slack(
    obligations: Iterable[Obligation],
    *,
    resource: Resource,
    capacity_per_slot: int,
    current_slot: int,
    horizon: int,
) -> dict[int, int]:
    rows = outstanding(
        obligations,
        resource=resource,
        service_class=ServiceClass.GUARANTEED,
    )
    return {
        deadline: (
            capacity_per_slot * (deadline - current_slot + 1)
            - sum(
                row.units_remaining
                for row in rows
                if row.deadline_slot <= deadline
            )
        )
        for deadline in range(current_slot, horizon)
    }
