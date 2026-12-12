"""Hidden episode paths that are unavailable to every controller."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class HiddenRequestPath:
    request_id: str
    invalidation_slot: int

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("hidden path needs a request identifier")
        if self.invalidation_slot < 0:
            raise ValueError("invalidation slot must be nonnegative")

    def valid_at(self, slot: int) -> bool:
        if slot < 0:
            raise ValueError("slot must be nonnegative")
        return slot < self.invalidation_slot


@dataclass(frozen=True, slots=True)
class HiddenWorld:
    paths: tuple[HiddenRequestPath, ...]

    def __post_init__(self) -> None:
        identifiers = tuple(path.request_id for path in self.paths)
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("hidden request identifiers must be unique")

    def valid_at(self, request_id: str, slot: int) -> bool:
        for path in self.paths:
            if path.request_id == request_id:
                return path.valid_at(slot)
        raise KeyError(f"missing hidden path for request {request_id}")

    def request_ids(self) -> frozenset[str]:
        return frozenset(path.request_id for path in self.paths)
