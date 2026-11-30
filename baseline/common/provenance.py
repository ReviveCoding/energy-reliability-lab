"""Point-in-time eligibility, distinct training-label clocks and event identity.

These utilities are a tested integration contract. The pilot experiments retain
their own domain-specific ledgers; this is not a claim of a deployed unified
five-domain pipeline. All timestamps supplied to these classes must be aware.
"""
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable


def _aware(value: datetime) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Provenance clocks require an explicit timezone")


@dataclass(frozen=True)
class Vintage:
    source: str
    variable: str
    event_id: str
    valid_at: datetime
    issued_at: datetime
    ingested_at: datetime
    value: float
    kind: str = "observation"

    def __post_init__(self) -> None:
        for clock in (self.valid_at, self.issued_at, self.ingested_at):
            _aware(clock)
        if self.ingested_at < self.issued_at:
            raise ValueError("Ingestion cannot precede source publication")
        if self.kind not in {"observation", "forecast", "calendar"}:
            raise ValueError("Unknown vintage kind")
        if self.kind == "observation" and self.issued_at < self.valid_at:
            raise ValueError("An observation cannot be published before its valid time")

    def available(self, origin: datetime) -> bool:
        _aware(origin)
        return self.issued_at <= origin and self.ingested_at <= origin


def latest_available(vintages: Iterable[Vintage], origin: datetime) -> Vintage | None:
    """Latest available revision for ONE source/variable/valid-time query.

    Future-valid forecasts are allowed when their issue and ingest clocks precede
    origin. A delayed observation cannot suppress an earlier independent forecast.
    """
    items = list(vintages)
    keys = {(v.source, v.variable, v.valid_at) for v in items}
    if len(keys) > 1:
        raise ValueError("Select one source, variable and valid time at a time")
    eligible = [v for v in items if v.available(origin)]
    return max(eligible, key=lambda v: (v.issued_at, v.ingested_at, v.event_id), default=None)


@dataclass(frozen=True)
class TrainingExample:
    origin: datetime
    fit_cutoff: datetime
    target_valid_at: datetime
    target_released_at: datetime
    features: tuple[Vintage, ...]

    def validate(self) -> None:
        for clock in (self.origin, self.fit_cutoff, self.target_valid_at,
                      self.target_released_at):
            _aware(clock)
        if self.origin >= self.target_valid_at:
            raise ValueError("Forecast target must lie after prediction origin")
        if self.target_released_at < self.target_valid_at:
            raise ValueError("Target observation released before it exists")
        if self.target_released_at > self.fit_cutoff:
            raise ValueError("Training label was unavailable at model-fit cutoff")
        if any(not v.available(self.origin) for v in self.features):
            raise ValueError("A feature was unavailable at historical origin")


class EventIdentity:
    """Idempotent exact event IDs; conflicting reuse is an error, not a revision."""
    def __init__(self) -> None:
        self._payloads: dict[str, str] = {}

    def register(self, event_id: str, payload_digest: str) -> bool:
        if not event_id or not payload_digest:
            raise ValueError("Event ID and payload digest are required")
        if event_id in self._payloads:
            if self._payloads[event_id] != payload_digest:
                raise ValueError("Event ID was reused with different content")
            return False
        self._payloads[event_id] = payload_digest
        return True
