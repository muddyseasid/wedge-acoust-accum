from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

FEATURE_NAMES = (
    "impedance_band_centered",
    "absorption_alpha",
    "cutoff_margin",
    "damping_net",
)


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    """One active candidate measurement appended to the durable per-band ledger."""

    ledger_id: str
    batch_key: str
    rule_version: str
    band_hz: float
    chamber_id: str
    wall_id: str
    slot_index: int
    wedge_id: str
    wedge_family: str
    event_ts: float
    sample_weight: float
    impedance_rayl: float
    absorption_alpha: float
    cutoff_hz_measured: float
    cavity_damping: float
    standing_wave_ratio: float
    target_relevance: float
    raw_logit: float
    seq: int = 0
    status: str = "ACTIVE"

    def to_row(self) -> dict[str, object]:
        return {
            "ledger_id": self.ledger_id, "batch_key": self.batch_key, "rule_version": self.rule_version,
            "band_hz": self.band_hz, "chamber_id": self.chamber_id, "wall_id": self.wall_id,
            "slot_index": self.slot_index, "wedge_id": self.wedge_id, "wedge_family": self.wedge_family,
            "event_ts": self.event_ts, "sample_weight": self.sample_weight,
            "impedance_rayl": self.impedance_rayl, "absorption_alpha": self.absorption_alpha,
            "cutoff_hz_measured": self.cutoff_hz_measured, "cavity_damping": self.cavity_damping,
            "standing_wave_ratio": self.standing_wave_ratio, "target_relevance": self.target_relevance,
            "raw_logit": self.raw_logit, "seq": self.seq, "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class WallLeakSummary:
    """Per-wall, per-band deterministic low-frequency leak telemetry derived from the ledger."""

    wall_id: str
    sample_count: int
    mean_swr: float
    mean_absorption: float
    leak_index: float
    robust_z_score: float
    is_quarantined: bool
    reason: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "wall_id": self.wall_id, "sample_count": self.sample_count,
            "mean_swr": self.mean_swr, "mean_absorption": self.mean_absorption,
            "leak_index": self.leak_index, "robust_z_score": self.robust_z_score,
            "is_quarantined": self.is_quarantined, "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class BandReadinessPolicy:
    """Explicit gating policy deciding which bands may publish a board first."""

    min_active_samples: int = 8
    min_weight_sum: float = 4.0
    min_distinct_walls: int = 2
    hard_leak_ceiling: float = 1.65

    def to_dict(self) -> dict[str, object]:
        return {
            "min_active_samples": self.min_active_samples,
            "min_weight_sum": self.min_weight_sum,
            "min_distinct_walls": self.min_distinct_walls,
            "hard_leak_ceiling": self.hard_leak_ceiling,
        }


@dataclass(frozen=True, slots=True)
class BandReadiness:
    """Readiness verdict plus the exact evidence basis behind a publish / hold decision."""

    band_hz: float
    ready: bool
    active_samples: int
    weight_sum: float
    distinct_walls: int
    reasons: tuple[str, ...]
    policy: BandReadinessPolicy

    def to_dict(self) -> dict[str, object]:
        return {
            "band_hz": self.band_hz, "ready": self.ready,
            "active_samples": self.active_samples, "weight_sum": round(self.weight_sum, 12),
            "distinct_walls": self.distinct_walls, "reasons": list(self.reasons),
            "policy": self.policy.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class BandCalibration:
    """Batch-boundary-independent per-band cutoff calibration fitted from ledger moments."""

    rule_version: str
    band_hz: float
    sample_count: int
    weight_sum: float
    feature_names: tuple[str, ...]
    feature_means: tuple[float, ...]
    feature_stds: tuple[float, ...]
    standardized_weights: tuple[float, ...]
    raw_weights: tuple[float, ...]
    intercept: float
    cutoff_calibration: float
    ridge_lambda: float
    r_squared: float

    def to_dict(self) -> dict[str, object]:
        return {
            "rule_version": self.rule_version, "band_hz": self.band_hz,
            "sample_count": self.sample_count, "weight_sum": round(self.weight_sum, 12),
            "feature_names": list(self.feature_names),
            "feature_means": [round(v, 12) for v in self.feature_means],
            "feature_stds": [round(v, 12) for v in self.feature_stds],
            "standardized_weights": [round(v, 12) for v in self.standardized_weights],
            "raw_weights": [round(v, 12) for v in self.raw_weights],
            "intercept": round(self.intercept, 12),
            "cutoff_calibration": round(self.cutoff_calibration, 12),
            "ridge_lambda": round(self.ridge_lambda, 12),
            "r_squared": round(self.r_squared, 12),
        }


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    """One row of a per-band board with deterministic ordering and overflow-safe weight."""

    rank: int
    candidate_id: str
    wedge_id: str
    wall_id: str
    band_hz: str | float
    wedge_family: str
    combined_score: float
    normalized_weight: float
    active: bool
    quarantine_reason: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank, "candidate_id": self.candidate_id, "wedge_id": self.wedge_id,
            "wall_id": self.wall_id, "band_hz": self.band_hz, "wedge_family": self.wedge_family,
            "combined_score": round(self.combined_score, 12),
            "normalized_weight": round(self.normalized_weight, 12),
            "active": self.active, "quarantine_reason": self.quarantine_reason,
        }


@dataclass(frozen=True, slots=True)
class BandBoard:
    """Complete publishable per-band board: readiness basis, calibration, walls, and ranking."""

    rule_version: str
    band_hz: float
    readiness: BandReadiness
    calibration: BandCalibration | None
    wall_telemetry: tuple[WallLeakSummary, ...]
    quarantined_walls: tuple[str, ...]
    ranked_candidates: tuple[RankedCandidate, ...]
    weight_sum: float

    def to_dict(self) -> dict[str, object]:
        return {
            "rule_version": self.rule_version, "band_hz": self.band_hz,
            "readiness": self.readiness.to_dict(),
            "calibration": self.calibration.to_dict() if self.calibration is not None else None,
            "wall_telemetry": [w.to_dict() for w in self.wall_telemetry],
            "quarantined_walls": list(self.quarantined_walls),
            "ranked_candidates": [r.to_dict() for r in self.ranked_candidates],
            "normalized_weight_sum": round(self.weight_sum, 12),
        }


@dataclass(slots=True)
class _WallAggregate:
    count: int = 0
    weight_sum: Decimal = Decimal("0")
    swr_sum: Decimal = Decimal("0")
    alpha_sum: Decimal = Decimal("0")


@dataclass(slots=True)
class BandSufficientStats:
    """Associative weighted moments for one (rule_version, band_hz) ledger partition."""

    rule_version: str
    band_hz: float
    count: int = 0
    weight_sum: Decimal = Decimal("0")
    # Running shift anchor for the impedance channel (equals the minimum raw impedance folded so
    # far). Every impedance moment is stored relative to it, so values stay O(range) even with a
    # +1e8 baseline; exact rebase keeps the result independent of folding/split order.
    impedance_anchor: Decimal | None = None
    s1: list[Decimal] = field(default_factory=lambda: [Decimal("0")] * 4)
    s2: list[Decimal] = field(default_factory=lambda: [Decimal("0")] * 4)
    sxy: list[Decimal] = field(default_factory=lambda: [Decimal("0")] * 4)
    cross: list[list[Decimal]] = field(
        default_factory=lambda: [[Decimal("0") for _ in range(4)] for _ in range(4)]
    )
    sy: Decimal = Decimal("0")
    sy2: Decimal = Decimal("0")
    walls: dict[str, _WallAggregate] = field(default_factory=dict)

    @property
    def key(self) -> tuple[str, float]:
        return (self.rule_version, self.band_hz)
