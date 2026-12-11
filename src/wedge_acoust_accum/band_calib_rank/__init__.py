"""Per-band cutoff calibration and ranking with split/order-invariant closed-form fitting.

This subpackage is deliberately independent of batch boundaries: every calibration
value and ranking is a pure deterministic function of the committed ledger for one
``(rule_version, band_hz)``. Re-fitting the same ledger after one full batch, after
out-of-order micro-batches, or after a process restart yields bit-identical results.
"""

from .dto import (
    BandCalibration,
    BandReadiness,
    BandReadinessPolicy,
    LedgerEntry,
    RankedCandidate,
    WallLeakSummary,
)
from .facade import BandCalibrationRanker, FEATURE_COUNT

__all__ = [
    "BandCalibration",
    "BandReadiness",
    "BandReadinessPolicy",
    "LedgerEntry",
    "RankedCandidate",
    "WallLeakSummary",
    "BandCalibrationRanker",
    "FEATURE_COUNT",
]
