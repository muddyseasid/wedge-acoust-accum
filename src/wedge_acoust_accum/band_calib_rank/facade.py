from __future__ import annotations

from decimal import Decimal, localcontext
import math
import statistics
from typing import Iterable, Sequence

from ..acoustic_ver_wal.dto import AcousticRuleVersion
from .dto import (
    FEATURE_NAMES,
    BandBoard,
    BandCalibration,
    BandReadiness,
    BandReadinessPolicy,
    BandSufficientStats,
    LedgerEntry,
    RankedCandidate,
    WallLeakSummary,
    _WallAggregate,
)

_WORK_PREC = 28
_QUANT = Decimal("1e-16")
_RIDGE_LAMBDA = Decimal("1e-6")
FEATURE_COUNT = 4


def _dec(value: float | Decimal) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _qfloat(value: Decimal) -> float:
    if value.is_zero():
        return 0.0
    with localcontext() as ctx:
        ctx.prec = 40
        return float(value.quantize(_QUANT))


def extract_raw_features(entry: LedgerEntry, rule: AcousticRuleVersion) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """Deterministic 4D raw feature vector; f0 is the raw impedance so any common offset cancels."""
    cutoff_ref = _dec(max(rule.cutoff_hz, 1.0))
    swr_excess = max(Decimal("0"), _dec(entry.standing_wave_ratio) - Decimal("1"))
    return (
        _dec(entry.impedance_rayl),
        _dec(entry.absorption_alpha),
        (cutoff_ref - _dec(entry.cutoff_hz_measured)) / cutoff_ref,
        _dec(entry.cavity_damping) - Decimal("0.1") * swr_excess,
    )


def _max_shifted_softmax(scores: Sequence[float], temperature: float) -> list[float]:
    if not scores:
        return []
    temp = max(float(temperature), 1e-6)
    max_score = max(scores)
    exps: list[float] = []
    for score in scores:
        shifted = (score - max_score) / temp
        exps.append(0.0 if shifted < -700.0 else math.exp(shifted))
    total = sum(exps)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(scores)
        return [uniform] * len(scores)
    return [v / total for v in exps]


def _solve_linear_system(matrix: list[list[Decimal]], rhs: list[Decimal]) -> list[Decimal]:
    """Deterministic Gaussian elimination with partial pivoting for a small ridge system."""
    n = len(rhs)
    a = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    with localcontext() as ctx:
        ctx.prec = _WORK_PREC
        for col in range(n):
            pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
            if abs(a[pivot][col]) <= _QUANT:
                continue
            if pivot != col:
                a[col], a[pivot] = a[pivot], a[col]
            pivot_val = a[col][col]
            for r in range(col + 1, n):
                factor = a[r][col] / pivot_val
                if factor == Decimal("0"):
                    continue
                for k in range(col, n + 1):
                    a[r][k] -= factor * a[col][k]
        solution = [Decimal("0")] * n
        for i in range(n - 1, -1, -1):
            remainder = a[i][n] - sum(a[i][j] * solution[j] for j in range(i + 1, n))
            if abs(a[i][i]) > _QUANT:
                solution[i] = remainder / a[i][i]
        return solution


class BandCalibrationRanker:
    """Fits per-band cutoff calibration and boards from associative, restart-reproducible moments."""

    def __init__(
        self,
        readiness_policy: BandReadinessPolicy | None = None,
        work_precision: int = _WORK_PREC,
    ) -> None:
        self._policy = readiness_policy or BandReadinessPolicy()
        self._prec = work_precision

    @property
    def readiness_policy(self) -> BandReadinessPolicy:
        return self._policy

    @staticmethod
    def _rebase_impedance_moments(stats: BandSufficientStats, new_anchor: Decimal) -> None:
        """Rebase stored impedance moments from old anchor a0 onto new anchor a1.

        With x' = x - a0 and delta = a0 - a1, the new centered value is x'' = x - a1 = x' + delta.
        Every weighted moment touching the impedance channel (index 0) is updated exactly.
        """
        old_anchor = stats.impedance_anchor
        if old_anchor is None:
            stats.impedance_anchor = new_anchor
            return
        delta = old_anchor - new_anchor
        if delta == Decimal("0"):
            return
        w_total = stats.weight_sum
        old_s1 = stats.s1[0]
        stats.s1[0] = old_s1 + w_total * delta
        stats.s2[0] = stats.s2[0] + Decimal("2") * delta * old_s1 + w_total * delta * delta
        for k in range(1, FEATURE_COUNT):
            stats.cross[0][k] = stats.cross[0][k] + delta * stats.s1[k]
            stats.cross[k][0] = stats.cross[0][k]
        stats.sxy[0] = stats.sxy[0] + delta * stats.sy
        stats.impedance_anchor = new_anchor

    # ------------------------------------------------------------------ stats
    def empty_stats(self, rule_version: str, band_hz: float) -> BandSufficientStats:
        return BandSufficientStats(rule_version=rule_version, band_hz=band_hz)

    def entry_stats(self, entry: LedgerEntry, rule: AcousticRuleVersion) -> BandSufficientStats:
        """Build a self-contained single-entry stats object anchored at its own raw impedance."""
        stats = self.empty_stats(entry.rule_version, entry.band_hz)
        w = _dec(entry.sample_weight)
        if w <= Decimal("0"):
            return stats
        feats = list(extract_raw_features(entry, rule))
        raw_impedance = feats[0]
        stats.impedance_anchor = raw_impedance
        feats[0] = Decimal("0")  # x - anchor == 0 for a single-entry object
        y = _dec(entry.target_relevance)
        stats.count = 1
        stats.weight_sum = w
        stats.sy = w * y
        stats.sy2 = w * y * y
        for j, fj in enumerate(feats):
            stats.s1[j] = w * fj
            stats.s2[j] = w * fj * fj
            stats.sxy[j] = w * fj * y
            for k, fk in enumerate(feats):
                stats.cross[j][k] = w * fj * fk
        agg = _WallAggregate(
            count=1, weight_sum=w,
            swr_sum=w * _dec(entry.standing_wave_ratio),
            alpha_sum=w * _dec(entry.absorption_alpha),
        )
        stats.walls[entry.wall_id] = agg
        return stats

    def merge_stats(self, left: BandSufficientStats, right: BandSufficientStats) -> BandSufficientStats:
        """Associative, commutative merge of two stats for the same (version, band).

        Both operands keep their own impedance anchor; they are rebased onto the smaller anchor
        before the small-scale moments are summed. This mirrors the shard reducer and makes the
        result independent of how entries are split into batches or of their arrival order.
        Inputs are never mutated.
        """
        if left.key != right.key:
            raise ValueError(f"Cannot merge incompatible stats partitions: {left.key} vs {right.key}")
        if left.count == 0:
            return right
        if right.count == 0:
            return left
        anchor = min(left.impedance_anchor, right.impedance_anchor)  # type: ignore[type-var]
        l_copy = self._clone_stats(left)
        r_copy = self._clone_stats(right)
        self._rebase_impedance_moments(l_copy, anchor)
        self._rebase_impedance_moments(r_copy, anchor)
        merged = self.empty_stats(left.rule_version, left.band_hz)
        merged.impedance_anchor = anchor
        merged.count = l_copy.count + r_copy.count
        merged.weight_sum = l_copy.weight_sum + r_copy.weight_sum
        merged.sy = l_copy.sy + r_copy.sy
        merged.sy2 = l_copy.sy2 + r_copy.sy2
        for j in range(FEATURE_COUNT):
            merged.s1[j] = l_copy.s1[j] + r_copy.s1[j]
            merged.s2[j] = l_copy.s2[j] + r_copy.s2[j]
            merged.sxy[j] = l_copy.sxy[j] + r_copy.sxy[j]
            for k in range(FEATURE_COUNT):
                merged.cross[j][k] = l_copy.cross[j][k] + r_copy.cross[j][k]
        for wall_id in set(l_copy.walls) | set(r_copy.walls):
            la, ra = l_copy.walls.get(wall_id), r_copy.walls.get(wall_id)
            if la is None:
                merged.walls[wall_id] = _WallAggregate(
                    ra.count, ra.weight_sum, ra.swr_sum, ra.alpha_sum  # type: ignore[union-attr]
                )
            elif ra is None:
                merged.walls[wall_id] = _WallAggregate(
                    la.count, la.weight_sum, la.swr_sum, la.alpha_sum
                )
            else:
                merged.walls[wall_id] = _WallAggregate(
                    la.count + ra.count, la.weight_sum + ra.weight_sum,
                    la.swr_sum + ra.swr_sum, la.alpha_sum + ra.alpha_sum,
                )
        return merged

    @staticmethod
    def _clone_stats(stats: BandSufficientStats) -> BandSufficientStats:
        clone = BandSufficientStats(
            rule_version=stats.rule_version, band_hz=stats.band_hz,
            count=stats.count, weight_sum=stats.weight_sum,
            impedance_anchor=stats.impedance_anchor,
            s1=list(stats.s1), s2=list(stats.s2), sxy=list(stats.sxy),
            cross=[row[:] for row in stats.cross], sy=stats.sy, sy2=stats.sy2,
            walls={
                wall_id: _WallAggregate(a.count, a.weight_sum, a.swr_sum, a.alpha_sum)
                for wall_id, a in stats.walls.items()
            },
        )
        return clone

    def fold_entry(self, stats: BandSufficientStats, entry: LedgerEntry, rule: AcousticRuleVersion) -> None:
        """Fold one ledger entry in place via the associative single-entry merge."""
        if entry.rule_version != stats.rule_version or entry.band_hz != stats.band_hz:
            raise ValueError("ledger entry does not match stats partition")
        if _dec(entry.sample_weight) <= Decimal("0"):
            return
        single = self.entry_stats(entry, rule)
        base = stats if stats.count > 0 else self.empty_stats(stats.rule_version, stats.band_hz)
        merged = self.merge_stats(base, single)
        stats.impedance_anchor = merged.impedance_anchor
        stats.count = merged.count
        stats.weight_sum = merged.weight_sum
        stats.sy = merged.sy
        stats.sy2 = merged.sy2
        stats.s1 = merged.s1
        stats.s2 = merged.s2
        stats.sxy = merged.sxy
        stats.cross = merged.cross
        stats.walls = merged.walls

    def fold_entries(
        self,
        entries: Iterable[LedgerEntry],
        rule: AcousticRuleVersion,
        stats_map: dict[tuple[str, float], BandSufficientStats] | None = None,
    ) -> dict[tuple[str, float], BandSufficientStats]:
        out: dict[tuple[str, float], BandSufficientStats] = stats_map if stats_map is not None else {}
        for entry in entries:
            if entry.status != "ACTIVE":
                continue
            key = (entry.rule_version, entry.band_hz)
            stats = out.get(key)
            if stats is None:
                stats = self.empty_stats(entry.rule_version, entry.band_hz)
                out[key] = stats
            self.fold_entry(stats, entry, rule)
        return out

    # -------------------------------------------------------------- calibration
    def fit_calibration(self, stats: BandSufficientStats, rule: AcousticRuleVersion) -> BandCalibration | None:
        """Closed-form weighted ridge regression on standardized features, fully split-invariant."""
        if stats.count <= 0 or stats.weight_sum <= Decimal("0"):
            return None
        with localcontext() as ctx:
            ctx.prec = self._prec
            w_total = stats.weight_sum
            # The impedance moments are stored relative to this anchor; other channels use raw
            # (already small) features. No large-number subtraction ever occurs here.
            anchor = stats.impedance_anchor if stats.impedance_anchor is not None else Decimal("0")
            y_mean = stats.sy / w_total
            floor = max(_dec(rule.scale_floor), Decimal("1e-15"))

            # Weighted means in the internal (anchor-centered for channel 0) feature space.
            internal_means = [stats.s1[j] / w_total for j in range(FEATURE_COUNT)]

            stds: list[Decimal] = []
            for j in range(FEATURE_COUNT):
                variance = max(Decimal("0"), stats.s2[j] / w_total - internal_means[j] * internal_means[j])
                stds.append(variance.sqrt() if variance > floor * floor else Decimal("0"))

            def covariance(j: int, k: int) -> Decimal:
                return stats.cross[j][k] / w_total - internal_means[j] * internal_means[k]

            def z_moment_jk(j: int, k: int) -> Decimal:
                if stds[j] <= Decimal("0") or stds[k] <= Decimal("0"):
                    return Decimal("0")
                return covariance(j, k) / (stds[j] * stds[k])

            def z_moment_jy(j: int) -> Decimal:
                if stds[j] <= Decimal("0"):
                    return Decimal("0")
                cov_jy = stats.sxy[j] / w_total - internal_means[j] * y_mean
                return cov_jy / stds[j]

            matrix: list[list[Decimal]] = [
                [z_moment_jk(j, k) for k in range(FEATURE_COUNT)]
                for j in range(FEATURE_COUNT)
            ]
            rhs = [z_moment_jy(j) for j in range(FEATURE_COUNT)]
            for j in range(FEATURE_COUNT):
                matrix[j][j] += _RIDGE_LAMBDA
            beta_std = _solve_linear_system(matrix, rhs)
            for j in range(FEATURE_COUNT):
                if stds[j] <= Decimal("0"):
                    beta_std[j] = Decimal("0")

            # beta_raw maps the internal features (anchor-centered impedance) to the target; the
            # intercept is derived on the same scale, so any common baseline offset cancels exactly.
            beta_raw = [
                (beta_std[j] / stds[j]) if stds[j] > Decimal("0") else Decimal("0")
                for j in range(FEATURE_COUNT)
            ]
            intercept = y_mean - sum(beta_raw[j] * internal_means[j] for j in range(FEATURE_COUNT))

            ss_total = max(Decimal("0"), stats.sy2 / w_total - y_mean * y_mean)
            beta_a_beta = sum(
                beta_std[j] * sum(matrix[j][k] * beta_std[k] for k in range(FEATURE_COUNT))
                for j in range(FEATURE_COUNT)
            ) - _RIDGE_LAMBDA * sum(b * b for b in beta_std)
            ss_res = stats.sy2 / w_total - y_mean * y_mean - Decimal("2") * sum(
                beta_std[j] * rhs[j] for j in range(FEATURE_COUNT)
            ) + beta_a_beta
            ss_res = max(Decimal("0"), ss_res)
            r_squared = Decimal("1") - ss_res / ss_total if ss_total > floor * floor else Decimal("1")
            r_squared = max(Decimal("-1"), min(Decimal("1"), r_squared))

            # Report interpretable absolute-scale means; restore the impedance mean to raw Rayl.
            reported_means = list(internal_means)
            reported_means[0] = internal_means[0] + anchor
            return BandCalibration(
                rule_version=stats.rule_version,
                band_hz=stats.band_hz,
                sample_count=stats.count,
                weight_sum=_qfloat(w_total),
                feature_names=FEATURE_NAMES,
                feature_means=tuple(_qfloat(m) for m in reported_means),
                feature_stds=tuple(_qfloat(s) for s in stds),
                standardized_weights=tuple(_qfloat(b) for b in beta_std),
                raw_weights=tuple(_qfloat(b) for b in beta_raw),
                intercept=_qfloat(intercept),
                cutoff_calibration=_qfloat(beta_std[2]),
                ridge_lambda=_qfloat(_RIDGE_LAMBDA),
                r_squared=_qfloat(r_squared),
            )

    # ------------------------------------------------------------- wall screening
    def screen_walls(
        self,
        stats: BandSufficientStats,
        rule: AcousticRuleVersion,
    ) -> tuple[list[WallLeakSummary], set[str]]:
        """Deterministic per-band robust leak screen computed from ledger aggregates only."""
        if not stats.walls:
            return [], set()
        raw: list[tuple[str, int, Decimal, Decimal, Decimal]] = []
        for wall_id in sorted(stats.walls):
            agg = stats.walls[wall_id]
            if agg.count <= 0 or agg.weight_sum <= Decimal("0"):
                continue
            mean_swr = agg.swr_sum / agg.weight_sum
            mean_alpha = agg.alpha_sum / agg.weight_sum
            leak_index = mean_swr + max(Decimal("0"), Decimal("0.95") - mean_alpha) * Decimal("4")
            raw.append((wall_id, agg.count, mean_swr, mean_alpha, leak_index))
        if not raw:
            return [], set()

        leak_values = [r[4] for r in raw]
        med = statistics.median(leak_values)
        abs_devs = [abs(v - med) for v in leak_values]
        mad = statistics.median(abs_devs)
        if mad > Decimal("1e-9"):
            scale = Decimal("1.4826") * mad
        elif len(leak_values) > 1:
            mean_v = sum(leak_values, Decimal("0")) / Decimal(len(leak_values))
            variance = sum((v - mean_v) ** 2 for v in leak_values) / Decimal(len(leak_values))
            scale = variance.sqrt()
        else:
            scale = Decimal("0")

        telemetry: list[WallLeakSummary] = []
        quarantined: set[str] = set()
        ceiling = _dec(self._policy.hard_leak_ceiling)
        z_threshold = _dec(rule.leak_z_threshold)
        for wall_id, count, mean_swr, mean_alpha, leak_index in raw:
            z_score = (leak_index - med) / scale if scale > Decimal("1e-9") else Decimal("0")
            hard_hit = leak_index > ceiling
            z_hit = z_score > z_threshold
            is_q = hard_hit or z_hit
            reason = None
            if hard_hit:
                reason = "hard_leak_ceiling_exceeded"
            elif z_hit:
                reason = "robust_drift_z_threshold_exceeded"
            if is_q:
                quarantined.add(wall_id)
            telemetry.append(
                WallLeakSummary(
                    wall_id=wall_id, sample_count=count, mean_swr=_qfloat(mean_swr),
                    mean_absorption=_qfloat(mean_alpha), leak_index=_qfloat(leak_index),
                    robust_z_score=_qfloat(z_score), is_quarantined=is_q, reason=reason,
                )
            )
        return telemetry, quarantined

    # ----------------------------------------------------------------- readiness
    def evaluate_readiness(self, stats: BandSufficientStats) -> BandReadiness:
        """Decide publish-vs-hold purely from durable ledger evidence; explain every reason."""
        reasons: list[str] = []
        weight_sum = _qfloat(stats.weight_sum)
        distinct_walls = len(stats.walls)
        if stats.count < self._policy.min_active_samples:
            reasons.append(
                f"insufficient_active_samples:{stats.count}<{self._policy.min_active_samples}"
            )
        if stats.weight_sum < _dec(self._policy.min_weight_sum):
            reasons.append(
                f"insufficient_weight_sum:{weight_sum:.6f}<{self._policy.min_weight_sum}"
            )
        if distinct_walls < self._policy.min_distinct_walls:
            reasons.append(
                f"insufficient_distinct_walls:{distinct_walls}<{self._policy.min_distinct_walls}"
            )
        return BandReadiness(
            band_hz=stats.band_hz, ready=not reasons, active_samples=stats.count,
            weight_sum=weight_sum, distinct_walls=distinct_walls,
            reasons=tuple(reasons), policy=self._policy,
        )

    # --------------------------------------------------------------------- board
    def build_board(
        self,
        stats: BandSufficientStats,
        entries: Sequence[LedgerEntry],
        rule: AcousticRuleVersion,
        include_draft: bool = False,
    ) -> BandBoard:
        """Publish the per-band board. Calibration is identical for any split/order/restart."""
        readiness = self.evaluate_readiness(stats)
        telemetry, quarantined = self.screen_walls(stats, rule)
        calibration = self.fit_calibration(stats, rule)

        if not readiness.ready and not include_draft:
            return BandBoard(
                rule_version=stats.rule_version, band_hz=stats.band_hz,
                readiness=readiness, calibration=None,
                wall_telemetry=tuple(telemetry),
                quarantined_walls=tuple(sorted(quarantined)),
                ranked_candidates=(), weight_sum=0.0,
            )
        if calibration is None:
            return BandBoard(
                rule_version=stats.rule_version, band_hz=stats.band_hz,
                readiness=readiness, calibration=None,
                wall_telemetry=tuple(telemetry),
                quarantined_walls=tuple(sorted(quarantined)),
                ranked_candidates=(), weight_sum=0.0,
            )

        active_entries = [e for e in entries if e.status == "ACTIVE"]
        # Scoring uses the same running anchor as the stored moments, so any common baseline
        # offset cancels and boards are split/order/restart invariant.
        anchor = stats.impedance_anchor if stats.impedance_anchor is not None else Decimal("0")
        raw_beta = calibration.raw_weights
        intercept = calibration.intercept

        scored: list[tuple[LedgerEntry, float, bool, str | None]] = []
        for entry in active_entries:
            feats = list(extract_raw_features(entry, rule))
            feats[0] = feats[0] - anchor
            score = _dec(intercept) + sum(_dec(raw_beta[j]) * f for j, f in enumerate(feats))
            score_float = _qfloat(score) + float(entry.raw_logit)
            is_q = entry.wall_id in quarantined
            reason: str | None = None
            if is_q:
                reason = next(
                    (t.reason for t in telemetry if t.wall_id == entry.wall_id and t.reason),
                    "wall_quarantined",
                )
            scored.append((entry, score_float, not is_q, reason))

        ordered = sorted(
            scored,
            key=lambda row: (
                0 if row[2] else 1,
                -row[1],
                row[0].wall_id,
                row[0].wedge_id,
                row[0].slot_index,
                row[0].ledger_id,
            ),
        )
        # Softmax must run over the final deterministic board order so that weights never depend
        # on ledger insertion order or how the group was split into batches.
        ordered_active_scores = [row[1] for row in ordered if row[2]]
        softmax = _max_shifted_softmax(ordered_active_scores, rule.weight_temperature)
        ranked: list[RankedCandidate] = []
        score_cursor = 0
        rank_cursor = 0
        for entry, score_float, is_active, reason in ordered:
            if is_active:
                weight = softmax[score_cursor]
                score_cursor += 1
                rank_cursor += 1
                rank = rank_cursor
            else:
                weight = 0.0
                rank = 0
            ranked.append(
                RankedCandidate(
                    rank=rank, candidate_id=entry.ledger_id, wedge_id=entry.wedge_id,
                    wall_id=entry.wall_id, band_hz=entry.band_hz,
                    wedge_family=entry.wedge_family, combined_score=score_float,
                    normalized_weight=weight, active=is_active, quarantine_reason=reason,
                )
            )
        return BandBoard(
            rule_version=stats.rule_version, band_hz=stats.band_hz,
            readiness=readiness, calibration=calibration,
            wall_telemetry=tuple(telemetry),
            quarantined_walls=tuple(sorted(quarantined)),
            ranked_candidates=tuple(ranked),
            weight_sum=round(sum(r.normalized_weight for r in ranked if r.active), 12),
        )
