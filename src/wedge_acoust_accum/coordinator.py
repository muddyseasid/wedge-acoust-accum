from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Iterable, Mapping

from .acoustic_ver_wal.dto import AcousticRuleVersion, RollbackReceipt
from .acoustic_ver_wal.facade import AcousticVersionWalStore
from .band_calib_rank import BandCalibrationRanker
from .band_calib_rank.dto import BandBoard, BandReadinessPolicy, BandSufficientStats, LedgerEntry
from .chamber_band_intake.dto import IntakePolicy, WedgeCandidate
from .chamber_band_intake.facade import ChamberBandIntakeService, parse_candidate_dict
from .cutoff_score_accum.facade import CutoffScoreAccumulator
from .echo_leak_guard.facade import EchoLeakGuardService
from .impedance_mask_norm.facade import ImpedanceMaskNormalizer
from .wedge_rank_reducer.dto import ShardAccumulator
from .wedge_rank_reducer.facade import WedgeRankReducer

_REPLAY_CACHE_LIMIT = 64


@dataclass(frozen=True, slots=True)
class BatchAlignmentOutcome:
    """End-to-end result of aligning one acoustic wedge candidate batch."""

    batch_key: str
    rule_version: str
    already_committed: bool
    active_count: int
    masked_count: int
    future_leaked_count: int
    watermark_ts: float
    accumulator_digest: str
    step_index: int
    weights: tuple[float, float, float, float]
    quarantined_walls: tuple[str, ...]
    top_wedges: tuple[dict[str, object], ...]
    band_calibrations: tuple[dict[str, object], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_key": self.batch_key, "rule_version": self.rule_version,
            "already_committed": self.already_committed, "active_count": self.active_count,
            "masked_count": self.masked_count, "future_leaked_count": self.future_leaked_count,
            "watermark_ts": self.watermark_ts, "accumulator_digest": self.accumulator_digest,
            "step_index": self.step_index, "weights": list(self.weights),
            "quarantined_walls": list(self.quarantined_walls), "top_wedges": list(self.top_wedges),
            "band_calibrations": list(self.band_calibrations),
        }


class AcousticAlignmentCoordinator:
    """Coordinates intake, normalization, shard reduction, gradient accumulation, echo guard, WAL,
    and the split/order/restart-invariant per-band calibration boards."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        intake_policy: IntakePolicy | None = None,
        readiness_policy: BandReadinessPolicy | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._store = AcousticVersionWalStore(db_path=db_path)
        self._intake = ChamberBandIntakeService(policy=intake_policy)
        self._normalizer = ImpedanceMaskNormalizer()
        self._reducer = WedgeRankReducer()
        self._guard = EchoLeakGuardService()
        self._ranker = BandCalibrationRanker(readiness_policy=readiness_policy)
        self._accumulator = CutoffScoreAccumulator(rule=self._store.get_active_rule())
        self._buckets: dict[tuple[str, float, str], ShardAccumulator] = {}
        self._batch_active_cache: dict[str, tuple[WedgeCandidate, ...]] = {}
        self._quarantined_walls: set[str] = set()
        self._total_future_blocked = 0
        self._total_masked = 0
        # Durable per-band sufficient statistics; candidate detail lives only in the SQLite ledger
        # so peak memory stays O(distinct bands) instead of growing with retained history.
        self._band_stats: dict[tuple[str, float], BandSufficientStats] = {}
        self._replay_persisted_state()

    @property
    def store(self) -> AcousticVersionWalStore:
        return self._store

    @property
    def ranker(self) -> BandCalibrationRanker:
        return self._ranker

    def close(self) -> None:
        with self._lock:
            self._store.close()

    def register_rule(
        self,
        rule: AcousticRuleVersion,
        activate: bool = False,
        expected_active_version: str | None = None,
    ) -> AcousticRuleVersion:
        with self._lock:
            saved = self._store.register_rule_version(
                rule, activate=activate, expected_active_version=expected_active_version
            )
            if activate:
                self._propagate_version_switch(saved, reset_weights=True)
            return saved

    def align_batch(
        self,
        batch_key: str,
        candidates: Iterable[WedgeCandidate | Mapping[str, object]],
        reference_watermark_ts: float | None = None,
        chamber_id: str = "CH-01",
    ) -> BatchAlignmentOutcome:
        """Ingest, normalize, reduce, accumulate gradients, screen echo leaks, and persist idempotently."""
        with self._lock:
            parsed = [c if isinstance(c, WedgeCandidate) else parse_candidate_dict(c) for c in candidates]
            rule = self._store.get_active_rule()
            if rule.rule_version != self._accumulator.rule.rule_version:
                self._propagate_version_switch(rule, reset_weights=True)

            intake_res = self._intake.ingest_batch(
                parsed, reference_watermark_ts=reference_watermark_ts, chamber_id=chamber_id
            )
            self._normalizer.normalize_intake(intake_res, rule)
            batch_buckets, batch_masked = self._reducer.reduce_candidates(intake_res.active_candidates, rule)
            merged = self._reducer.merge_shard_maps([self._buckets, batch_buckets])
            prelim = self._reducer.finalize_report(
                merged, rule, batch_masked + len(intake_res.masked_candidates)
            )

            ledger_rows = [
                self._candidate_to_ledger_row(c, batch_key, rule.rule_version)
                for c in intake_res.active_candidates
            ]
            receipt = self._store.commit_band_batch(
                batch_key, rule.rule_version, len(intake_res.active_candidates),
                len(intake_res.masked_candidates), intake_res.watermark_ts, prelim.digest,
                ledger_rows,
                {"chamber_id": intake_res.chamber_id, "future_leaked": len(intake_res.future_leaked_ids)},
            )

            if receipt.already_committed:
                guard_rep = self._guard.evaluate_and_rank(
                    intake_res.active_candidates, rule, model_weights=self._accumulator.weights,
                    snapshots=prelim.snapshots,
                )
                snap = self._accumulator.snapshot_state()
                return BatchAlignmentOutcome(
                    batch_key, receipt.rule_version, True, len(intake_res.active_candidates),
                    len(intake_res.masked_candidates), len(intake_res.future_leaked_ids),
                    intake_res.watermark_ts, receipt.accumulator_digest, snap.step_index, snap.weights,
                    tuple(sorted(self._quarantined_walls)),
                    self._top_items(guard_rep.ranked_wedges),
                    self._band_calibration_summaries(rule),
                )

            # Durable commit succeeded first; in-memory mirrors are rebuilt from the ledger on restart.
            self._buckets = merged
            self._total_future_blocked += len(intake_res.future_leaked_ids)
            self._total_masked += len(intake_res.masked_candidates)
            self._cache_batch_active(batch_key, intake_res.active_candidates)
            self._fold_ledger_entries(
                [self._row_to_ledger_entry(row) for row in ledger_rows], rule
            )

            self._accumulator.accumulate_micro_batch(intake_res.active_candidates, rule=rule)
            step_res = self._accumulator.step()
            guard_rep = self._guard.evaluate_and_rank(
                intake_res.active_candidates, rule, step_result=step_res, snapshots=prelim.snapshots
            )
            self._quarantined_walls.update(q.wall_id for q in guard_rep.quarantined_walls)
            self._store.save_checkpoint(
                f"ckpt-{rule.rule_version}-{step_res.step_index}-{batch_key}", rule.rule_version,
                step_res.step_index, step_res.weights, prelim.digest, self._quarantined_walls,
            )
            return BatchAlignmentOutcome(
                batch_key, rule.rule_version, False, len(intake_res.active_candidates),
                len(intake_res.masked_candidates), len(intake_res.future_leaked_ids),
                intake_res.watermark_ts, prelim.digest, step_res.step_index, step_res.weights,
                tuple(sorted(self._quarantined_walls)),
                self._top_items(guard_rep.ranked_wedges),
                self._band_calibration_summaries(rule),
            )

    def retract_batch(self, batch_key: str) -> dict[str, object]:
        """Retract a previously committed late-band batch from ledger, buckets, and WAL atomically."""
        with self._lock:
            rule = self._store.get_active_rule()
            retracted_rows = self._store.iter_ledger_rows(active_only=True)
            retracted_entries = [
                self._row_to_ledger_entry(row)
                for row in retracted_rows if row["batch_key"] == batch_key
            ]
            retracted = self._batch_active_cache.pop(batch_key, ())
            self._buckets = self._reducer.retract_candidates(self._buckets, retracted, rule)
            self._store.mark_ledger_retracted(batch_key)
            self._rebuild_band_stats(rule)
            report = self._reducer.finalize_report(self._buckets, rule)
            updated = self._store.retract_band_commit(batch_key, len(retracted_entries), report.digest)
            return {
                "batch_key": updated.batch_key, "status": updated.status,
                "retracted_count": updated.retracted_count, "accumulator_digest": updated.accumulator_digest,
            }

    def rollback_version(
        self,
        target_version: str,
        expected_current_version: str,
        reason: str = "api-rollback",
    ) -> RollbackReceipt:
        """Atomically roll back active rule in SQLite WAL and isolate stale downstream accumulators."""
        with self._lock:
            receipt = self._store.rollback_rule_version(target_version, expected_current_version, reason=reason)
            self._propagate_version_switch(self._store.get_active_rule(), reset_weights=True)
            return receipt

    def get_band_board(
        self,
        band_hz: float,
        chamber_id: str | None = None,
        include_draft: bool = False,
    ) -> BandBoard:
        """Publish the restart-reproducible per-band calibration board with an explicit readiness basis."""
        with self._lock:
            rule = self._store.get_active_rule()
            key = (rule.rule_version, float(band_hz))
            stats = self._band_stats.get(key) or self._ranker.empty_stats(rule.rule_version, float(band_hz))
            # The board always reads the durable ledger so any split/order/restart sees the same
            # full candidate population for the band and therefore identical softmax denominators.
            rows = self._store.iter_ledger_rows(
                rule_version=rule.rule_version, band_hz=float(band_hz), active_only=True
            )
            entries = [self._row_to_ledger_entry(row) for row in rows]
            if chamber_id is not None:
                entries = [e for e in entries if e.chamber_id == chamber_id]
            return self._ranker.build_board(stats, entries, rule, include_draft=include_draft)

    def list_band_boards(self, include_draft: bool = False) -> list[BandBoard]:
        """Return every known band board for the active rule version in deterministic band order."""
        with self._lock:
            rule = self._store.get_active_rule()
            band_keys = sorted(
                band_hz for (version, band_hz) in self._band_stats if version == rule.rule_version
            )
            return [self.get_band_board(band_hz, include_draft=include_draft) for band_hz in band_keys]

    def get_state_snapshot(self, chamber_id: str = "CH-01") -> dict[str, object]:
        with self._lock:
            rule = self._store.get_active_rule()
            acc_snap = self._accumulator.snapshot_state()
            ckpt = self._store.latest_checkpoint(rule.rule_version)
            wm = self._intake.get_watermark(chamber_id)
            report = self._reducer.finalize_report(self._buckets, rule)
            return {
                "active_rule": rule.to_dict(), "step_index": acc_snap.step_index,
                "weights": list(acc_snap.weights), "pending_active_count": acc_snap.pending_active_count,
                "isolation_events": acc_snap.isolation_events, "watermark_ts": wm.watermark_ts if wm else 0.0,
                "active_buckets": len(report.snapshots), "accumulator_digest": report.digest,
                "latest_checkpoint_id": ckpt.checkpoint_id if ckpt else None,
                "quarantined_walls": sorted(self._quarantined_walls),
                "band_readiness_policy": self._ranker.readiness_policy.to_dict(),
                "tracked_bands": [
                    {"band_hz": band_hz, "active_samples": stats.count, "weight_sum": float(stats.weight_sum)}
                    for (version, band_hz), stats in sorted(self._band_stats.items(), key=lambda kv: kv[0][1])
                    if version == rule.rule_version
                ],
            }

    def get_audit_report(self, limit: int = 25) -> dict[str, object]:
        with self._lock:
            return {
                "registered_versions": [r.rule_version for r in self._store.list_rules()],
                "active_version": self._store.get_active_rule().rule_version,
                "total_masked_isolated": self._total_masked,
                "total_future_leaks_blocked": self._total_future_blocked,
                "quarantined_walls": sorted(self._quarantined_walls),
                "version_isolation_events": [
                    {
                        "previous_version": e.previous_version, "new_version": e.new_version,
                        "discarded_pending_samples": e.discarded_pending_samples, "weights_reset": e.weights_reset,
                    }
                    for e in self._accumulator.recent_isolation_events()
                ],
                "recent_commits": [
                    {
                        "batch_key": c.batch_key, "rule_version": c.rule_version, "status": c.status,
                        "active_count": c.active_count, "masked_count": c.masked_count,
                        "retracted_count": c.retracted_count, "accumulator_digest": c.accumulator_digest,
                    }
                    for c in self._store.list_commits(limit=limit)
                ],
            }

    # ------------------------------------------------------------------ helpers
    def _replay_persisted_state(self) -> None:
        """Rebuild every in-memory aggregate deterministically from the durable SQLite ledger."""
        ordered_commits = self._store.iter_committed_batches()
        active_rule = self._store.get_active_rule()
        rule_cache = {r.rule_version: r for r in self._store.list_rules()}
        ledger_rows = self._store.iter_ledger_rows(active_only=False)
        rows_by_batch: dict[str, list[dict[str, object]]] = {}
        for row in ledger_rows:
            rows_by_batch.setdefault(str(row["batch_key"]), []).append(row)

        for commit in ordered_commits:
            rule = rule_cache.get(commit.rule_version)
            if rule is None:
                continue
            rows = rows_by_batch.get(commit.batch_key, [])
            if commit.status == "COMMITTED":
                entries = [self._row_to_ledger_entry(row) for row in rows]
                self._replay_legacy_batch(entries, rule, commit.batch_key, commit.watermark_ts)
                if rule.rule_version == active_rule.rule_version:
                    self._fold_ledger_entries(entries, rule)
            self._intake.register_watermark(
                self._chamber_from_rows(rows), float(commit.watermark_ts)
            )
        self._total_masked = sum(c.masked_count for c in ordered_commits if c.status == "COMMITTED")
        self._total_future_blocked = 0

    def _replay_legacy_batch(
        self,
        entries: list[LedgerEntry],
        rule: AcousticRuleVersion,
        batch_key: str,
        watermark_ts: float,
    ) -> None:
        candidates = tuple(self._entry_to_candidate(e) for e in entries)
        self._cache_batch_active(batch_key, candidates)
        if candidates:
            batch_buckets, _ = self._reducer.reduce_candidates(candidates, rule)
            self._buckets = self._reducer.merge_shard_maps([self._buckets, batch_buckets])
            self._accumulator.accumulate_micro_batch(candidates, rule=rule)
            self._accumulator.step()
            guard_rep = self._guard.evaluate_and_rank(candidates, rule)
            self._quarantined_walls.update(q.wall_id for q in guard_rep.quarantined_walls)

    def _fold_ledger_entries(self, entries: list[LedgerEntry], rule: AcousticRuleVersion) -> None:
        for entry in entries:
            if entry.status != "ACTIVE":
                continue
            key = (entry.rule_version, entry.band_hz)
            stats = self._band_stats.get(key)
            if stats is None:
                stats = self._ranker.empty_stats(entry.rule_version, entry.band_hz)
                self._band_stats[key] = stats
            self._ranker.fold_entry(stats, entry, rule)

    def _rebuild_band_stats(self, rule: AcousticRuleVersion) -> None:
        self._band_stats.clear()
        rows = self._store.iter_ledger_rows(
            rule_version=rule.rule_version, active_only=True
        )
        entries = [self._row_to_ledger_entry(row) for row in rows]
        self._fold_ledger_entries(entries, rule)

    def _band_calibration_summaries(self, rule: AcousticRuleVersion) -> tuple[dict[str, object], ...]:
        out: list[dict[str, object]] = []
        for (version, band_hz), stats in sorted(self._band_stats.items(), key=lambda kv: kv[0][1]):
            if version != rule.rule_version:
                continue
            calibration = self._ranker.fit_calibration(stats, rule)
            readiness = self._ranker.evaluate_readiness(stats)
            out.append({
                "band_hz": band_hz,
                "ready": readiness.ready,
                "reasons": list(readiness.reasons),
                "cutoff_calibration": calibration.cutoff_calibration if calibration else None,
                "r_squared": calibration.r_squared if calibration else None,
                "sample_count": stats.count,
            })
        return tuple(out)

    def _cache_batch_active(self, batch_key: str, candidates: tuple[WedgeCandidate, ...]) -> None:
        if len(self._batch_active_cache) >= _REPLAY_CACHE_LIMIT:
            self._batch_active_cache.pop(next(iter(self._batch_active_cache)), None)
        self._batch_active_cache[batch_key] = candidates

    def _propagate_version_switch(self, new_rule: AcousticRuleVersion, reset_weights: bool = True) -> None:
        self._accumulator.switch_version(new_rule, reset_weights=reset_weights)
        self._buckets.clear()
        self._batch_active_cache.clear()
        self._quarantined_walls.clear()
        self._band_stats.clear()
        rows = self._store.iter_ledger_rows(
            rule_version=new_rule.rule_version, active_only=True
        )
        self._fold_ledger_entries([self._row_to_ledger_entry(row) for row in rows], new_rule)

    @staticmethod
    def _chamber_from_rows(rows: list[dict[str, object]]) -> str:
        return str(rows[0]["chamber_id"]) if rows else "CH-01"

    @staticmethod
    def _candidate_to_ledger_row(cand: WedgeCandidate, batch_key: str, rule_version: str) -> dict[str, object]:
        return {
            "ledger_id": cand.candidate_id, "batch_key": batch_key, "rule_version": rule_version,
            "band_hz": cand.band_hz, "chamber_id": cand.chamber_id, "wall_id": cand.wall_id,
            "slot_index": cand.slot_index, "wedge_id": cand.wedge_id,
            "wedge_family": cand.wedge_family, "event_ts": cand.event_ts,
            "sample_weight": cand.sample_weight, "impedance_rayl": cand.impedance_rayl,
            "absorption_alpha": cand.absorption_alpha, "cutoff_hz_measured": cand.cutoff_hz_measured,
            "cavity_damping": cand.cavity_damping, "standing_wave_ratio": cand.standing_wave_ratio,
            "target_relevance": cand.target_relevance, "raw_logit": cand.raw_logit,
        }

    @staticmethod
    def _row_to_ledger_entry(row: Mapping[str, object]) -> LedgerEntry:
        return LedgerEntry(
            ledger_id=str(row["ledger_id"]), batch_key=str(row["batch_key"]),
            rule_version=str(row["rule_version"]), band_hz=float(row["band_hz"]),
            chamber_id=str(row["chamber_id"]), wall_id=str(row["wall_id"]),
            slot_index=int(row["slot_index"]), wedge_id=str(row["wedge_id"]),
            wedge_family=str(row["wedge_family"]), event_ts=float(row["event_ts"]),
            sample_weight=float(row["sample_weight"]), impedance_rayl=float(row["impedance_rayl"]),
            absorption_alpha=float(row["absorption_alpha"]),
            cutoff_hz_measured=float(row["cutoff_hz_measured"]),
            cavity_damping=float(row["cavity_damping"]),
            standing_wave_ratio=float(row["standing_wave_ratio"]),
            target_relevance=float(row["target_relevance"]), raw_logit=float(row["raw_logit"]),
            seq=int(row.get("seq", 0)), status=str(row.get("status", "ACTIVE")),
        )

    @staticmethod
    def _entry_to_candidate(entry: LedgerEntry) -> WedgeCandidate:
        return WedgeCandidate(
            candidate_id=entry.ledger_id, chamber_id=entry.chamber_id, wall_id=entry.wall_id,
            slot_index=entry.slot_index, wedge_id=entry.wedge_id, wedge_family=entry.wedge_family,
            band_hz=entry.band_hz, event_ts=entry.event_ts,
            impedance_rayl=entry.impedance_rayl, absorption_alpha=entry.absorption_alpha,
            cutoff_hz_measured=entry.cutoff_hz_measured, cavity_damping=entry.cavity_damping,
            standing_wave_ratio=entry.standing_wave_ratio, target_relevance=entry.target_relevance,
            sample_weight=entry.sample_weight, raw_logit=entry.raw_logit,
        )

    @staticmethod
    def _top_items(ranked: Iterable[object]) -> tuple[dict[str, object], ...]:
        out: list[dict[str, object]] = []
        for item in ranked:
            if not getattr(item, "active"):
                continue
            out.append({
                "rank": getattr(item, "rank"), "wedge_id": getattr(item, "wedge_id"),
                "wall_id": getattr(item, "wall_id"), "band_hz": getattr(item, "band_hz"),
                "normalized_weight": round(float(getattr(item, "normalized_weight")), 8),
            })
            if len(out) >= 5:
                break
        return tuple(out)
