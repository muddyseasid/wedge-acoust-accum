from __future__ import annotations

import math
import random
import unittest

from wedge_acoust_accum.acoustic_ver_wal import AcousticRuleVersion
from wedge_acoust_accum.band_calib_rank import (
    BandCalibrationRanker,
    BandReadinessPolicy,
    LedgerEntry,
)

_BANDS = (63.0, 125.0, 500.0)
_FAMILIES = ("melamine-deep", "fiberglass-highq", "basalt-hybrid")
_WALLS = ("W-NORTH", "W-SOUTH", "W-EAST", "W-WEST", "W-CEIL")


def _entry(idx: int, band_hz: float, *, wall: str | None = None, shift: float = 0.0,
           masked: bool = False, swr: float | None = None, alpha: float | None = None,
           weight: float = 1.0, logit: float = 0.0) -> LedgerEntry:
    rng = random.Random(1000 + idx)
    return LedgerEntry(
        ledger_id=f"c-{idx:04d}", batch_key="b-ref", rule_version="v1", band_hz=band_hz,
        chamber_id="CH-01", wall_id=wall or _WALLS[idx % len(_WALLS)], slot_index=idx % 16,
        wedge_id=f"WDG-{idx:04d}", wedge_family=_FAMILIES[idx % len(_FAMILIES)],
        event_ts=100.0 + idx, sample_weight=weight,
        impedance_rayl=415.0 + rng.uniform(-12.0, 12.0) + shift,
        absorption_alpha=alpha if alpha is not None else rng.uniform(0.92, 0.99),
        cutoff_hz_measured=90.0 + rng.uniform(-8.0, 8.0),
        cavity_damping=rng.uniform(0.8, 0.95),
        standing_wave_ratio=swr if swr is not None else rng.uniform(1.02, 1.15),
        target_relevance=rng.uniform(0.3, 0.95), raw_logit=logit,
        status="RETRACTED" if masked else "ACTIVE",
    )


def _dataset(per_band: int = 12, seed: int = 7) -> list[LedgerEntry]:
    rng = random.Random(seed)
    entries: list[LedgerEntry] = []
    idx = 0
    for band in _BANDS:
        for _ in range(per_band):
            e = _entry(idx, band)
            # Re-randomize through the shared rng so different seeds diverge.
            entries.append(
                LedgerEntry(
                    **{**e.to_row(),
                       "impedance_rayl": 415.0 + rng.uniform(-12.0, 12.0),
                       "absorption_alpha": rng.uniform(0.92, 0.99),
                       "cutoff_hz_measured": 90.0 + rng.uniform(-8.0, 8.0),
                       "cavity_damping": rng.uniform(0.8, 0.95),
                       "standing_wave_ratio": rng.uniform(1.02, 1.15),
                       "target_relevance": rng.uniform(0.3, 0.95),
                       "sample_weight": rng.uniform(0.5, 2.0)}
                )
            )
            idx += 1
    return entries


class TestBandCalibrationRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = AcousticRuleVersion(rule_version="v1", cutoff_hz=100.0, baseline_offset_rayl=1e8)
        self.ranker = BandCalibrationRanker(BandReadinessPolicy(min_active_samples=8, min_weight_sum=4.0))

    def _stats_for(self, entries: list[LedgerEntry], band: float):
        stats_map = self.ranker.fold_entries(entries, self.rule)
        return stats_map[("v1", band)]

    def test_split_and_shuffle_produce_identical_calibration(self) -> None:
        data = _dataset()
        band = 125.0
        band_entries = [e for e in data if e.band_hz == band]

        full_stats = self._stats_for(band_entries, band)
        full_cal = self.ranker.fit_calibration(full_stats, self.rule)

        chunks = [band_entries[:4], band_entries[4:9], band_entries[9:]]
        split_map: dict = {}
        for chunk in chunks:
            self.ranker.fold_entries(chunk, self.rule, split_map)
        split_cal = self.ranker.fit_calibration(split_map[("v1", band)], self.rule)

        shuffled = list(band_entries)
        random.Random(123).shuffle(shuffled)
        shuf_cal = self.ranker.fit_calibration(self._stats_for(shuffled, band), self.rule)

        assert full_cal is not None and split_cal is not None and shuf_cal is not None
        self.assertEqual(full_cal.cutoff_calibration, split_cal.cutoff_calibration)
        self.assertEqual(full_cal.standardized_weights, split_cal.standardized_weights)
        self.assertEqual(full_cal.raw_weights, split_cal.raw_weights)
        self.assertEqual(full_cal.intercept, split_cal.intercept)
        self.assertEqual(full_cal.cutoff_calibration, shuf_cal.cutoff_calibration)
        self.assertEqual(full_cal.standardized_weights, shuf_cal.standardized_weights)

    def test_common_impedance_shift_does_not_change_calibration_or_board(self) -> None:
        data = _dataset()
        band = 125.0
        base = [e for e in data if e.band_hz == band]
        shifted = [
            LedgerEntry(**{**e.to_row(), "impedance_rayl": e.impedance_rayl + 1e8})
            for e in base
        ]
        cal_a = self.ranker.fit_calibration(self._stats_for(base, band), self.rule)
        cal_b = self.ranker.fit_calibration(self._stats_for(shifted, band), self.rule)
        assert cal_a is not None and cal_b is not None
        # Only the unavoidable float64 parsing error of the +1e8 input remains (relative ~1e-10);
        # the standardized calibration itself must be effectively invariant to the common offset.
        for wa, wb in zip(cal_a.standardized_weights, cal_b.standardized_weights):
            self.assertLessEqual(abs(wa - wb) / max(abs(wa), 1e-12), 1e-9)
        self.assertAlmostEqual(cal_a.cutoff_calibration, cal_b.cutoff_calibration, places=10)
        self.assertAlmostEqual(cal_a.feature_means[0] + 1e8, cal_b.feature_means[0], places=6)

        board_a = self.ranker.build_board(self._stats_for(base, band), base, self.rule)
        board_b = self.ranker.build_board(self._stats_for(shifted, band), shifted, self.rule)
        ids_a = [r.candidate_id for r in board_a.ranked_candidates]
        ids_b = [r.candidate_id for r in board_b.ranked_candidates]
        self.assertEqual(ids_a, ids_b)
        for ra, rb in zip(board_a.ranked_candidates, board_b.ranked_candidates):
            self.assertEqual(ra.rank, rb.rank)
            self.assertAlmostEqual(ra.normalized_weight, rb.normalized_weight, places=9)

    def test_ranking_is_strictly_per_band(self) -> None:
        data = _dataset()
        boards = {
            band: self.ranker.build_board(self._stats_for(data, band),
                                          [e for e in data if e.band_hz == band], self.rule)
            for band in _BANDS
        }
        for board in boards.values():
            self.assertTrue(board.readiness.ready)
            self.assertAlmostEqual(board.weight_sum, 1.0, places=12)
            ranks = [r.rank for r in board.ranked_candidates if r.active]
            self.assertEqual(ranks, list(range(1, len(ranks) + 1)))

        # A flood of extreme-logit reports in the 63 Hz band must not touch any other band:
        # each band is ranked strictly from its own calibration and its own softmax denominator.
        extra = [_entry(900 + i, 63.0, logit=1e5) for i in range(12)]
        mixed_stats = self.ranker.fold_entries(
            [e for e in data if e.band_hz == 63.0] + extra, self.rule
        )
        for untouched_band in (125.0, 500.0):
            stats = self._stats_for(data, untouched_band)
            board_after = self.ranker.build_board(
                stats, [e for e in data if e.band_hz == untouched_band], self.rule
            )
            before = boards[untouched_band]
            self.assertEqual(
                [r.candidate_id for r in board_after.ranked_candidates],
                [r.candidate_id for r in before.ranked_candidates],
            )
            self.assertEqual(
                board_after.calibration.standardized_weights,
                before.calibration.standardized_weights,
            )
        # The 63 Hz board still normalizes over only its own band and stays finite.
        low_board = self.ranker.build_board(
            mixed_stats[("v1", 63.0)],
            [e for e in data if e.band_hz == 63.0] + extra, self.rule,
        )
        self.assertAlmostEqual(low_board.weight_sum, 1.0, places=12)
        self.assertTrue(all(math.isfinite(r.normalized_weight) for r in low_board.ranked_candidates))

    def test_masked_and_retracted_entries_have_zero_effect(self) -> None:
        band = 125.0
        clean = [e for e in _dataset() if e.band_hz == band]
        noisy = list(clean) + [
            _entry(5000 + i, band, shift=1e8, masked=True, weight=50.0, logit=1e6)
            for i in range(8)
        ]
        cal_clean = self.ranker.fit_calibration(self._stats_for(clean, band), self.rule)
        cal_noisy = self.ranker.fit_calibration(self._stats_for(noisy, band), self.rule)
        self.assertEqual(cal_clean.standardized_weights, cal_noisy.standardized_weights)
        self.assertEqual(cal_clean.cutoff_calibration, cal_noisy.cutoff_calibration)

    def test_readiness_gate_explains_hold_and_draft_override(self) -> None:
        strict = BandCalibrationRanker(
            BandReadinessPolicy(min_active_samples=16, min_weight_sum=8.0, min_distinct_walls=4)
        )
        band = 125.0
        entries = [e for e in _dataset(per_band=12) if e.band_hz == band]
        stats = strict.fold_entries(entries, self.rule)[("v1", band)]
        held = strict.build_board(stats, entries, self.rule)
        self.assertFalse(held.readiness.ready)
        self.assertTrue(held.ranked_candidates == ())
        self.assertTrue(any("insufficient" in r for r in held.readiness.reasons))
        draft = strict.build_board(stats, entries, self.rule, include_draft=True)
        self.assertTrue(draft.ranked_candidates)
        self.assertFalse(draft.readiness.ready)

    def test_quarantined_wall_excluded_but_deterministic_across_splits(self) -> None:
        band = 125.0
        good = [
            _entry(i, band, wall=f"W-{i % 4}", swr=1.05, alpha=0.97)
            for i in range(12)
        ]
        bad = [
            _entry(200 + i, band, wall="W-CEIL", swr=2.4, alpha=0.55)
            for i in range(4)
        ]
        entries = good + bad
        stats = self._stats_for(entries, band)
        board_one = self.ranker.build_board(stats, entries, self.rule)
        self.assertIn("W-CEIL", board_one.quarantined_walls)
        bad_rows = [r for r in board_one.ranked_candidates if r.wall_id == "W-CEIL"]
        self.assertTrue(bad_rows and all(not r.active and r.normalized_weight == 0.0 for r in bad_rows))
        self.assertAlmostEqual(board_one.weight_sum, 1.0, places=12)

        split_map: dict = {}
        for chunk in (good[:5], good[5:] + bad[:2], bad[2:]):
            self.ranker.fold_entries(chunk, self.rule, split_map)
        board_two = self.ranker.build_board(split_map[("v1", band)], entries, self.rule)
        self.assertEqual(board_one.quarantined_walls, board_two.quarantined_walls)
        self.assertEqual(
            [r.candidate_id for r in board_one.ranked_candidates],
            [r.candidate_id for r in board_two.ranked_candidates],
        )

    def test_weights_are_finite_and_normalized_under_extreme_logits(self) -> None:
        band = 125.0
        entries = [e for e in _dataset() if e.band_hz == band]
        entries[0] = LedgerEntry(**{**entries[0].to_row(), "raw_logit": 1e6})
        entries[1] = LedgerEntry(**{**entries[1].to_row(), "raw_logit": -1e6})
        board = self.ranker.build_board(self._stats_for(entries, band), entries, self.rule)
        weights = [r.normalized_weight for r in board.ranked_candidates if r.active]
        self.assertTrue(all(math.isfinite(w) for w in weights))
        self.assertAlmostEqual(sum(weights), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
