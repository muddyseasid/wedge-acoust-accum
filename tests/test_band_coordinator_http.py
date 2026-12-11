from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
import random
import tempfile
import threading
import unittest

from wedge_acoust_accum.chamber_band_intake import WedgeCandidate
from wedge_acoust_accum.coordinator import AcousticAlignmentCoordinator
from wedge_acoust_accum.http_api import AcousticHttpRouter

_BANDS = (63.0, 125.0, 250.0, 500.0)
_WALLS = ("W-NORTH", "W-SOUTH", "W-EAST", "W-WEST", "W-CEIL")
_FAMILIES = ("melamine-deep", "fiberglass-highq", "basalt-hybrid")


def _candidate(idx: int, band: float, *, shift: float = 0.0, masked: bool = False,
               wall: str | None = None, weight: float | None = None,
               swr: float | None = None, alpha: float | None = None) -> WedgeCandidate:
    rng = random.Random(4242 + idx)
    return WedgeCandidate(
        candidate_id=f"cand-{idx:05d}", chamber_id="CH-01",
        wall_id=wall or _WALLS[idx % len(_WALLS)], slot_index=idx % 32,
        wedge_id=f"WDG-{idx % 23:02d}", wedge_family=_FAMILIES[idx % len(_FAMILIES)],
        band_hz=band, event_ts=100.0 + (idx % 50),
        impedance_rayl=415.0 + rng.uniform(-12.0, 12.0) + shift,
        absorption_alpha=alpha if alpha is not None else rng.uniform(0.92, 0.99),
        cutoff_hz_measured=90.0 + rng.uniform(-8.0, 8.0),
        cavity_damping=rng.uniform(0.8, 0.95),
        standing_wave_ratio=swr if swr is not None else rng.uniform(1.02, 1.14),
        target_relevance=rng.uniform(0.3, 0.95),
        sample_weight=weight if weight is not None else rng.uniform(0.5, 2.0),
        is_maintenance_wall=masked, is_empty_slot=masked, is_padding=masked,
        raw_logit=rng.uniform(-1.0, 1.0),
    )


def _full_dataset(per_band: int = 16) -> list[WedgeCandidate]:
    out: list[WedgeCandidate] = []
    idx = 0
    for band in _BANDS:
        for _ in range(per_band):
            out.append(_candidate(idx, band))
            idx += 1
    return out


def _board_map(coord: AcousticAlignmentCoordinator) -> dict[float, dict]:
    return {b.band_hz: b.to_dict() for b in coord.list_band_boards()}


def _ranking_ids(board: dict) -> list[str]:
    return [r["candidate_id"] for r in board["ranked_candidates"] if r["active"]]


def _calibration(board: dict) -> dict:
    assert board["calibration"] is not None
    return board["calibration"]


class TestCoordinatorSplitInvariance(unittest.TestCase):
    def test_split_batches_match_single_report_per_band(self) -> None:
        data = _full_dataset()
        single = AcousticAlignmentCoordinator(":memory:")
        try:
            single.align_batch("full", data, reference_watermark_ts=200.0)
            full_boards = _board_map(single)
        finally:
            single.close()

        split = AcousticAlignmentCoordinator(":memory:")
        try:
            chunks = [data[:13], data[13:37], data[37:51], data[51:]]
            for i, chunk in enumerate(chunks):
                split.align_batch(f"split-{i}", chunk, reference_watermark_ts=200.0)
            split_boards = _board_map(split)
        finally:
            split.close()

        self.assertEqual(set(full_boards), set(split_boards))
        for band in _BANDS:
            a, b = full_boards[band], split_boards[band]
            self.assertTrue(a["readiness"]["ready"] and b["readiness"]["ready"])
            self.assertEqual(_calibration(a)["standardized_weights"],
                             _calibration(b)["standardized_weights"])
            self.assertEqual(_calibration(a)["cutoff_calibration"],
                             _calibration(b)["cutoff_calibration"])
            self.assertEqual(_calibration(a)["raw_weights"], _calibration(b)["raw_weights"])
            self.assertEqual(_ranking_ids(a), _ranking_ids(b))
            for ra, rb in zip(a["ranked_candidates"], b["ranked_candidates"]):
                self.assertEqual(ra["rank"], rb["rank"])
                self.assertAlmostEqual(ra["normalized_weight"], rb["normalized_weight"], places=12)

    def test_out_of_order_split_batches_keep_calibration_values(self) -> None:
        data = _full_dataset()
        ordered = AcousticAlignmentCoordinator(":memory:")
        try:
            chunks = [data[:20], data[20:44], data[44:]]
            for i, chunk in enumerate(chunks):
                ordered.align_batch(f"o-{i}", chunk, reference_watermark_ts=200.0)
            ordered_boards = _board_map(ordered)
        finally:
            ordered.close()

        shuffled = list(data)
        random.Random(2024).shuffle(shuffled)
        messy = AcousticAlignmentCoordinator(":memory:")
        try:
            messy_chunks = [shuffled[:17], shuffled[17:41], shuffled[41:]]
            for i, chunk in enumerate(messy_chunks):
                messy.align_batch(f"m-{i}", chunk, reference_watermark_ts=200.0)
            messy_boards = _board_map(messy)
        finally:
            messy.close()

        for band in _BANDS:
            self.assertEqual(_calibration(ordered_boards[band])["cutoff_calibration"],
                             _calibration(messy_boards[band])["cutoff_calibration"])
            self.assertEqual(_calibration(ordered_boards[band])["standardized_weights"],
                             _calibration(messy_boards[band])["standardized_weights"])
            self.assertEqual(_ranking_ids(ordered_boards[band]), _ranking_ids(messy_boards[band]))

    def test_mixed_band_reports_keep_low_band_ranking_stable(self) -> None:
        data = _full_dataset()
        low_only = AcousticAlignmentCoordinator(":memory:")
        try:
            low_data = [c for c in data if c.band_hz == 63.0]
            low_only.align_batch("low", low_data, reference_watermark_ts=200.0)
            low_board = low_only.get_band_board(63.0).to_dict()
        finally:
            low_only.close()

        mixed = AcousticAlignmentCoordinator(":memory:")
        try:
            random.Random(11).shuffle(data)
            for i in range(0, len(data), 9):
                mixed.align_batch(f"mix-{i}", data[i:i + 9], reference_watermark_ts=200.0)
            mixed_board = mixed.get_band_board(63.0).to_dict()
        finally:
            mixed.close()

        self.assertEqual(_ranking_ids(low_board), _ranking_ids(mixed_board))
        self.assertEqual(_calibration(low_board)["cutoff_calibration"],
                         _calibration(mixed_board)["cutoff_calibration"])

    def test_maintenance_empty_slots_and_1e8_shift_do_not_change_board(self) -> None:
        data = _full_dataset()
        base = AcousticAlignmentCoordinator(":memory:")
        try:
            base.align_batch("base", data, reference_watermark_ts=200.0)
            base_boards = _board_map(base)
        finally:
            base.close()

        noisy_data = [
            replace(c, impedance_rayl=c.impedance_rayl + 1e8)
            for c in data
        ]
        noisy_data += [
            _candidate(9000 + i, _BANDS[i % len(_BANDS)], shift=1e8, masked=True, weight=100.0)
            for i in range(12)
        ]
        noisy = AcousticAlignmentCoordinator(":memory:")
        try:
            noisy.align_batch("noisy", noisy_data, reference_watermark_ts=200.0)
            noisy_boards = _board_map(noisy)
        finally:
            noisy.close()

        for band in _BANDS:
            for wa, wb in zip(
                _calibration(base_boards[band])["standardized_weights"],
                _calibration(noisy_boards[band])["standardized_weights"],
            ):
                # Masked entries contribute nothing; the +1e8 common shift only leaves float64
                # input-parsing noise (relative ~1e-10), never a re-ranking.
                self.assertLessEqual(abs(wa - wb) / max(abs(wa), 1e-12), 1e-8)
            self.assertEqual(_ranking_ids(base_boards[band]), _ranking_ids(noisy_boards[band]))

    def test_concurrent_reports_then_restart_reproduce_boards(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "acoustic-concurrent.db"
            data = _full_dataset()
            coord = AcousticAlignmentCoordinator(db_path)
            errors: list[Exception] = []

            def _worker(chunk: list[WedgeCandidate], key: str) -> None:
                try:
                    coord.align_batch(key, chunk, reference_watermark_ts=200.0)
                    # Duplicate concurrent replay of the same key must stay idempotent.
                    coord.align_batch(key, chunk, reference_watermark_ts=200.0)
                except Exception as exc:  # pragma: no cover - surfaced via assertion
                    errors.append(exc)

            try:
                chunks = [data[i:i + 8] for i in range(0, len(data), 8)]
                threads = [
                    threading.Thread(target=_worker, args=(chunk, f"conc-{i}"))
                    for i, chunk in enumerate(chunks)
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertEqual(errors, [])
                boards_before = _board_map(coord)
                audit = coord.get_audit_report()
                self.assertEqual(len(audit["recent_commits"]), len(chunks))
            finally:
                coord.close()

            restarted = AcousticAlignmentCoordinator(db_path)
            try:
                boards_after = _board_map(restarted)
                self.assertEqual(set(boards_before), set(boards_after))
                for band in _BANDS:
                    self.assertEqual(_calibration(boards_before[band])["standardized_weights"],
                                     _calibration(boards_after[band])["standardized_weights"])
                    self.assertEqual(_calibration(boards_before[band])["cutoff_calibration"],
                                     _calibration(boards_after[band])["cutoff_calibration"])
                    self.assertEqual(_ranking_ids(boards_before[band]),
                                     _ranking_ids(boards_after[band]))
                state = restarted.get_state_snapshot()
                self.assertEqual(state["step_index"], len(chunks))
            finally:
                restarted.close()

    def test_retraction_restores_prior_board_and_digest(self) -> None:
        data = _full_dataset()
        coord = AcousticAlignmentCoordinator(":memory:")
        try:
            base, late = data[:40], data[40:]
            coord.align_batch("base", base, reference_watermark_ts=200.0)
            before = _board_map(coord)
            coord.align_batch("late", late, reference_watermark_ts=200.0)
            receipt = coord.retract_batch("late")
            self.assertEqual(receipt["status"], "RETRACTED")
            after = _board_map(coord)
            for band in _BANDS:
                if band in before:
                    self.assertEqual(
                        _calibration(before[band])["cutoff_calibration"],
                        _calibration(after[band])["cutoff_calibration"],
                    )
        finally:
            coord.close()

    def test_retraction_survives_restart_from_durable_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "retract.db"
            data = _full_dataset()
            coord = AcousticAlignmentCoordinator(db_path)
            try:
                coord.align_batch("base", data[:40], reference_watermark_ts=200.0)
                coord.align_batch("late", data[40:], reference_watermark_ts=200.0)
                coord.retract_batch("late")
                boards_before = _board_map(coord)
                audit = coord.get_audit_report()
                self.assertEqual(
                    {c["batch_key"]: c["status"] for c in audit["recent_commits"]}["late"],
                    "RETRACTED",
                )
            finally:
                coord.close()

            restarted = AcousticAlignmentCoordinator(db_path)
            try:
                boards_after = _board_map(restarted)
                self.assertEqual(set(boards_before), set(boards_after))
                for band in boards_before:
                    self.assertEqual(
                        _calibration(boards_before[band])["standardized_weights"],
                        _calibration(boards_after[band])["standardized_weights"],
                    )
                    self.assertEqual(
                        _ranking_ids(boards_before[band]),
                        _ranking_ids(boards_after[band]),
                    )
            finally:
                restarted.close()


class TestBandBoardHttpApi(unittest.TestCase):
    def test_band_endpoints_publish_hold_and_draft(self) -> None:
        coord = AcousticAlignmentCoordinator(":memory:")
        router = AcousticHttpRouter(coord)
        try:
            st_hold, body_hold = router.dispatch("GET", "/api/v1/acoustic/bands/125.0")
            self.assertEqual(st_hold, 409)
            self.assertEqual(body_hold["error"], "band_not_ready")
            self.assertTrue(body_hold["readiness"]["reasons"])

            data = _full_dataset()
            st_post, body_post = router.dispatch(
                "POST", "/api/v1/acoustic/wedges",
                json.dumps({"batch_key": "http-full", "reference_watermark_ts": 200.0,
                            "candidates": [asdict(c) for c in data]}).encode("utf-8"),
            )
            self.assertEqual(st_post, 200)
            self.assertTrue(body_post["band_calibrations"])

            st_board, board = router.dispatch("GET", "/api/v1/acoustic/bands/125.0")
            self.assertEqual(st_board, 200)
            self.assertTrue(board["readiness"]["ready"])
            self.assertAlmostEqual(board["normalized_weight_sum"], 1.0, places=12)

            st_list, listed = router.dispatch("GET", "/api/v1/acoustic/bands")
            self.assertEqual(st_list, 200)
            self.assertEqual(len(listed["boards"]), len(_BANDS))
            self.assertIn("readiness_policy", listed)

            st_bad, bad = router.dispatch("GET", "/api/v1/acoustic/bands/not-a-band")
            self.assertEqual(st_bad, 400)
            self.assertEqual(bad["error"], "invalid_band_hz")

            st_routes, routes = router.dispatch("GET", "/routes")
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/v1/acoustic/bands", paths)
            self.assertIn("/api/v1/acoustic/bands/{band_hz}", paths)
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()
