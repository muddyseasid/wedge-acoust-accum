from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Iterable

from .dto import (
    AcousticRuleVersion,
    BandCommitRecord,
    CommitReceipt,
    LedgerCommitReceipt,
    OptimisticLockError,
    RollbackReceipt,
    WedgeCheckpointRecord,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS acoustic_rules (
    rule_version TEXT PRIMARY KEY, cutoff_hz REAL NOT NULL, target_impedance_rayl REAL NOT NULL,
    learning_rate REAL NOT NULL, grad_clip_norm REAL NOT NULL, decay_factor REAL NOT NULL,
    leak_z_threshold REAL NOT NULL, baseline_offset_rayl REAL NOT NULL, scale_floor REAL NOT NULL,
    weight_temperature REAL NOT NULL, is_active INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL, note TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS band_commits (
    batch_key TEXT PRIMARY KEY, rule_version TEXT NOT NULL, status TEXT NOT NULL,
    active_count INTEGER NOT NULL, masked_count INTEGER NOT NULL, retracted_count INTEGER NOT NULL DEFAULT 0,
    watermark_ts REAL NOT NULL, accumulator_digest TEXT NOT NULL, payload_json TEXT NOT NULL, committed_at REAL NOT NULL,
    FOREIGN KEY (rule_version) REFERENCES acoustic_rules(rule_version)
);
CREATE TABLE IF NOT EXISTS wedge_checkpoints (
    checkpoint_id TEXT PRIMARY KEY, rule_version TEXT NOT NULL, step_index INTEGER NOT NULL,
    weights_json TEXT NOT NULL, accumulator_digest TEXT NOT NULL, quarantined_walls_json TEXT NOT NULL, created_at REAL NOT NULL,
    FOREIGN KEY (rule_version) REFERENCES acoustic_rules(rule_version)
);
CREATE TABLE IF NOT EXISTS band_ledger (
    ledger_id TEXT NOT NULL, batch_key TEXT NOT NULL, rule_version TEXT NOT NULL,
    band_hz REAL NOT NULL, chamber_id TEXT NOT NULL, wall_id TEXT NOT NULL, slot_index INTEGER NOT NULL,
    wedge_id TEXT NOT NULL, wedge_family TEXT NOT NULL, event_ts REAL NOT NULL, sample_weight REAL NOT NULL,
    impedance_rayl REAL NOT NULL, absorption_alpha REAL NOT NULL, cutoff_hz_measured REAL NOT NULL,
    cavity_damping REAL NOT NULL, standing_wave_ratio REAL NOT NULL, target_relevance REAL NOT NULL,
    raw_logit REAL NOT NULL, seq INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'ACTIVE',
    committed_at REAL NOT NULL,
    PRIMARY KEY (batch_key, ledger_id),
    FOREIGN KEY (batch_key) REFERENCES band_commits(batch_key),
    FOREIGN KEY (rule_version) REFERENCES acoustic_rules(rule_version)
);
CREATE INDEX IF NOT EXISTS idx_band_ledger_publish
    ON band_ledger (rule_version, band_hz, seq);
CREATE INDEX IF NOT EXISTS idx_band_ledger_batch
    ON band_ledger (batch_key, seq);
"""


class AcousticVersionWalStore:
    """SQLite WAL state store for acoustic rules, idempotent band commits, and checkpoints."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            for pragma in (
                "PRAGMA journal_mode=WAL",
                "PRAGMA synchronous=NORMAL",
                "PRAGMA foreign_keys=ON",
                "PRAGMA busy_timeout=5000",
            ):
                self._conn.execute(pragma)
            self._conn.executescript(_SCHEMA_SQL)
            row = self._conn.execute(
                "SELECT rule_version FROM acoustic_rules WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            if row is None:
                self.register_rule_version(AcousticRuleVersion(rule_version="v1", note="initial-default"), activate=True)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_active_rule(self) -> AcousticRuleVersion:
        with self._lock:
            row = self._conn.execute("SELECT * FROM acoustic_rules WHERE is_active = 1 LIMIT 1").fetchone()
            if row is None:
                raise RuntimeError("No active acoustic rule version found in store")
            return self._row_to_rule(row)

    def list_rules(self) -> list[AcousticRuleVersion]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM acoustic_rules ORDER BY created_at ASC, rule_version ASC").fetchall()
            return [self._row_to_rule(r) for r in rows]

    def register_rule_version(
        self,
        rule: AcousticRuleVersion,
        activate: bool = False,
        expected_active_version: str | None = None,
    ) -> AcousticRuleVersion:
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute("SELECT rule_version FROM acoustic_rules WHERE is_active = 1 LIMIT 1").fetchone()
                actual = cur["rule_version"] if cur else None
                if expected_active_version is not None and actual != expected_active_version:
                    raise OptimisticLockError(f"Expected active rule {expected_active_version}, found {actual}")
                if activate:
                    self._conn.execute("UPDATE acoustic_rules SET is_active = 0 WHERE is_active = 1")
                self._conn.execute(
                    "INSERT OR REPLACE INTO acoustic_rules VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        rule.rule_version, rule.cutoff_hz, rule.target_impedance_rayl, rule.learning_rate,
                        rule.grad_clip_norm, rule.decay_factor, rule.leak_z_threshold, rule.baseline_offset_rayl,
                        rule.scale_floor, rule.weight_temperature, 1 if activate else 0, now, rule.note,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return rule

    def record_band_commit(
        self,
        batch_key: str,
        rule_version: str,
        active_count: int,
        masked_count: int,
        watermark_ts: float,
        accumulator_digest: str,
        payload_meta: dict[str, object] | None = None,
    ) -> CommitReceipt:
        """Persist a batch commit idempotently under BEGIN IMMEDIATE."""
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                ex = self._conn.execute(
                    "SELECT batch_key, rule_version, status, accumulator_digest FROM band_commits WHERE batch_key = ?",
                    (batch_key,),
                ).fetchone()
                if ex is not None:
                    self._conn.execute("COMMIT")
                    return CommitReceipt(ex["batch_key"], ex["rule_version"], True, ex["status"], ex["accumulator_digest"])
                self._conn.execute(
                    "INSERT INTO band_commits VALUES (?, ?, 'COMMITTED', ?, ?, 0, ?, ?, ?, ?)",
                    (
                        batch_key, rule_version, int(active_count), int(masked_count),
                        float(watermark_ts), accumulator_digest, json.dumps(payload_meta or {}, sort_keys=True), now,
                    ),
                )
                self._conn.execute("COMMIT")
                return CommitReceipt(batch_key, rule_version, False, "COMMITTED", accumulator_digest)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_band_commit(self, batch_key: str, retracted_count: int, new_digest: str) -> BandCommitRecord:
        """Atomically mark a previously committed band batch as RETRACTED."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if self._conn.execute("SELECT 1 FROM band_commits WHERE batch_key = ?", (batch_key,)).fetchone() is None:
                    raise KeyError(f"Unknown batch_key for retraction: {batch_key}")
                self._conn.execute(
                    "UPDATE band_commits SET status = 'RETRACTED', retracted_count = ?, accumulator_digest = ? WHERE batch_key = ?",
                    (int(retracted_count), new_digest, batch_key),
                )
                updated = self._conn.execute("SELECT * FROM band_commits WHERE batch_key = ?", (batch_key,)).fetchone()
                self._conn.execute("COMMIT")
                return self._row_to_commit(updated)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    _LEDGER_COLUMNS = (
        "ledger_id", "batch_key", "rule_version", "band_hz", "chamber_id", "wall_id",
        "slot_index", "wedge_id", "wedge_family", "event_ts", "sample_weight",
        "impedance_rayl", "absorption_alpha", "cutoff_hz_measured", "cavity_damping",
        "standing_wave_ratio", "target_relevance", "raw_logit", "seq", "status",
    )

    def commit_band_batch(
        self,
        batch_key: str,
        rule_version: str,
        active_count: int,
        masked_count: int,
        watermark_ts: float,
        accumulator_digest: str,
        ledger_rows: list[dict[str, object]],
        payload_meta: dict[str, object] | None = None,
    ) -> LedgerCommitReceipt:
        """Atomically record the band commit and append every durable ledger row.

        Idempotent: replaying an already committed batch_key returns the stored receipt
        without inserting duplicate ledger rows, which makes concurrent duplicate reports safe.
        """
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                ex = self._conn.execute(
                    "SELECT batch_key, rule_version, status, accumulator_digest FROM band_commits WHERE batch_key = ?",
                    (batch_key,),
                ).fetchone()
                if ex is not None:
                    self._conn.execute("COMMIT")
                    existing_rows = self._conn.execute(
                        "SELECT COUNT(*) AS c FROM band_ledger WHERE batch_key = ?", (batch_key,)
                    ).fetchone()["c"]
                    return LedgerCommitReceipt(
                        ex["batch_key"], ex["rule_version"], True, ex["status"],
                        ex["accumulator_digest"], int(existing_rows), self.max_ledger_seq(),
                    )
                self._conn.execute(
                    "INSERT INTO band_commits VALUES (?, ?, 'COMMITTED', ?, ?, 0, ?, ?, ?, ?)",
                    (
                        batch_key, rule_version, int(active_count), int(masked_count),
                        float(watermark_ts), accumulator_digest,
                        json.dumps(payload_meta or {}, sort_keys=True), now,
                    ),
                )
                base_seq = self.max_ledger_seq_locked()
                for offset, row in enumerate(ledger_rows):
                    values = {**row, "seq": int(row.get("seq", base_seq + offset + 1)), "status": "ACTIVE"}
                    self._conn.execute(
                        "INSERT INTO band_ledger ("
                        "ledger_id, batch_key, rule_version, band_hz, chamber_id, wall_id, slot_index, "
                        "wedge_id, wedge_family, event_ts, sample_weight, impedance_rayl, absorption_alpha, "
                        "cutoff_hz_measured, cavity_damping, standing_wave_ratio, target_relevance, "
                        "raw_logit, seq, status, committed_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            str(values["ledger_id"]), batch_key, rule_version, float(values["band_hz"]),
                            str(values["chamber_id"]), str(values["wall_id"]), int(values["slot_index"]),
                            str(values["wedge_id"]), str(values["wedge_family"]), float(values["event_ts"]),
                            float(values["sample_weight"]), float(values["impedance_rayl"]),
                            float(values["absorption_alpha"]), float(values["cutoff_hz_measured"]),
                            float(values["cavity_damping"]), float(values["standing_wave_ratio"]),
                            float(values["target_relevance"]), float(values["raw_logit"]),
                            int(values["seq"]), "ACTIVE", now,
                        ),
                    )
                self._conn.execute("COMMIT")
                return LedgerCommitReceipt(
                    batch_key, rule_version, False, "COMMITTED",
                    accumulator_digest, len(ledger_rows), self.max_ledger_seq_locked(),
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def mark_ledger_retracted(self, batch_key: str) -> int:
        """Flip every ledger row of a batch to RETRACTED inside one immediate transaction."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if self._conn.execute("SELECT 1 FROM band_commits WHERE batch_key = ?", (batch_key,)).fetchone() is None:
                    raise KeyError(f"Unknown batch_key for ledger retraction: {batch_key}")
                cur = self._conn.execute(
                    "UPDATE band_ledger SET status = 'RETRACTED' WHERE batch_key = ? AND status = 'ACTIVE'",
                    (batch_key,),
                )
                self._conn.execute("COMMIT")
                return int(cur.rowcount)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def max_ledger_seq(self) -> int:
        with self._lock:
            return self.max_ledger_seq_locked()

    def max_ledger_seq_locked(self) -> int:
        row = self._conn.execute("SELECT COALESCE(MAX(seq), 0) AS m FROM band_ledger").fetchone()
        return int(row["m"])

    def iter_ledger_rows(
        self,
        rule_version: str | None = None,
        band_hz: float | None = None,
        active_only: bool = True,
    ) -> list[dict[str, object]]:
        """Return durable ledger rows in deterministic global commit order (seq, then primary key)."""
        clauses: list[str] = []
        params: list[object] = []
        if rule_version is not None:
            clauses.append("rule_version = ?")
            params.append(rule_version)
        if band_hz is not None:
            clauses.append("band_hz = ?")
            params.append(band_hz)
        if active_only:
            clauses.append("status = 'ACTIVE'")
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            "SELECT " + ", ".join(self._LEDGER_COLUMNS) + " FROM band_ledger"
            + where + " ORDER BY seq ASC, batch_key ASC, ledger_id ASC"
        )
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_ledger(r) for r in rows]

    def iter_committed_batches(self) -> list[BandCommitRecord]:
        """All batch commits in deterministic global order for exact process-restart replay."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM band_commits ORDER BY committed_at ASC, batch_key ASC"
            ).fetchall()
            return [self._row_to_commit(r) for r in rows]

    @classmethod
    def _row_to_ledger(cls, row: sqlite3.Row) -> dict[str, object]:
        return {column: row[column] for column in cls._LEDGER_COLUMNS}

    def save_checkpoint(
        self,
        checkpoint_id: str,
        rule_version: str,
        step_index: int,
        weights: Iterable[float],
        accumulator_digest: str,
        quarantined_walls: Iterable[str],
    ) -> WedgeCheckpointRecord:
        now = time.time()
        w_tup = tuple(float(w) for w in weights)
        q_tup = tuple(sorted(str(w) for w in quarantined_walls))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT OR REPLACE INTO wedge_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (checkpoint_id, rule_version, int(step_index), json.dumps(list(w_tup)), accumulator_digest, json.dumps(list(q_tup)), now),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return WedgeCheckpointRecord(checkpoint_id, rule_version, int(step_index), w_tup, accumulator_digest, q_tup, now)

    def rollback_rule_version(
        self,
        target_version: str,
        expected_current_version: str,
        reason: str = "operator-rollback",
    ) -> RollbackReceipt:
        """Atomically roll back active rule with optimistic lock and clean checkpoint fence."""
        now = time.time()
        ckpt_id = f"rb-{target_version}-{int(now * 1000000)}"
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                active = self._conn.execute("SELECT rule_version FROM acoustic_rules WHERE is_active = 1 LIMIT 1").fetchone()
                cur_ver = active["rule_version"] if active else ""
                if cur_ver != expected_current_version:
                    raise OptimisticLockError(f"Optimistic lock failed: expected {expected_current_version}, active is {cur_ver}")
                if self._conn.execute("SELECT 1 FROM acoustic_rules WHERE rule_version = ?", (target_version,)).fetchone() is None:
                    raise KeyError(f"Target rule_version not registered: {target_version}")
                self._conn.execute("UPDATE acoustic_rules SET is_active = 0 WHERE is_active = 1")
                self._conn.execute("UPDATE acoustic_rules SET is_active = 1 WHERE rule_version = ?", (target_version,))
                self._conn.execute(
                    "INSERT INTO wedge_checkpoints VALUES (?, ?, 0, ?, ?, '[]', ?)",
                    (ckpt_id, target_version, json.dumps([0.0, 0.0, 0.0, 0.0]), f"rollback:{cur_ver}->{target_version}", now),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return RollbackReceipt(expected_current_version, target_version, ckpt_id, reason, True)

    def list_commits(self, limit: int = 50) -> list[BandCommitRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM band_commits ORDER BY committed_at DESC, batch_key ASC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [self._row_to_commit(r) for r in rows]

    def latest_checkpoint(self, rule_version: str | None = None) -> WedgeCheckpointRecord | None:
        with self._lock:
            sql = "SELECT * FROM wedge_checkpoints ORDER BY created_at DESC LIMIT 1" if rule_version is None else "SELECT * FROM wedge_checkpoints WHERE rule_version = ? ORDER BY created_at DESC LIMIT 1"
            row = self._conn.execute(sql, () if rule_version is None else (rule_version,)).fetchone()
            if row is None:
                return None
            return WedgeCheckpointRecord(
                row["checkpoint_id"], row["rule_version"], int(row["step_index"]),
                tuple(float(v) for v in json.loads(row["weights_json"])), row["accumulator_digest"],
                tuple(str(v) for v in json.loads(row["quarantined_walls_json"])), float(row["created_at"]),
            )

    @staticmethod
    def _row_to_rule(r: sqlite3.Row) -> AcousticRuleVersion:
        return AcousticRuleVersion(
            r["rule_version"], float(r["cutoff_hz"]), float(r["target_impedance_rayl"]),
            float(r["learning_rate"]), float(r["grad_clip_norm"]), float(r["decay_factor"]),
            float(r["leak_z_threshold"]), float(r["baseline_offset_rayl"]),
            float(r["scale_floor"]), float(r["weight_temperature"]), r["note"],
        )

    @staticmethod
    def _row_to_commit(r: sqlite3.Row) -> BandCommitRecord:
        return BandCommitRecord(
            r["batch_key"], r["rule_version"], r["status"], int(r["active_count"]),
            int(r["masked_count"]), int(r["retracted_count"]), float(r["watermark_ts"]),
            r["accumulator_digest"], float(r["committed_at"]),
        )
