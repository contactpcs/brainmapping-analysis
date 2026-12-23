"""Cloud-ready VisitStore interface and local SQLiteVisitStore adapter.

Designed so swapping to Firestore, DynamoDB, or RDS/Postgres + S3/Firebase
Storage requires only a new VisitStore implementation. Uses de-identified
patient IDs only and strips raw waveform/EDF bytes from summary JSON rows.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, runtime_checkable

from . import config

_PATIENT_ID_RE = re.compile(config.PATIENT_ID_PATTERN)
_LP_RE = re.compile(r"LP\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:Hz)?", re.IGNORECASE)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_patient_id(patient_id: str) -> str:
    """Validate a de-identified patient identifier (e.g., ANV-001, sub-05)."""
    if not isinstance(patient_id, str):
        raise ValueError("patient_id must be a string.")
    cleaned = patient_id.strip()
    if not cleaned:
        raise ValueError("patient_id cannot be empty.")
    if "@" in cleaned or "/" in cleaned or "\\" in cleaned:
        raise ValueError(
            "Use a de-identified patient_id only (no email addresses or path characters)."
        )
    if not _PATIENT_ID_RE.match(cleaned):
        raise ValueError(
            "patient_id must be 1-64 characters using only letters, digits, '.', '_', or '-'."
        )
    return cleaned


def _extract_lp_cutoff(result_payload: dict) -> float | None:
    prov = result_payload.get("provenance") or {}
    orig = prov.get("original_filter_settings")
    if isinstance(orig, str):
        m = _LP_RE.search(orig)
        if m:
            return float(m.group(1))
    for w in result_payload.get("warnings") or []:
        m = _LP_RE.search(str(w))
        if m:
            return float(m.group(1))
    return None


def _strip_raw_keys(obj):
    if isinstance(obj, dict):
        return {
            k: _strip_raw_keys(v)
            for k, v in obj.items()
            if k not in config.RAW_PAYLOAD_KEYS
        }
    if isinstance(obj, list):
        return [_strip_raw_keys(item) for item in obj]
    return obj


def sanitize_summary_payload(result_payload: dict) -> tuple[dict, int]:
    """Strip oversized raw waveform/byte keys and return (lean_dict, utf8_byte_size)."""
    if not isinstance(result_payload, dict):
        raise ValueError("result_payload must be a dictionary.")
    lean = _strip_raw_keys(result_payload)
    serialized = json.dumps(lean, separators=(",", ":"), allow_nan=False)
    size_bytes = len(serialized.encode("utf-8"))
    if size_bytes > config.MAX_SUMMARY_JSON_BYTES and "psd" in lean:
        # Preserve biomarkers/map_values/QC/provenance under strict doc-size caps.
        lean_no_psd = dict(lean)
        lean_no_psd["psd"] = None
        serialized = json.dumps(lean_no_psd, separators=(",", ":"), allow_nan=False)
        size_bytes = len(serialized.encode("utf-8"))
        lean = lean_no_psd
    return lean, size_bytes


@runtime_checkable
class VisitStore(Protocol):
    """Abstract storage adapter for multi-visit patient timelines."""

    def upsert_patient(self, patient_id: str, notes: str = "") -> dict: ...

    def list_patients(self) -> list[dict]: ...

    def get_patient(self, patient_id: str) -> dict | None: ...

    def save_visit(
        self,
        patient_id: str,
        result_payload: dict,
        visit_index: int | None = None,
        visit_label: str | None = None,
        recorded_at: str | None = None,
        condition: str | None = None,
        blob_uri: str | None = None,
        file_sha256: str | None = None,
        source_filename: str | None = None,
    ) -> dict: ...

    def list_visits(
        self,
        patient_id: str,
        condition: str | None = None,
        min_clean_epochs: int | None = None,
        include_summary: bool = False,
    ) -> list[dict]: ...

    def get_visit(self, visit_id: str) -> dict | None: ...

    def update_visit_metadata(
        self,
        visit_id: str,
        visit_index: int | None = None,
        visit_label: str | None = None,
        recorded_at: str | None = None,
        condition: str | None = None,
    ) -> dict | None: ...

    def delete_visit(self, visit_id: str) -> bool: ...


def _visit_sort_key(row: dict) -> tuple:
    rec = row.get("recorded_at")
    if rec:
        return (0, str(rec), int(row.get("visit_index") or 0), str(row.get("created_at_utc") or ""))
    return (1, "", int(row.get("visit_index") or 0), str(row.get("created_at_utc") or ""))


class SQLiteVisitStore:
    """Local SQLite implementation of VisitStore (zero external dependencies)."""

    def __init__(self, db_path: str | Path | None = None):
        env_path = os.environ.get(config.DB_PATH_ENV_VAR)
        resolved = Path(db_path if db_path is not None else (env_path or config.DEFAULT_DB_PATH))
        self.db_path = resolved
        if str(resolved) != ":memory:":
            resolved.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(resolved), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS patients (
                patient_id TEXT PRIMARY KEY,
                created_at_utc TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS visits (
                visit_id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                visit_index INTEGER NOT NULL,
                visit_label TEXT NOT NULL,
                recorded_at TEXT,
                condition TEXT,
                pipeline_version TEXT,
                schema_version TEXT NOT NULL,
                format TEXT,
                sample_rate_hz REAL,
                car_applied INTEGER,
                lp_cutoff_hz REAL,
                applied_notch_hz REAL,
                clean_epoch_pct REAL,
                simultaneous_clean_epochs INTEGER,
                channel_count INTEGER,
                warnings_count INTEGER NOT NULL DEFAULT 0,
                blob_uri TEXT,
                file_sha256 TEXT,
                source_filename TEXT,
                summary_size_bytes INTEGER NOT NULL DEFAULT 0,
                summary_json TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_visits_patient_order
                ON visits (patient_id, visit_index, recorded_at);
            """
        )
        self._conn.commit()

    def upsert_patient(self, patient_id: str, notes: str = "") -> dict:
        pid = validate_patient_id(patient_id)
        now = _utc_now_iso()
        notes_clean = str(notes or "").strip()
        self._conn.execute(
            """
            INSERT INTO patients (patient_id, created_at_utc, notes)
            VALUES (?, ?, ?)
            ON CONFLICT(patient_id) DO UPDATE SET notes = excluded.notes
            """,
            (pid, now, notes_clean),
        )
        self._conn.commit()
        return self.get_patient(pid)

    def get_patient(self, patient_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT patient_id, created_at_utc, notes FROM patients WHERE patient_id = ?",
            (patient_id,),
        ).fetchone()
        if row is None:
            return None
        stats = self._conn.execute(
            """
            SELECT COUNT(*) AS visit_count, MAX(visit_index) AS latest_visit_index,
                   MAX(recorded_at) AS latest_recorded_at
            FROM visits WHERE patient_id = ?
            """,
            (patient_id,),
        ).fetchone()
        cond_rows = self._conn.execute(
            "SELECT DISTINCT condition FROM visits WHERE patient_id = ? AND condition IS NOT NULL ORDER BY condition",
            (patient_id,),
        ).fetchall()
        return {
            "patient_id": row["patient_id"],
            "created_at_utc": row["created_at_utc"],
            "notes": row["notes"],
            "visit_count": int(stats["visit_count"] or 0),
            "latest_visit_index": stats["latest_visit_index"],
            "latest_recorded_at": stats["latest_recorded_at"],
            "conditions": [r["condition"] for r in cond_rows],
        }

    def list_patients(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT patient_id FROM patients ORDER BY patient_id"
        ).fetchall()
        return [p for r in rows if (p := self.get_patient(r["patient_id"])) is not None]

    def delete_patient(self, patient_id: str) -> bool:
        cur = self._conn.execute("DELETE FROM patients WHERE patient_id = ?", (patient_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def _row_to_visit_dict(self, row: sqlite3.Row, *, include_summary: bool) -> dict:
        car_val = None if row["car_applied"] is None else bool(row["car_applied"])
        summary_obj = json.loads(row["summary_json"]) if row["summary_json"] else {}
        item = {
            "visit_id": row["visit_id"],
            "patient_id": row["patient_id"],
            "visit_index": int(row["visit_index"]),
            "visit_label": row["visit_label"],
            "recorded_at": row["recorded_at"],
            "condition": row["condition"],
            "pipeline_version": row["pipeline_version"],
            "schema_version": row["schema_version"],
            "format": row["format"],
            "sample_rate_hz": row["sample_rate_hz"],
            "car_applied": car_val,
            "lp_cutoff_hz": row["lp_cutoff_hz"],
            "applied_notch_hz": row["applied_notch_hz"],
            "clean_epoch_pct": row["clean_epoch_pct"],
            "simultaneous_clean_epochs": row["simultaneous_clean_epochs"],
            "channel_count": row["channel_count"],
            "warnings_count": int(row["warnings_count"] or 0),
            "blob_uri": row["blob_uri"],
            "file_sha256": row["file_sha256"],
            "source_filename": row["source_filename"],
            "summary_size_bytes": int(row["summary_size_bytes"] or 0),
            "created_at_utc": row["created_at_utc"],
            "measures": summary_obj.get("measures"),
            "map_values": summary_obj.get("map_values"),
            "warnings": summary_obj.get("warnings") or [],
            "montage_warning": summary_obj.get("montage_warning"),
            "interpolated_channels": ((summary_obj.get("qc") or {}).get("global") or {}).get("interpolated_channels") or [],
        }
        if include_summary:
            item["summary_json"] = summary_obj
        return item

    def save_visit(
        self,
        patient_id: str,
        result_payload: dict,
        visit_index: int | None = None,
        visit_label: str | None = None,
        recorded_at: str | None = None,
        condition: str | None = None,
        blob_uri: str | None = None,
        file_sha256: str | None = None,
        source_filename: str | None = None,
    ) -> dict:
        pid = validate_patient_id(patient_id)
        if self.get_patient(pid) is None:
            self.upsert_patient(pid)

        lean, size_bytes = sanitize_summary_payload(result_payload)
        if visit_index is None:
            row = self._conn.execute(
                "SELECT MAX(visit_index) AS max_idx FROM visits WHERE patient_id = ?",
                (pid,),
            ).fetchone()
            next_idx = 0 if row["max_idx"] is None else int(row["max_idx"]) + 1
        else:
            next_idx = int(visit_index)

        label = (visit_label or "").strip() or ("Baseline" if next_idx == 0 else f"Follow-up {next_idx}")
        cond = (condition or lean.get("condition") or "EC").strip()
        prov = lean.get("provenance") or {}
        qc_global = (lean.get("qc") or {}).get("global") or {}

        map_values = lean.get("map_values") or {}
        ch_count = len(prov["channels_present"]) if prov.get("channels_present") else len(map_values)
        car_applied = prov.get("car_applied")
        if car_applied is None and qc_global.get("car_applied") is not None:
            car_applied = qc_global["car_applied"]
        car_db = None if car_applied is None else (1 if car_applied else 0)

        lp_cutoff = _extract_lp_cutoff(lean)
        clean_pct = qc_global.get("clean_epoch_pct")
        if clean_pct is None:
            clean_pct = lean.get("quality_pct")
        clean_epochs = qc_global.get("simultaneous_clean_epochs")
        if clean_epochs is None and isinstance(lean.get("clean_seconds"), (int, float)):
            clean_epochs = int(round(float(lean["clean_seconds"]) / config.EPOCH_S))

        visit_id = str(uuid.uuid4())
        created_at = _utc_now_iso()
        src_name = source_filename or prov.get("filename")

        self._conn.execute(
            """
            INSERT INTO visits (
                visit_id, patient_id, visit_index, visit_label, recorded_at, condition,
                pipeline_version, schema_version, format, sample_rate_hz, car_applied,
                lp_cutoff_hz, applied_notch_hz, clean_epoch_pct, simultaneous_clean_epochs,
                channel_count, warnings_count, blob_uri, file_sha256, source_filename,
                summary_size_bytes, summary_json, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                visit_id,
                pid,
                next_idx,
                label,
                recorded_at or None,
                cond,
                lean.get("pipeline_version") or config.PIPELINE_VERSION,
                config.STORAGE_SCHEMA_VERSION,
                prov.get("format"),
                prov.get("sample_rate_hz"),
                car_db,
                lp_cutoff,
                prov.get("applied_notch_hz"),
                clean_pct,
                clean_epochs,
                ch_count,
                len(lean.get("warnings") or []),
                blob_uri,
                file_sha256,
                src_name,
                size_bytes,
                json.dumps(lean, separators=(",", ":"), allow_nan=False),
                created_at,
            ),
        )
        self._conn.commit()
        return self.get_visit(visit_id)

    def _annotate_drift_flags(self, visits: list[dict]) -> None:
        if not visits:
            return
        ref = visits[0]
        for v in visits:
            flags = []
            if v.get("simultaneous_clean_epochs") is not None and v["simultaneous_clean_epochs"] < config.COMPARE_LOW_CLEAN_EPOCHS:
                flags.append("low_qc")
            if v.get("channel_count") is not None and v["channel_count"] < len(config.REQUIRED_CHANNELS_1020):
                flags.append("partial_montage")
            if any(c in config.CORE_BIOMARKER_SITES for c in v.get("interpolated_channels") or []):
                flags.append("interpolated_core")
            if v.get("lp_cutoff_hz") is not None and v["lp_cutoff_hz"] < config.LOW_PASS_WARNING_HZ:
                flags.append("lp_attenuated")
            if v["visit_id"] != ref["visit_id"]:
                if v.get("condition") != ref.get("condition"):
                    flags.append("condition_drift")
                if v.get("car_applied") != ref.get("car_applied"):
                    flags.append("car_drift")
                if v.get("pipeline_version") != ref.get("pipeline_version"):
                    flags.append("pipeline_version_drift")
            v["drift_flags"] = flags

    def list_visits(
        self,
        patient_id: str,
        condition: str | None = None,
        min_clean_epochs: int | None = None,
        include_summary: bool = False,
    ) -> list[dict]:
        clauses = ["patient_id = ?"]
        params: list = [patient_id]
        if condition and condition.lower() != "all":
            clauses.append("LOWER(condition) = LOWER(?)")
            params.append(condition)
        if min_clean_epochs is not None:
            clauses.append("COALESCE(simultaneous_clean_epochs, 0) >= ?")
            params.append(int(min_clean_epochs))

        sql = f"SELECT * FROM visits WHERE {' AND '.join(clauses)}"
        rows = self._conn.execute(sql, tuple(params)).fetchall()
        visits = [self._row_to_visit_dict(r, include_summary=include_summary) for r in rows]
        visits.sort(key=_visit_sort_key)
        self._annotate_drift_flags(visits)
        return visits

    def get_visit(self, visit_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM visits WHERE visit_id = ?",
            (visit_id,),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_visit_dict(row, include_summary=True)

    def update_visit_metadata(
        self,
        visit_id: str,
        visit_index: int | None = None,
        visit_label: str | None = None,
        recorded_at: str | None = None,
        condition: str | None = None,
    ) -> dict | None:
        existing = self.get_visit(visit_id)
        if existing is None:
            return None
        updates = []
        params: list = []
        if visit_index is not None:
            updates.append("visit_index = ?")
            params.append(int(visit_index))
        if visit_label is not None:
            updates.append("visit_label = ?")
            params.append(str(visit_label).strip() or existing["visit_label"])
        if recorded_at is not None:
            updates.append("recorded_at = ?")
            params.append(str(recorded_at).strip() or None)
        if condition is not None:
            updates.append("condition = ?")
            params.append(str(condition).strip())
        if updates:
            params.append(visit_id)
            self._conn.execute(
                f"UPDATE visits SET {', '.join(updates)} WHERE visit_id = ?",
                tuple(params),
            )
            self._conn.commit()
        return self.get_visit(visit_id)

    def delete_visit(self, visit_id: str) -> bool:
        cur = self._conn.execute("DELETE FROM visits WHERE visit_id = ?", (visit_id,))
        self._conn.commit()
        return cur.rowcount > 0


def get_visit_store(db_path: str | Path | None = None) -> VisitStore:
    """Factory returning the configured VisitStore implementation."""
    return SQLiteVisitStore(db_path=db_path)
