"""Focused tests for Multi-Visit Patient Timeline storage and REST API."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

from qeeg import config
from qeeg.storage import SQLiteVisitStore, VisitStore, validate_patient_id

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_visit_result(
    *,
    condition="EC",
    channels=None,
    alpha_power=0.40,
    car_applied=True,
    orig_filter=None,
    pipeline_version=None,
    clean_epochs=60,
    extra_keys=None,
):
    channels = list(channels if channels is not None else config.REQUIRED_CHANNELS_1020)
    payload = {
        "status": "done",
        "condition": condition,
        "visit": "followup",
        "pipeline_version": pipeline_version or config.PIPELINE_VERSION,
        "quality_pct": 100.0,
        "clean_seconds": clean_epochs * 2.0,
        "bad_channels": 0,
        "bad_channel_names": [],
        "warnings": [],
        "measures": {
            "frontal_alpha_asymmetry": 0.12,
            "theta_alpha_ratio": 0.45,
            "alpha_power": alpha_power if "O1" in channels and "O2" in channels and "Pz" in channels else None,
            "beta_power": 0.22 if "F3" in channels and "F4" in channels and "Fz" in channels else None,
            "peak_alpha_frequency": 10.0 if "O1" in channels and "O2" in channels and "Pz" in channels else None,
        },
        "map_values": {
            ch: {"rel_alpha": alpha_power, "rel_theta": 0.18, "z_rel_alpha": None, "z_rel_theta": None}
            for ch in channels
        },
        "qc": {
            "per_channel": [],
            "global": {
                "simultaneous_clean_epochs": clean_epochs,
                "total_epochs": clean_epochs,
                "clean_epoch_pct": 100.0,
                "car_applied": car_applied,
                "interpolated_channels": [],
                "omitted_channels": [c for c in config.REQUIRED_CHANNELS_1020 if c not in channels],
            },
        },
        "provenance": {
            "pipeline_version": pipeline_version or config.PIPELINE_VERSION,
            "filename": "scan.edf",
            "format": "edf",
            "sample_rate_hz": 250.0,
            "original_filter_settings": orig_filter,
            "bandpass_hz": [1.0, 40.0],
            "applied_notch_hz": 50.0,
            "car_applied": car_applied,
            "reference_method": "average" if car_applied else "none",
            "channels_present": channels,
            "channels_missing": [c for c in config.REQUIRED_CHANNELS_1020 if c not in channels],
        },
    }
    if extra_keys:
        payload.update(extra_keys)
    return payload


def test_sqlite_store_crud_and_cascade_delete(tmp_path):
    store = SQLiteVisitStore(tmp_path / "visits.db")
    assert isinstance(store, VisitStore)

    p = store.upsert_patient("ANV-001", notes="study cohort A")
    assert p["patient_id"] == "ANV-001"
    assert p["visit_count"] == 0

    v0 = store.save_visit(
        "ANV-001",
        _make_visit_result(alpha_power=0.35),
        visit_label="Baseline",
        recorded_at="2026-01-01",
        blob_uri="s3://bucket/anv-001/v0.edf",
        file_sha256="abc123",
    )
    assert v0["visit_index"] == 0
    assert v0["blob_uri"] == "s3://bucket/anv-001/v0.edf"
    assert v0["file_sha256"] == "abc123"

    updated = store.update_visit_metadata(v0["visit_id"], visit_label="Baseline EC", condition="EC")
    assert updated["visit_label"] == "Baseline EC"
    assert store.get_visit(v0["visit_id"])["visit_label"] == "Baseline EC"

    assert store.delete_visit(v0["visit_id"]) is True
    assert store.get_visit(v0["visit_id"]) is None

    # Cascade delete patient -> removes child visits
    v1 = store.save_visit("ANV-001", _make_visit_result())
    assert store.delete_patient("ANV-001") is True
    assert store.get_visit(v1["visit_id"]) is None
    store.close()


def test_25_visits_numeric_sorting_no_global_intersection_collapse(tmp_path):
    store = SQLiteVisitStore(tmp_path / "sort.db")
    store.upsert_patient("SUB-25")

    # Save 19 full 19-channel visits + 1 partial 6-channel visit + 5 more full visits (25 total)
    for i in range(25):
        if i == 10:
            res = _make_visit_result(channels=("F3", "F4", "C3", "C4", "P3", "Pz"), car_applied=False)
        else:
            res = _make_visit_result(alpha_power=round(0.30 + i * 0.01, 4))
        store.save_visit("SUB-25", res, visit_label=f"Visit {i}")

    visits = store.list_visits("SUB-25")
    assert len(visits) == 25
    assert [v["visit_index"] for v in visits] == list(range(25))
    assert visits[10]["visit_label"] == "Visit 10"
    assert visits[10]["channel_count"] == 6
    assert "partial_montage" in visits[10]["drift_flags"]
    assert "car_drift" in visits[10]["drift_flags"]

    # All 24 full visits retain their posterior alpha_power (no global collapse from Visit 10!)
    for i in range(25):
        if i == 10:
            assert visits[i]["measures"]["alpha_power"] is None
        else:
            assert visits[i]["measures"]["alpha_power"] == pytest.approx(0.30 + i * 0.01, abs=1e-4)
    store.close()


def test_lean_summary_strips_raw_waveforms_and_flags_protocol_drift(tmp_path):
    store = SQLiteVisitStore(tmp_path / "lean.db")
    store.upsert_patient("SUB-LEAN")

    base = _make_visit_result(
        condition="EC",
        car_applied=True,
        pipeline_version="0.5.0",
        extra_keys={
            "raw_data": [[0.1] * 10000],
            "raw_bytes": "deadbeef",
            "waveforms": [1, 2, 3],
        },
    )
    saved0 = store.save_visit("SUB-LEAN", base, blob_uri="gs://bucket/v0.edf", file_sha256="sha0")
    assert "raw_data" not in saved0["summary_json"]
    assert "raw_bytes" not in saved0["summary_json"]
    assert "waveforms" not in saved0["summary_json"]
    assert saved0["summary_size_bytes"] < config.MAX_SUMMARY_JSON_BYTES
    assert saved0["pipeline_version"] == "0.5.0"

    drift = _make_visit_result(
        condition="EO",
        car_applied=False,
        orig_filter="HP:1.0Hz LP:30.0Hz",
        pipeline_version="0.4.0",
        clean_epochs=20,
    )
    store.save_visit("SUB-LEAN", drift)
    visits = store.list_visits("SUB-LEAN")
    flags = set(visits[1]["drift_flags"])
    assert {"condition_drift", "car_drift", "lp_attenuated", "pipeline_version_drift", "low_qc"} <= flags
    store.close()


def test_invalid_patient_ids_rejected():
    for bad in ("", "   ", "alice@example.com", "../escape", "bad/id", "has space"):
        with pytest.raises(ValueError):
            validate_patient_id(bad)
    assert validate_patient_id("ANV-001") == "ANV-001"


def test_timeline_api_compare_and_errors(tmp_path):
    db_file = tmp_path / "api_timeline.db"
    env = {**os.environ, config.DB_PATH_ENV_VAR: str(db_file)}
    port = 18012
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "demo.server:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    ready = False
    for _ in range(30):
        if proc.poll() is not None:
            break
        try:
            if requests.get(f"{base_url}/api/health", timeout=1).status_code == 200:
                ready = True
                break
        except Exception:
            time.sleep(0.5)
    try:
        assert ready, "Server failed to start."

        # 404 on missing patient/visit
        assert requests.get(f"{base_url}/patients/NOPE/visits", timeout=5).status_code == 404
        assert requests.get(f"{base_url}/visits/missing-id", timeout=5).status_code == 404

        # Invalid patient ID (email / PHI) rejected with 422
        assert requests.post(f"{base_url}/patients", json={"patient_id": "john@clinic.org"}, timeout=5).status_code == 422

        # Create patient and save 21 visits (0..20)
        assert requests.post(f"{base_url}/patients", json={"patient_id": "ANV-API-1"}, timeout=5).status_code == 200
        visit_ids = []
        for i in range(21):
            r = requests.post(
                f"{base_url}/patients/ANV-API-1/visits",
                json={"result_json": _make_visit_result(alpha_power=round(0.30 + i * 0.01, 4)), "visit_label": f"Visit {i}"},
                timeout=5,
            )
            assert r.status_code == 201
            visit_ids.append(r.json()["visit_id"])

        # Compare Visit 0 vs Visit 20 delegates cleanly to Phase 2 compare_results
        cmp_resp = requests.post(
            f"{base_url}/patients/ANV-API-1/compare",
            json={"baseline_visit_id": visit_ids[0], "post_visit_id": visit_ids[20]},
            timeout=10,
        )
        assert cmp_resp.status_code == 200
        delta_alpha = cmp_resp.json()["comparison"]["biomarkers"]["alpha_power"]["abs_delta"]
        assert delta_alpha == pytest.approx(0.20, abs=1e-4)

        # Corrupt .nedf upload returns Phase 1 CORRUPT_HEADER error
        zero_nedf = tmp_path / "zero.nedf"
        zero_nedf.write_bytes(b"\x00" * 12000)
        with open(zero_nedf, "rb") as f:
            bad_up = requests.post(
                f"{base_url}/patients/ANV-API-1/visits",
                files={"file": ("zero.nedf", f)},
                data={"min_duration_s": "60"},
                timeout=15,
            )
        assert bad_up.status_code == 422
        assert bad_up.json()["error_code"] == "CORRUPT_HEADER"
    finally:
        proc.terminate()
        proc.wait(timeout=5)
