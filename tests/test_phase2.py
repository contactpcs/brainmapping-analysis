"""Focused Phase 2 tests: compare_results, PSD alignment, warnings, and POST /compare."""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

from qeeg import compare_results, config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_mock_result(
    *,
    condition="EC",
    visit="baseline",
    channels=None,
    measures=None,
    rel_alpha=0.40,
    rel_theta=0.20,
    car_applied=True,
    reference_method="average",
    interpolated=(),
    orig_filter=None,
    applied_notch=None,
    sample_rate=500.0,
    clean_epochs=60,
    clean_seconds=120.0,
    psd=None,
    warnings=(),
):
    channels = list(channels if channels is not None else config.REQUIRED_CHANNELS_1020)
    measures = measures or {
        "frontal_alpha_asymmetry": 0.10,
        "theta_alpha_ratio": 0.50,
        "alpha_power": 0.40,
        "beta_power": 0.20,
        "peak_alpha_frequency": 10.0,
    }
    map_values = {
        ch: {
            "rel_alpha": rel_alpha,
            "rel_theta": rel_theta,
            "z_rel_alpha": None,
            "z_rel_theta": None,
        }
        for ch in channels
    }
    return {
        "recording_id": None,
        "condition": condition,
        "visit": visit,
        "pipeline_version": config.PIPELINE_VERSION,
        "status": "done",
        "failure_reason": None,
        "error": None,
        "quality_pct": 100.0,
        "clean_seconds": clean_seconds,
        "bad_channels": len(interpolated),
        "bad_channel_names": list(interpolated),
        "warnings": list(warnings),
        "measures": measures,
        "z_scores": None,
        "bands": None,
        "reference_status": "Reference being built",
        "map_values": map_values,
        "psd": psd,
        "qc": {
            "per_channel": [],
            "global": {
                "simultaneous_clean_epochs": clean_epochs,
                "total_epochs": clean_epochs,
                "clean_epoch_pct": 100.0,
                "clean_epochs_before_repair": clean_epochs,
                "clean_epochs_after_repair": clean_epochs,
                "car_applied": car_applied,
                "car_skip_reason": None if car_applied else "fewer than 16 EEG channels",
                "interpolated_channels": list(interpolated),
                "omitted_channels": [],
            },
        },
        "provenance": {
            "pipeline_version": config.PIPELINE_VERSION,
            "filename": f"{visit}.edf",
            "format": "edf",
            "sample_rate_hz": sample_rate,
            "original_filter_settings": orig_filter,
            "bandpass_hz": [1.0, 40.0],
            "notch_mode": "auto",
            "metadata_mains_hz": 50.0,
            "detected_mains_hz": applied_notch,
            "applied_notch_hz": applied_notch,
            "mains_snr_50_60": {"50": None, "60": None},
            "reference_method": reference_method,
            "car_applied": car_applied,
            "epoch_length_s": 2.0,
            "rejection_ptp_uv": 150.0,
            "trimmed_startup_s": 0.0,
            "artifact_repair_method": "none",
            "ica_removed_components": [],
            "channels_present": channels,
            "channels_missing": [c for c in config.REQUIRED_CHANNELS_1020 if c not in channels],
        },
    }


def test_compare_results_exact_deltas_and_intersection_only():
    base_chs = ("Fp1", "F3", "F4", "C3", "C4", "P3", "P4", "Pz")
    post_chs = ("F3", "F4", "C3", "C4", "P3", "P4", "Pz", "O1", "O2")
    base = _make_mock_result(
        visit="baseline",
        channels=base_chs,
        rel_alpha=0.35,
        rel_theta=0.20,
        measures={
            "frontal_alpha_asymmetry": 0.10,
            "theta_alpha_ratio": 0.50,
            "alpha_power": 0.40,
            "beta_power": 0.20,
            "peak_alpha_frequency": 9.5,
        },
    )
    post = _make_mock_result(
        visit="followup",
        channels=post_chs,
        rel_alpha=0.50,
        rel_theta=0.15,
        measures={
            "frontal_alpha_asymmetry": 0.20,
            "theta_alpha_ratio": 0.40,
            "alpha_power": 0.50,
            "beta_power": 0.18,
            "peak_alpha_frequency": 10.5,
        },
    )
    cmp = compare_results(base, post)
    assert cmp["common_channels"] == ["F3", "F4", "C3", "C4", "P3", "Pz", "P4"]
    assert cmp["baseline_only_channels"] == ["Fp1"]
    assert cmp["post_only_channels"] == ["O1", "O2"]
    assert "Fp1" not in cmp["map_values"]["delta"]
    assert "O1" not in cmp["map_values"]["delta"]

    for ch in cmp["common_channels"]:
        assert cmp["map_values"]["delta"][ch]["rel_alpha"] == pytest.approx(0.15, abs=1e-4)
        assert cmp["map_values"]["delta"][ch]["rel_theta"] == pytest.approx(-0.05, abs=1e-4)

    assert cmp["biomarkers"]["frontal_alpha_asymmetry"]["abs_delta"] == pytest.approx(0.10, abs=1e-4)
    assert cmp["biomarkers"]["theta_alpha_ratio"]["abs_delta"] == pytest.approx(-0.10, abs=1e-4)
    assert cmp["biomarkers"]["alpha_power"]["abs_delta"] == pytest.approx(0.10, abs=1e-4)
    assert cmp["biomarkers"]["beta_power"]["abs_delta"] == pytest.approx(-0.02, abs=1e-4)
    assert cmp["biomarkers"]["peak_alpha_frequency"]["abs_delta"] == pytest.approx(1.0, abs=1e-4)
    assert "Higher relative alpha in Post" in cmp["biomarkers"]["alpha_power"]["direction"]


def test_pct_change_null_on_near_zero_and_faa_sign_flip():
    # Near-zero FAA and zero TAR baseline
    base = _make_mock_result(
        visit="baseline",
        measures={
            "frontal_alpha_asymmetry": 0.02,  # |FAA| < 0.05
            "theta_alpha_ratio": 0.0,         # zero denominator
            "alpha_power": 0.40,
            "beta_power": 0.20,
            "peak_alpha_frequency": 10.0,
        },
    )
    post = _make_mock_result(
        visit="followup",
        measures={
            "frontal_alpha_asymmetry": 0.12,
            "theta_alpha_ratio": 0.50,
            "alpha_power": 0.50,
            "beta_power": 0.20,
            "peak_alpha_frequency": 10.0,
        },
    )
    cmp = compare_results(base, post)
    assert cmp["biomarkers"]["frontal_alpha_asymmetry"]["pct_change"] is None
    assert cmp["biomarkers"]["theta_alpha_ratio"]["pct_change"] is None
    assert cmp["biomarkers"]["alpha_power"]["pct_change"] == pytest.approx(25.0, abs=1e-2)

    # FAA sign flip (positive -> negative) with |baseline| >= 0.05
    base_flip = _make_mock_result(
        visit="baseline",
        measures={**base["measures"], "frontal_alpha_asymmetry": 0.10},
    )
    post_flip = _make_mock_result(
        visit="followup",
        measures={**post["measures"], "frontal_alpha_asymmetry": -0.10},
    )
    cmp_flip = compare_results(base_flip, post_flip)
    assert cmp_flip["biomarkers"]["frontal_alpha_asymmetry"]["pct_change"] is None


def test_comparability_warnings_comprehensive():
    base = _make_mock_result(
        condition="EC",
        visit="baseline",
        channels=config.REQUIRED_CHANNELS_1020,
        car_applied=True,
        reference_method="average",
        interpolated=["F3"],  # core biomarker site
        orig_filter="HP:1.0Hz LP:30.0Hz",
        applied_notch=50.0,
        sample_rate=500.0,
        clean_epochs=25,  # < 30
        clean_seconds=50.0,
    )
    post = _make_mock_result(
        condition="EO",
        visit="followup",
        channels=("F3", "F4", "C3", "C4", "P3", "P4", "Pz"),
        car_applied=False,
        reference_method="none",
        orig_filter=None,
        applied_notch=60.0,
        sample_rate=300.0,
        clean_epochs=60,
        clean_seconds=120.0,
    )
    warns = compare_results(base, post)["comparability_warnings"]
    joined = "\n".join(warns).lower()
    assert "condition mismatch" in joined
    assert "montage mismatch" in joined
    assert "core biomarker sites" in joined and "f3" in joined
    assert "car" in joined
    assert "low-pass" in joined
    assert "notch" in joined
    assert "low simultaneous clean epoch count" in joined
    assert "psd overlay data is missing" in joined


def test_psd_shared_grid_alignment_and_missing_fallback():
    base_psd = {
        "freqs_hz": [1.0, 2.0, 3.0, 4.0, 5.0],
        "units": "V^2/Hz",
        "channels": {"F3": [1.0, 2.0, 3.0, 4.0, 5.0]},
    }
    post_psd = {
        "freqs_hz": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
        "units": "V^2/Hz",
        "channels": {"F3": [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]},
    }
    base = _make_mock_result(visit="baseline", channels=("F3", "F4", "C3"), psd=base_psd)
    post = _make_mock_result(visit="followup", channels=("F3", "F4", "C3"), psd=post_psd)
    cmp = compare_results(base, post)
    pc = cmp["psd_comparison"]
    assert pc is not None
    assert pc["freqs_hz"][0] == 1.0 and pc["freqs_hz"][-1] == 5.0
    assert len(pc["channels"]["F3"]["delta"]) == len(pc["freqs_hz"])
    assert all(d == pytest.approx(1.0, abs=1e-6) for d in pc["channels"]["F3"]["delta"])

    # Missing PSD on one side -> psd_comparison is None
    post_no_psd = _make_mock_result(visit="followup", channels=("F3", "F4", "C3"), psd=None)
    assert compare_results(base, post_no_psd)["psd_comparison"] is None


def test_post_compare_json_and_raw_modes_and_target_error(edf_path, tmp_path):
    port = 18009
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "demo.server:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(REPO_ROOT),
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
        assert ready, "Demo server failed to start."

        # 1. JSON pair mode
        b_json = _make_mock_result(visit="baseline", rel_alpha=0.35)
        p_json = _make_mock_result(visit="followup", rel_alpha=0.45)
        rj = requests.post(
            f"{base_url}/compare",
            json={"baseline_json": b_json, "post_json": p_json},
            timeout=15,
        )
        assert rj.status_code == 200
        assert rj.json()["comparison"]["map_values"]["delta"]["Fp1"]["rel_alpha"] == pytest.approx(0.10, abs=1e-4)

        # 2. Raw two-file mode
        with open(edf_path, "rb") as fb, open(edf_path, "rb") as fp:
            rr = requests.post(
                f"{base_url}/compare",
                files={"baseline_file": ("base.edf", fb), "post_file": ("post.edf", fp)},
                data={"min_duration_s": "120", "baseline_condition": "EC", "post_condition": "EC"},
                timeout=60,
            )
        assert rr.status_code == 200
        assert rr.json()["comparison"]["psd_comparison"] is not None

        # 3. Target-specific error on corrupt post .nedf
        zero_nedf = tmp_path / "zero.nedf"
        zero_nedf.write_bytes(b"\x00" * 12000)
        with open(edf_path, "rb") as fb, open(zero_nedf, "rb") as fp:
            re_resp = requests.post(
                f"{base_url}/compare",
                files={"baseline_file": ("base.edf", fb), "post_file": ("zero.nedf", fp)},
                data={"min_duration_s": "120"},
                timeout=60,
            )
        assert re_resp.status_code == 422
        body = re_resp.json()
        assert body["target"] == "post"
        assert body["error_code"] == "CORRUPT_HEADER"
    finally:
        proc.terminate()
        proc.wait(timeout=5)
