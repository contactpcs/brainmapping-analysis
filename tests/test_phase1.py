"""Focused Phase 1 tests: error taxonomy, mains detection, DSI-7 CSV, QC, provenance, repair fallbacks."""

import mne
import numpy as np
import pytest
from conftest import make_raw, write_edf

from qeeg import config, run_pipeline
from qeeg.io_loader import load_recording, sanitize_raw
from qeeg.preprocess import detect_mains_noise


def _write_dsi7_csv(path, header_lines, *, sfreq=300.0, duration_s=130.0, channels=None, lp_hz=None, hp_hz=None):
    channels = channels or ["EEG F3-LE", "F4", "C3", "C4", "P3", "P4", "Pz"]
    n_samples = int(round(sfreq * duration_s))
    t = np.arange(n_samples) / sfreq
    rng = np.random.default_rng(config.RANDOM_STATE)
    # 10 Hz alpha + 6 Hz theta + small Laplacian noise in microvolts
    cols = []
    for idx in range(len(channels)):
        sig = 12.0 * np.sin(2 * np.pi * 10.0 * t + idx * 0.2) + 4.0 * np.sin(2 * np.pi * 6.0 * t)
        sig += rng.laplace(0.0, 2.0, n_samples)
        cols.append(sig)
    lines = list(header_lines)
    lines.append(",".join(["Time"] + channels))
    for i in range(n_samples):
        vals = [f"{t[i]:.4f}"] + [f"{cols[c][i]:.3f}" for c in range(len(channels))]
        lines.append(",".join(vals))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_error_taxonomy_codes(tmp_path):
    # 1. UNSUPPORTED_FORMAT
    bad_ext = tmp_path / "sample.xyz"
    bad_ext.write_bytes(b"data")
    r1 = run_pipeline(bad_ext, min_duration_sec=60.0)
    assert r1["status"] == "failed"
    assert r1["error"]["error_code"] == "UNSUPPORTED_FORMAT"
    assert r1["error"]["suggested_action"]

    # 2. CORRUPT_HEADER on zeroed 10 KB NEDF XML header
    zero_nedf = tmp_path / "zero_header.nedf"
    zero_nedf.write_bytes(b"\x00" * 12000)
    r2 = run_pipeline(zero_nedf, min_duration_sec=60.0)
    assert r2["status"] == "failed"
    assert r2["error"]["error_code"] == "CORRUPT_HEADER"

    # 3. INSUFFICIENT_DURATION
    short_edf = write_edf(make_raw(duration=90.0), tmp_path / "short.edf")
    r3 = run_pipeline(short_edf, min_duration_sec=240.0)
    assert r3["status"] == "failed"
    assert r3["error"]["error_code"] == "INSUFFICIENT_DURATION"

    # 4. POOR_SIGNAL_QUALITY (< 60 s clean 2 s epochs)
    dirty = make_raw(duration=250.0, blinks=False)
    ep_samples = int(2.0 * dirty.info["sfreq"])
    for ep in range(20, 76):
        s = ep * ep_samples
        dirty._data[0, s + 50 : s + 150] += 220e-6
    for ep in range(76, 125):
        s = ep * ep_samples
        dirty._data[1, s + 50 : s + 150] -= 220e-6
    r4 = run_pipeline(write_edf(dirty, tmp_path / "dirty.edf"), min_duration_sec=120.0)
    assert r4["status"] == "failed"
    assert r4["error"]["error_code"] == "POOR_SIGNAL_QUALITY"

    # 5. MONTAGE_ERROR (no recognizable 10-20 EEG channels)
    non_eeg = mne.io.RawArray(
        np.random.default_rng(1).normal(0, 1e-5, (3, 500 * 130)),
        mne.create_info(["AUX1", "AUX2", "AUX3"], 500.0, "eeg"),
        verbose="ERROR",
    )
    r5 = run_pipeline(write_edf(non_eeg, tmp_path / "no_1020.edf"), min_duration_sec=120.0)
    assert r5["status"] == "failed"
    assert r5["error"]["error_code"] == "MONTAGE_ERROR"


def test_mains_detection_overrides_mislabeled_metadata_and_respects_lp():
    sfreq = 250.0
    t = np.arange(int(sfreq * 30.0)) / sfreq
    rng = np.random.default_rng(42)
    base = rng.normal(0.0, 2e-6, (4, t.size))

    # 50 Hz mains noise with mislabeled metadata claiming 60 Hz
    sig_50 = base + 15e-6 * np.sin(2 * np.pi * 50.0 * t)
    raw_50 = mne.io.RawArray(sig_50, mne.create_info(["F3", "F4", "C3", "C4"], sfreq, "eeg"), verbose="ERROR")
    info_50 = detect_mains_noise(raw_50, notch_mode="auto", metadata_mains_hz=60.0)
    assert info_50["detected_mains_hz"] == 50.0
    assert info_50["applied_notch_hz"] == 50.0
    assert info_50["metadata_mains_hz"] == 60.0
    assert info_50["mains_snr_50_60"]["50"] > config.MAINS_SNR_THRESHOLD
    assert any("60 Hz" in w and "50 Hz" in w for w in info_50["warnings"])

    # 60 Hz mains noise
    sig_60 = base + 15e-6 * np.sin(2 * np.pi * 60.0 * t)
    raw_60 = mne.io.RawArray(sig_60, mne.create_info(["F3", "F4", "C3", "C4"], sfreq, "eeg"), verbose="ERROR")
    info_60 = detect_mains_noise(raw_60, notch_mode="auto", metadata_mains_hz=50.0)
    assert info_60["detected_mains_hz"] == 60.0
    assert info_60["applied_notch_hz"] == 60.0

    # Pre-applied LP:30.0Hz skips both 50 Hz and 60 Hz candidates
    info_lp = detect_mains_noise(raw_50, notch_mode="auto", pre_applied_lp_hz=30.0)
    assert info_lp["detected_mains_hz"] is None
    assert info_lp["applied_notch_hz"] is None
    assert info_lp["mains_snr_50_60"] == {"50": None, "60": None}


@pytest.mark.parametrize("extra_meta_lines", [0, 1])
def test_dsi7_csv_dynamic_header_lp30_and_startup_trim(tmp_path, extra_meta_lines):
    header = [
        "# DSI-7 Export",
        "# Sample_Frequency_(Hz), 300",
        "# Mains_Frequency_(Hz), 60",
        "# EEG Filter Settings, HP:1.0Hz LP:30.0Hz",
        "# Reference, Pz",
        "# Units, uV",
        "# Notes, line 7",
        "# Notes, line 8",
        "# Notes, line 9",
        "# Notes, line 10",
        "# Notes, line 11",
    ]
    if extra_meta_lines:
        header.append("# Notes, extra line 12")
    csv_path = _write_dsi7_csv(tmp_path / f"demo_filtered_{extra_meta_lines}.csv", header)

    raw, meta = load_recording(csv_path)
    assert meta["format"] == "dsi7_csv"
    assert meta["sample_rate_hz"] == 300.0
    assert meta["metadata_mains_hz"] == 60.0
    assert meta["highpass_hz"] == 1.0
    assert meta["lowpass_hz"] == 30.0
    assert meta["trimmed_startup_s"] == config.STARTUP_TRIM_HP_SEC
    assert any("30–40 Hz" in w for w in meta["warnings"])
    assert raw.times[-1] == pytest.approx(125.0, abs=0.1)

    res = run_pipeline(csv_path, min_duration_sec=120.0)
    assert res["status"] == "done", res["failure_reason"]
    assert res["provenance"]["format"] == "dsi7_csv"
    assert res["provenance"]["trimmed_startup_s"] == config.STARTUP_TRIM_HP_SEC
    assert res["provenance"]["original_filter_settings"] == "HP:1.0Hz LP:30.0Hz"


def test_legacy_channel_normalization_and_qc_provenance(edf_path):
    raw = make_raw(duration=250.0, aux=False)
    raw.rename_channels({"T7": "  eeg t3-le  ", "T8": "EEG T4-REF", "P7": "T5-Pz", "P8": "T6-AVG"})
    cleaned = sanitize_raw(raw)
    assert {"T7", "T8", "P7", "P8"} <= set(cleaned.ch_names)

    res = run_pipeline(edf_path, min_duration_sec=240.0)
    assert res["status"] == "done"

    # Explicit QC structure
    qc = res["qc"]
    assert len(qc["per_channel"]) == 19
    sample_ch = qc["per_channel"][0]
    for key in ("channel", "status", "bad_segment_pct", "clean_epochs", "total_epochs", "std_uv", "max_abs_uv", "flatline_flag"):
        assert key in sample_ch
    g = qc["global"]
    for key in ("simultaneous_clean_epochs", "total_epochs", "clean_epoch_pct", "clean_epochs_before_repair", "clean_epochs_after_repair", "car_applied", "interpolated_channels", "omitted_channels"):
        assert key in g

    # Explicit provenance structure
    prov = res["provenance"]
    for key in (
        "pipeline_version", "timestamp_utc", "filename", "format", "sample_rate_hz",
        "original_filter_settings", "bandpass_hz", "notch_mode", "metadata_mains_hz",
        "detected_mains_hz", "applied_notch_hz", "mains_snr_50_60", "reference_method",
        "car_applied", "epoch_length_s", "rejection_ptp_uv", "trimmed_startup_s",
        "artifact_repair_method", "ica_removed_components", "channels_present", "channels_missing",
    ):
        assert key in prov


@pytest.mark.parametrize("repair", ["ica", "autoreject"])
def test_optional_artifact_repair_fallbacks(edf_path, repair):
    res = run_pipeline(edf_path, min_duration_sec=240.0, artifact_repair=repair)
    assert res["status"] == "done", res["failure_reason"]
    assert res["provenance"]["artifact_repair_method"] == repair
    assert "clean_epochs_before_repair" in res["qc"]["global"]
    assert "clean_epochs_after_repair" in res["qc"]["global"]
