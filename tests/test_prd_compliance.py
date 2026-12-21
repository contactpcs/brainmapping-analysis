"""PRD compliance, multi-format ingestion, CAR isolation, schema, and wording checks."""

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import mne
import numpy as np
import pytest
from conftest import SFREQ, make_raw, write_bdf, write_edf, write_nedf

from qeeg import config, run_pipeline
from qeeg.io_loader import clean_raw_edf, load_and_validate
from worker import analyze_eeg_file

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI = REPO_ROOT / "run_cli.py"

REQUIRED_RESULT_KEYS = {
    "recording_id",
    "condition",
    "visit",
    "pipeline_version",
    "status",
    "failure_reason",
    "quality_pct",
    "bad_channels",
    "bad_channel_names",
    "measures",
    "z_scores",
    "bands",
    "reference_status",
    "map_values",
    "processing_log",
    "disclaimer",
}


def test_multiformat_edf_bdf_nedf_and_legacy_labels(tmp_path):
    legacy_map = {"T7": "EEG T3-A1A2", "T8": "EEG T4-REF", "P7": "T5-LE", "P8": "T6-AVG"}
    channels = [legacy_map.get(c, c) for c in config.REQUIRED_CHANNELS_1020]
    raw_base = make_raw(duration=250.0, aux=False)
    raw_legacy = raw_base.copy()
    raw_legacy.rename_channels(legacy_map)
    assert set(channels) == set(raw_legacy.ch_names)

    for ext, writer in ((".edf", write_edf), (".bdf", write_bdf), (".nedf", write_nedf)):
        file_path = writer(raw_legacy, tmp_path / f"sample{ext}")
        loaded, bad = load_and_validate(file_path, [], min_duration_sec=240.0)
        assert tuple(loaded.ch_names) == config.REQUIRED_CHANNELS_1020
        assert bad == []

    # Full pipeline smoke test on .nedf
    nedf_result = analyze_eeg_file(
        write_nedf(raw_legacy, tmp_path / "full.nedf"),
        recording_id="rec-nedf-01",
    )
    assert nedf_result["status"] == "done", nedf_result["failure_reason"]
    assert nedf_result["recording_id"] == "rec-nedf-01"
    assert set(nedf_result["measures"]) == set(config.MEASURES)


def test_extra_channels_dropped_before_car(tmp_path):
    base_raw = make_raw(duration=250.0, aux=False)
    base_bdf = write_bdf(base_raw, tmp_path / "base_19.bdf")
    base_res = run_pipeline(base_bdf)

    # Add extra 10-10 and auxiliary channels carrying strong 10 Hz interference.
    extra_names = ["AF3", "AF4", "FC5", "FC6", "CP1", "CP2", "ECG", "EOG", "EMG", "STI"]
    t = np.arange(base_raw.n_times) / SFREQ
    extra_data = np.vstack([
        80e-6 * np.sin(2 * np.pi * 10.0 * t + idx) for idx in range(len(extra_names))
    ])
    combined = np.vstack([base_raw.get_data(), extra_data])
    info = mne.create_info(list(base_raw.ch_names) + extra_names, SFREQ, "eeg")
    raw_32 = mne.io.RawArray(combined, info, verbose="ERROR")
    res_32 = run_pipeline(write_bdf(raw_32, tmp_path / "extra_ch.bdf"))

    assert res_32["status"] == "done"
    assert res_32["measures"] == base_res["measures"]
    assert res_32["map_values"] == base_res["map_values"]


def test_missing_channel_fails_cleanly_with_schema(tmp_path):
    raw = make_raw(duration=250.0).drop_channels(["O2"])
    result = analyze_eeg_file(
        write_edf(raw, tmp_path / "missing_o2.edf"),
        recording_id="rec-miss",
        allow_partial_montage=False,
    )
    assert REQUIRED_RESULT_KEYS <= set(result)
    assert result["status"] == "failed"
    assert "Re-record needed" in result["failure_reason"]
    assert "O2" in result["failure_reason"]
    assert result["measures"] is result["z_scores"] is result["bands"] is result["map_values"] is None
    assert result["disclaimer"] == config.DISCLAIMER


def test_rule_r1_less_than_60s_clean_data_fails(tmp_path):
    raw = make_raw(duration=250.0, blinks=False)
    epoch_samples = int(2.0 * SFREQ)
    # Contaminate epochs 20..75 on Fp1 (44.8%) and epochs 76..124 on Fp2 (39.2%),
    # leaving only 20 clean epochs (40 s < 60 s) without triggering >50% bad-channel interpolation.
    for ep in range(20, 76):
        start = ep * epoch_samples
        raw._data[0, start + 50 : start + 150] += 220e-6
    for ep in range(76, 125):
        start = ep * epoch_samples
        raw._data[1, start + 50 : start + 150] -= 220e-6
    result = run_pipeline(write_edf(raw, tmp_path / "dirty.edf"))
    assert result["status"] == "failed"
    assert "Re-record needed" in result["failure_reason"]
    assert result["clean_seconds"] < 60.0
    assert result["measures"] is result["z_scores"] is result["bands"] is result["map_values"] is None


def test_19_channel_map_values_and_eeg_result_schema(edf_path):
    result = analyze_eeg_file(edf_path, recording_id="rec-schema-01")
    assert REQUIRED_RESULT_KEYS <= set(result)
    assert result["status"] == "done"
    assert result["failure_reason"] is None
    assert result["reference_status"] == "Reference being built"
    assert result["z_scores"] is result["bands"] is None
    assert isinstance(result["bad_channels"], int)
    assert isinstance(result["bad_channel_names"], list)
    assert isinstance(result["quality_pct"], float)
    assert result["disclaimer"] == config.DISCLAIMER

    map_values = result["map_values"]
    assert list(map_values) == list(config.REQUIRED_CHANNELS_1020)
    for ch, entry in map_values.items():
        assert 0.0 <= entry["rel_alpha"] <= 1.0 and math.isfinite(entry["rel_alpha"]), ch
        assert 0.0 <= entry["rel_theta"] <= 1.0 and math.isfinite(entry["rel_theta"]), ch
        assert entry["z_rel_alpha"] is None
        assert entry["z_rel_theta"] is None


def test_eeg_reference_schema_and_cli_integration(edf_path, tmp_path):
    pre_norm_ref = {
        "eeg_machine": "Enobio 20",
        "version": "0.1",
        "built_at": "2026-12-15T00:00:00Z",
        "n": 9,
        "measures": {m: {"mean": 0.0, "sd": 0.5} for m in config.MEASURES},
    }
    pre_res = analyze_eeg_file(edf_path, reference_data=pre_norm_ref)
    assert pre_res["reference_status"] == "Reference being built"
    assert pre_res["z_scores"] is pre_res["bands"] is None

    base_res = analyze_eeg_file(edf_path)
    # Construct reference means so the 5 measures land in all 3 band categories.
    m = base_res["measures"]
    active_ref = {
        "eeg_machine": "Enobio 20",
        "version": "1.0",
        "built_at": "2026-12-15T00:00:00Z",
        "n": 12,
        "measures": {
            "frontal_alpha_asymmetry": {"mean": m["frontal_alpha_asymmetry"], "sd": 0.2},  # z = 0 -> typical
            "theta_alpha_ratio": {"mean": m["theta_alpha_ratio"] - 0.4, "sd": 0.2},       # z = 2.0 -> mildly different
            "alpha_power": {"mean": m["alpha_power"] + 0.3, "sd": 0.1},                   # z = -3.0 -> clearly different
            "beta_power": {"mean": m["beta_power"], "sd": 0.1},                           # z = 0 -> typical
            "peak_alpha_frequency": {"mean": m["peak_alpha_frequency"], "sd": 0.5},       # z = 0 -> typical
        },
        "channels": {
            ch: {
                "rel_alpha": {"mean": base_res["map_values"][ch]["rel_alpha"], "sd": 0.1},
                "rel_theta": {"mean": base_res["map_values"][ch]["rel_theta"] - 0.1, "sd": 0.1},
            }
            for ch in config.REQUIRED_CHANNELS_1020
        },
    }
    ref_path = tmp_path / "reference.json"
    out_path = tmp_path / "cli_out.json"
    ref_path.write_text(json.dumps(active_ref), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(CLI),
            "--input",
            str(edf_path),
            "--recording-id",
            "rec-cli-12",
            "--reference-json",
            str(ref_path),
            "--output",
            str(out_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert config.DISCLAIMER in proc.stdout
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["recording_id"] == "rec-cli-12"
    assert loaded["reference_status"] == "Provisional reference, n=12"
    assert loaded["bands"]["frontal_alpha_asymmetry"] == "typical"
    assert loaded["bands"]["theta_alpha_ratio"] == "mildly different"
    assert loaded["bands"]["alpha_power"] == "clearly different"
    assert loaded["z_scores"]["theta_alpha_ratio"] == pytest.approx(2.0, abs=1e-3)
    assert loaded["z_scores"]["alpha_power"] == pytest.approx(-3.0, abs=1e-3)
    assert all(
        entry["z_rel_alpha"] == pytest.approx(0.0, abs=1e-3)
        and entry["z_rel_theta"] == pytest.approx(1.0, abs=1e-3)
        for entry in loaded["map_values"].values()
    )


def test_prd_section_11_wording_and_disclaimer_compliance(edf_path, tmp_path):
    banned = re.compile(
        r"(" + "diagnos" + r"e|" + "predicts " + r"response|\b" + "A" + "I" + r"\b|"
        + "artificial " + r"intelligence)",
        re.IGNORECASE,
    )
    files = [
        p
        for p in REPO_ROOT.rglob("*")
        if p.is_file()
        and ".venv" not in p.parts
        and ".pytest_cache" not in p.parts
        and "__pycache__" not in p.parts
        and (p.suffix in {".py", ".md"} or p.name == "Dockerfile")
    ]
    assert files
    for file_path in files:
        text = file_path.read_text(encoding="utf-8")
        assert not banned.search(text), f"Prohibited term found in {file_path}"

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert config.DISCLAIMER in readme_text

    done_out = analyze_eeg_file(edf_path, recording_id="rec-comp-1")
    bad_file = tmp_path / "corrupt.edf"
    bad_file.write_bytes(b"corrupt")
    failed_out = analyze_eeg_file(bad_file, recording_id="rec-comp-2")
    for payload in (done_out, failed_out):
        serialized = json.dumps(payload)
        assert config.DISCLAIMER in serialized
        assert not banned.search(serialized)


def test_clean_raw_edf_300hz_non_scalp_affixes_and_collision(tmp_path):
    # Build a 300 Hz recording with noisy non-scalp channels mistakenly typed as eeg,
    # -Pz / -LE / -REF / -A1 / -A2 affixes, and a T3+T7 collision.
    sfreq = 300.0
    base = make_raw(duration=130.0, sfreq=sfreq, aux=False)
    rename_map = {
        "Fp1": "EEG Fp1-Pz",
        "Fp2": "EEG Fp2-REF",
        "Fz": "EEG-Fz-LE",
        "F3": "F3-AVG",
        "F4": "F4-A1",
        "P3": "P3-A2",
        "T8": "EEG T4-Pz",
        "P7": "T5-Pz",
        "P8": "EEG T6",
    }
    base.rename_channels(rename_map)

    n_times = base.n_times
    extra_names = [
        "EEG LE-Pz",
        "Event",
        "Trigger",
        "Status",
        "Photic",
        "ECG",
        "EOG",
        "EMG",
        "IBI",
        "Annot",
        "T3",  # T7 is already present -> must not collide on T3->T7
    ]
    extra_data = np.ones((len(extra_names), n_times)) * 1e-4
    combined = np.vstack([base.get_data(), extra_data])
    info = mne.create_info(list(base.ch_names) + extra_names, sfreq, "eeg")
    raw_in = mne.io.RawArray(combined, info, verbose="ERROR")
    edf = write_edf(raw_in, tmp_path / "messy_300hz_raw.edf")

    cleaned = clean_raw_edf(edf)
    assert cleaned.info["sfreq"] == 300.0
    assert set(config.CANONICAL_19_CHANNELS) <= set(cleaned.ch_names)
    for dropped in ("EEG LE-Pz", "LE", "Event", "Trigger", "Status", "Photic", "ECG", "EOG", "EMG", "IBI", "Annot"):
        assert dropped not in cleaned.ch_names
    assert "T3" in cleaned.ch_names and "T7" in cleaned.ch_names

    # Full pipeline runs cleanly at 300 Hz with all 19 canonical channels
    res = analyze_eeg_file(edf, min_duration_sec=120.0)
    assert res["status"] == "done", res["failure_reason"]
    assert res["montage_warning"] is None
    assert "Loaded 30 channels at 300.0 Hz; retained 19 standard_1020 channels." in res["processing_log"]


def test_partial_montage_strict_rejection_and_optional_partial_mode(tmp_path):
    partial_chs = ("F3", "F4", "C3", "C4", "P3", "P4", "Pz")
    raw_7 = make_raw(duration=130.0, sfreq=300.0, aux=False, blinks=False, channels=partial_chs)
    edf_7 = write_edf(raw_7, tmp_path / "seven_ch_filtered.edf")

    # Explicit allow_partial_montage=False rejects cleanly with detected + missing channels.
    assert config.ALLOW_PARTIAL_MONTAGE is True
    strict_res = analyze_eeg_file(edf_7, min_duration_sec=120.0, allow_partial_montage=False)
    assert strict_res["status"] == "failed"
    assert "Re-record needed" in strict_res["failure_reason"]
    assert "19-channel 10-20" in strict_res["failure_reason"]
    assert "detected 7/19: F3, F4, C3, C4, P3, Pz, P4" in strict_res["failure_reason"]
    assert "O1" in strict_res["failure_reason"] and "Fp1" in strict_res["failure_reason"]
    assert any("_filtered.edf" in line for line in strict_res["processing_log"])

    # Default (ALLOW_PARTIAL_MONTAGE=True) skips CAR (<16 ch), computes FAA, and nulls missing metrics.
    active_ref = {
        "n": 10,
        "measures": {m: {"mean": 0.0, "sd": 0.5} for m in config.MEASURES},
    }
    partial_res = analyze_eeg_file(
        edf_7,
        min_duration_sec=120.0,
        reference_data=active_ref,
    )
    assert partial_res["status"] == "done", partial_res["failure_reason"]
    assert partial_res["montage_warning"] == "Partial montage (7/19 channels)"
    assert any("average reference skipped" in w.lower() for w in partial_res["warnings"])
    assert any("skipped average reference" in line.lower() for line in partial_res["processing_log"])
    assert isinstance(partial_res["measures"]["frontal_alpha_asymmetry"], float)
    assert partial_res["measures"]["theta_alpha_ratio"] is None
    assert partial_res["measures"]["alpha_power"] is None
    assert partial_res["measures"]["beta_power"] is None
    assert partial_res["measures"]["peak_alpha_frequency"] is None
    assert isinstance(partial_res["z_scores"]["frontal_alpha_asymmetry"], float)
    assert partial_res["z_scores"]["peak_alpha_frequency"] is None
    assert set(partial_res["map_values"]) == set(partial_chs)

