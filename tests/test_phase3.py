"""Focused Phase 3 tests: waveform preview cache/API, PSD dB & LP metadata, and colorbar clamping."""

import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import requests
from conftest import make_raw, write_edf

from qeeg import config, run_pipeline
from qeeg.preprocess import WaveformPreviewCache, build_waveform_preview

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_dsi7_csv_lp30(path: Path, sfreq: float = 300.0, duration_s: float = 135.0) -> Path:
    channels = ["F3", "F4", "C3", "C4", "P3", "P4", "Pz"]
    n_samples = int(round(sfreq * duration_s))
    t = np.arange(n_samples) / sfreq
    rng = np.random.default_rng(config.RANDOM_STATE)
    header = [
        "# DSI-7 Export",
        f"# Sample_Frequency_(Hz): {sfreq}",
        "# Mains_Frequency_(Hz): 60",
        "# EEG Filter Settings: HP:0.5Hz LP:30.0Hz",
        "# Reference: LE",
    ]
    cols = []
    for idx in range(len(channels)):
        sig = 12.0 * np.sin(2 * np.pi * 10.0 * t + idx * 0.2) + 4.0 * np.sin(2 * np.pi * 6.0 * t)
        sig += rng.laplace(0.0, 2.0, n_samples)
        cols.append(sig)
    lines = list(header)
    lines.append(",".join(["Time"] + channels))
    for i in range(n_samples):
        vals = [f"{t[i]:.4f}"] + [f"{cols[c][i]:.3f}" for c in range(len(channels))]
        lines.append(",".join(vals))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_waveform_preview_cache_window_clamping_lru_and_ttl():
    raw_pre = make_raw(duration=40.0, blinks=False)
    raw_flt = raw_pre.copy()
    # Inject a high-amplitude artifact inside epoch 2 (4.0 s - 6.0 s) on Fp1.
    s0 = int(4.5 * raw_flt.info["sfreq"])
    raw_flt._data[0, s0 : s0 + 40] += 260e-6

    preview = build_waveform_preview(raw_pre, raw_flt)
    assert abs(preview["preview_sfreq_hz"] - config.PREVIEW_TARGET_SFREQ_HZ) < 5.0
    assert any(ep["is_rejected"] and ep["start_s"] == 4.0 for ep in preview["epoch_mask"])

    cache = WaveformPreviewCache(max_entries=2, ttl_seconds=60.0)
    id1, meta1 = cache.put(preview)
    assert meta1["preview_available"] is True
    assert meta1["max_window_s"] == config.PREVIEW_MAX_WINDOW_S

    win = cache.get_window(id1, start_s=0.0, window_s=10.0, channels=["Fp1", "O1"])
    assert win is not None
    assert win["channels"] == ["Fp1", "O1"]
    assert win["window_s"] == 10.0
    assert win["start_s"] == 0.0
    assert win["end_s"] == 10.0
    assert set(win["raw_uv"].keys()) == {"Fp1", "O1"}
    assert set(win["filtered_uv"].keys()) == {"Fp1", "O1"}
    assert len(win["raw_uv"]["Fp1"]) > 1000
    assert any(ep["start_s"] == 4.0 and "Fp1" in ep["offending_channels"] for ep in win["rejected_epochs"])

    # Window length clamps to PREVIEW_MAX_WINDOW_S (30.0 s)
    wide = cache.get_window(id1, start_s=0.0, window_s=999.0)
    assert wide is not None
    assert wide["window_s"] == config.PREVIEW_MAX_WINDOW_S

    # LRU eviction keeps at most max_entries=2
    id2, _ = cache.put(preview)
    id3, _ = cache.put(preview)
    assert len(cache) == 2
    assert cache.get_window(id1) is None
    assert cache.get_window(id2) is not None
    assert cache.get_window(id3) is not None

    # TTL expiry evicts stale entries
    short_cache = WaveformPreviewCache(max_entries=2, ttl_seconds=0.05)
    tid, _ = short_cache.put(preview)
    time.sleep(0.1)
    assert short_cache.get_window(tid) is None


def test_analyze_and_waveforms_endpoints_keep_result_lean(tmp_path):
    db_file = tmp_path / "phase3_visits.db"
    env = {**os.environ, config.DB_PATH_ENV_VAR: str(db_file)}
    port = 18013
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

    edf_path = write_edf(make_raw(duration=130.0), tmp_path / "p3_sample.edf")
    try:
        assert ready, "Server failed to start."

        h = requests.get(f"{base_url}/api/health", timeout=5)
        assert h.status_code == 200
        hj = h.json()
        assert hj["preview_max_window_s"] == config.PREVIEW_MAX_WINDOW_S
        assert hj["preview_target_sfreq_hz"] == config.PREVIEW_TARGET_SFREQ_HZ

        with edf_path.open("rb") as fh:
            r = requests.post(
                f"{base_url}/api/analyze",
                files={"file": ("p3_sample.edf", fh, "application/octet-stream")},
                data={"min_duration": "120", "condition": "EC", "visit": "baseline"},
                timeout=60,
            )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body.get("preview_id")
        assert body["preview"]["preview_available"] is True

        # Ensure raw/downsampled waveform arrays are NOT stored inside result.json payload.
        result = body["result"]
        for forbidden in ("raw_uv", "filtered_uv", "_preview_ref", "epoch_mask"):
            assert forbidden not in result

        pid = body["preview_id"]
        w = requests.get(
            f"{base_url}/waveforms/{pid}",
            params={"start_s": 0, "window_s": 10, "channels": "Fp1,O1,O2"},
            timeout=10,
        )
        assert w.status_code == 200, w.text
        wj = w.json()
        assert wj["channels"] == ["Fp1", "O1", "O2"]
        assert wj["window_s"] == 10.0
        assert abs(wj["end_s"] - 10.0) < 0.05
        assert set(wj["raw_uv"].keys()) == {"Fp1", "O1", "O2"}

        # Clamped max window
        w_big = requests.get(
            f"{base_url}/waveforms/{pid}",
            params={"start_s": 0, "window_s": 120},
            timeout=10,
        )
        assert w_big.status_code == 200
        assert w_big.json()["window_s"] == config.PREVIEW_MAX_WINDOW_S

        # Missing preview returns structured 404
        missing = requests.get(f"{base_url}/waveforms/nonexistent-id-12345", timeout=5)
        assert missing.status_code == 404
        assert missing.json()["error_code"] == "PREVIEW_NOT_FOUND"

        # Timeline raw upload also returns top-level preview_id without storing waveforms in SQLite.
        requests.post(f"{base_url}/patients", json={"patient_id": "P3-001"}, timeout=5)
        with edf_path.open("rb") as fh:
            vr = requests.post(
                f"{base_url}/patients/P3-001/visits",
                files={"file": ("p3_sample.edf", fh, "application/octet-stream")},
                data={"min_duration_s": "120", "condition": "EC", "visit_label": "Baseline"},
                timeout=60,
            )
        assert vr.status_code == 201, vr.text
        vj = vr.json()
        assert vj.get("preview_id")
        visit_id = vj["visit_id"]
        stored = requests.get(f"{base_url}/visits/{visit_id}", timeout=5).json()
        for forbidden in ("raw_uv", "filtered_uv", "_preview_ref", "epoch_mask"):
            assert forbidden not in stored["summary_json"]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def test_psd_payload_uv2_db_lp_metadata_and_no_deprecated_api(tmp_path):
    csv_path = _write_dsi7_csv_lp30(tmp_path / "dsi7_lp30.csv")
    res = run_pipeline(csv_path, min_duration_sec=120.0, condition="EC")
    assert res["status"] == "done", res.get("failure_reason")

    psd = res["psd"]
    freqs = psd["freqs_hz"]
    assert min(freqs) <= 1.0 + 1e-6
    assert max(freqs) >= 39.5
    assert psd["pre_applied_lp_hz"] == 30.0
    assert set(psd["power_uv2_hz"].keys()) == set(psd["channels"].keys())
    assert set(psd["power_db"].keys()) == set(psd["channels"].keys())

    for ch in psd["channels"]:
        uv2 = np.asarray(psd["power_uv2_hz"][ch], dtype=float)
        db = np.asarray(psd["power_db"][ch], dtype=float)
        assert np.all(np.isfinite(uv2))
        assert np.all(np.isfinite(db))
        expected_db = 10.0 * np.log10(np.maximum(uv2, config.PSD_DB_FLOOR_EPS))
        assert np.allclose(db, expected_db, atol=1e-3)

    # Confirm no deprecated psd_welch calls exist in qeeg/ or demo/.
    for folder in (REPO_ROOT / "qeeg", REPO_ROOT / "demo"):
        for py_file in folder.glob("*.py"):
            assert "psd_welch" not in py_file.read_text(encoding="utf-8"), py_file


def test_topomap_palettes_clamping_and_autoscale_rules_in_ui():
    html = (REPO_ROOT / "demo" / "index.html").read_text(encoding="utf-8")

    # Separate sequential ramps & locked range constants
    for hex_code in ("#fff7e6", "#fed976", "#fd8d3c", "#e31a1c", "#800026"):
        assert hex_code in html
    for hex_code in ("#f0f9e8", "#bae4bc", "#7bccc4", "#2b8cbe", "#084081"):
        assert hex_code in html
    assert "Auto-scaled - do not compare colors across scans" in html
    assert "1–40 Hz ratio" in html
    assert "clampGridValues" in html
    assert "0.8" in html and "0.5" in html
    assert "Math.max(0," in html or "Math.max(0.0" in html or "vmin = 0" in html or "minVal = 0" in html

    # Verify spline clamping math helper in Python mirrors UI clamping contract:
    # Alpha [0.00, 0.80], Theta [0.00, 0.50], auto-scale min >= 0.00.
    def clamp_grid(values, vmin, vmax):
        return [min(vmax, max(vmin, v)) for v in values]

    assert clamp_grid([-0.08, 0.0, 0.42, 0.95], 0.0, 0.80) == [0.0, 0.0, 0.42, 0.80]
    assert clamp_grid([-0.05, 0.12, 0.65], 0.0, 0.50) == [0.0, 0.12, 0.50]
