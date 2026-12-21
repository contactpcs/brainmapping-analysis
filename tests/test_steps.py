"""Unit tests per processing step."""

import mne
import numpy as np
import pytest
from conftest import AUX, DURATION_S, SFREQ, blink_times, make_raw, write_edf
from scipy.stats import kurtosis

from qeeg import config, run_pipeline
from qeeg.features import compute_measures, welch_psd
from qeeg.io_loader import detect_bad_channels, load_and_validate, sanitize_name, select_channels
from qeeg.preprocess import is_blink_topography, remove_blinks, standardise
from qeeg.quality import QualityError, gate_epochs, quality_warnings
from qeeg.scoring import classify, score


@pytest.mark.parametrize(
    "raw_name, expected",
    [
        ("EEG Fp1-REF", "Fp1"), ("EEG-FZ-LE", "Fz"), ("cz-AVG", "Cz"), ("O1-M2", "O1"),
        ("EEG Fp1-A1A2", "Fp1"), ("EEG T3-A1A2", "T7"), ("O2-A1", "O2"),
        ("T3", "T7"), ("T4-A", None), ("T5", "P7"), ("EEG T6-M1", "P8"),
        ("EXT", None), ("X", None), ("LOC-A2", None), ("A1", None), ("ECG", None),
    ],
)
def test_sanitize_name(raw_name, expected):
    assert sanitize_name(raw_name) == expected


def test_select_channels_drops_aux():
    raw = select_channels(make_raw(duration=2.0))
    assert tuple(raw.ch_names) == config.REQUIRED_CHANNELS_1020
    assert not set(AUX) & set(raw.ch_names)


def test_missing_channel_fails():
    raw = make_raw(duration=2.0).drop_channels(["Cz"])
    with pytest.raises(QualityError, match="Cz"):
        select_channels(raw, allow_partial_montage=False)


def test_short_recording_fails(tmp_path):
    result = run_pipeline(write_edf(make_raw(duration=200.0), tmp_path / "short.edf"))
    assert result["status"] == "failed"
    assert "at least 240 s" in result["failure_reason"]
    assert result["measures"] is None


def test_unreadable_file_fails(tmp_path):
    path = tmp_path / "broken.edf"
    path.write_bytes(b"not an edf file")
    assert run_pipeline(path)["status"] == "failed"


def test_blink_channels_are_not_marked_bad():
    raw = select_channels(make_raw())
    assert kurtosis(raw.get_data(picks="Fp1")[0]) > 10  # the old rule would flag it
    assert detect_bad_channels(raw) == []


def _damage(raw, name, fraction, amplitude_uv, mode):
    """Alter the first `fraction` of 2 s windows of one channel."""
    row = raw.ch_names.index(name)
    size = int(config.CHECK_WINDOW_S * raw.info["sfreq"])
    stop = int(round(raw.n_times // size * fraction)) * size
    t = np.arange(stop) / raw.info["sfreq"]
    if mode == "flat":
        raw._data[row, :stop] = 0.0
    else:  # 10 Hz oscillation with the given peak amplitude
        raw._data[row, :stop] = amplitude_uv * 1e-6 * np.sin(2 * np.pi * 10.0 * t)


@pytest.mark.parametrize(
    "fraction, amplitude_uv, mode, is_bad",
    [
        (1.0, 0.0, "flat", True),  # dead channel
        (0.7, 0.0, "flat", True),  # mostly dead
        (0.3, 0.0, "flat", False),
        (1.0, 200.0, "wave", True),  # median window std about 141 uV
        (0.7, 100.0, "wave", True),  # 200 uV peak-to-peak, std only 71 uV
        (0.3, 45.0, "wave", False),  # 90 uV peak-to-peak: under every limit
        (0.3, 100.0, "wave", True),  # 200 uV pops, over 4x the cap baseline in >15%
        (0.3, 400.0, "wave", True),  # 800 uV peak-to-peak in >20% of windows
        (0.1, 400.0, "wave", False),  # isolated transient
    ],
)
def test_bad_channel_criteria(fraction, amplitude_uv, mode, is_bad):
    raw = select_channels(make_raw(duration=100.0))
    _damage(raw, "Cz", fraction, amplitude_uv, mode)
    original = raw.get_data().copy()
    assert detect_bad_channels(raw) == (["Cz"] if is_bad else [])
    assert np.array_equal(raw.get_data(), original)  # checked on a copy


def test_up_to_three_bad_channels_are_interpolated(tmp_path):
    raw = make_raw(duration=250.0)
    raw._data[raw.ch_names.index("Cz")] = 0.0
    loaded, bad = load_and_validate(write_edf(raw, tmp_path / "one_bad.edf"), [])
    assert bad == ["Cz"] and loaded.info["bads"] == []
    assert loaded.get_data(picks="Cz").std() > config.FLAT_STD_V


def test_more_than_three_bad_channels_fails(tmp_path):
    raw = make_raw(duration=250.0)
    for name in ("C3", "Cz", "C4"):
        raw._data[raw.ch_names.index(name)] = 0.0
    raw._data[raw.ch_names.index("P3")] *= 40.0
    result = run_pipeline(write_edf(raw, tmp_path / "bad.edf"))
    assert result["status"] == "failed"
    assert "Re-record needed" in result["failure_reason"]
    assert result["bad_channels"] == 4
    assert sorted(result["bad_channel_names"]) == ["C3", "C4", "Cz", "P3"]
    assert result["measures"] is result["z_scores"] is result["bands"] is result["map_values"] is None


def test_too_little_clean_data_fails():
    raw = select_channels(make_raw(duration=250.0))
    # A 400 uV step inside every epoch except the first 20 (40 s clean).
    starts = np.arange(20 * 1000, raw.n_times, 1000)
    for start in starts:
        raw._data[0, start + 100 : start + 200] += 400e-6
    with pytest.raises(QualityError, match="clean data") as err:
        gate_epochs(raw, [], [])
    assert err.value.clean_seconds == 40.0
    assert err.value.quality_pct == 16.0


def assert_blinks_attenuated(before, after, names, duration=DURATION_S):
    half = int(0.4 * config.SFREQ)
    for name in names:
        peaks = []
        for raw in (before, after):
            x = raw.get_data(picks=name)[0]
            segments = [x[int(c * config.SFREQ) - half : int(c * config.SFREQ) + half]
                        for c in blink_times(duration)]
            peaks.append(np.ptp(np.mean(segments, axis=0)))
        assert peaks[1] < 0.25 * peaks[0], f"{name}: {peaks}"


def test_blink_attenuation():
    before = standardise(select_channels(make_raw()), [])
    assert_blinks_attenuated(before, remove_blinks(before, []), ("Fp1", "Fp2"))


def test_topography_guard():
    names = list(config.REQUIRED_CHANNELS_1020)
    weights = np.full(len(names), 0.1)
    weights[:2] = 1.0
    assert is_blink_topography(weights, names)
    weights[1] = -1.0
    assert not is_blink_topography(weights, names)
    weights[:2] = 0.05
    assert not is_blink_topography(weights, names)


def _sinusoid_epochs():
    """Bin-centred sinusoids, so band-power ratios equal amplitude-squared ratios."""
    sfreq = config.SFREQ
    t = np.arange(int(config.EPOCH_S * sfreq)) / sfreq
    amps = {name: (3.0, 5.0, 2.0) for name in config.REQUIRED_CHANNELS_1020}  # theta, alpha, beta
    amps["F3"], amps["F4"] = (4.0, 4.0, 1.0), (2.0, 8.0, 3.0)
    amps["O1"] = amps["O2"] = amps["Pz"] = (3.0, 12.0, 2.0)
    data = np.array([
        sum(a * np.sin(2 * np.pi * f * t) for a, f in zip(amps[name], (6.0, 10.0, 20.0)))
        for name in config.REQUIRED_CHANNELS_1020
    ]) * 1e-6
    info = mne.create_info(list(config.REQUIRED_CHANNELS_1020), sfreq, "eeg")
    return mne.EpochsArray(np.stack([data] * 3), info, verbose="ERROR"), amps


def test_five_measures_to_four_decimals():
    epochs, amps = _sinusoid_epochs()
    psd, freqs = welch_psd(epochs)
    got = compute_measures(psd, freqs, epochs.ch_names)

    def relative(channel, band):
        return amps[channel][band] ** 2 / sum(a**2 for a in amps[channel])

    expected = {
        "frontal_alpha_asymmetry": np.log(8.0**2) - np.log(4.0**2),
        "theta_alpha_ratio": sum(amps[c][0] ** 2 for c in config.FRONTAL)
        / sum(amps[c][1] ** 2 for c in config.FRONTAL),
        "alpha_power": np.mean([relative(c, 1) for c in config.POSTERIOR]),
        "beta_power": np.mean([relative(c, 2) for c in config.FRONTAL]),
        "peak_alpha_frequency": 10.0,
    }
    for name, value in expected.items():
        assert got[name] == pytest.approx(value, abs=5e-5), name


@pytest.mark.parametrize(
    "z, band",
    [(0, "typical"), (-1.49, "typical"), (1.5, "mildly different"),
     (-2.5, "mildly different"), (2.51, "clearly different")],
)
def test_classify(z, band):
    assert classify(z) == band


def test_reference_rules():
    epochs, _ = _sinusoid_epochs()
    psd, freqs = welch_psd(epochs)
    measures = compute_measures(psd, freqs, epochs.ch_names)
    stats = {"n": 10, "mean": 0.0, "sd": 0.5}
    reference = {name: dict(stats) for name in config.MEASURES}

    few = {name: {**stats, "n": 9} for name in config.MEASURES}
    for missing in (None, few):
        scored = score(measures, psd, freqs, epochs.ch_names, missing)
        assert scored["reference_status"] == "Reference being built"
        assert scored["z_scores"] is scored["bands"] is None
        assert set(scored["map_values"]) == set(config.REQUIRED_CHANNELS_1020)
        assert all(
            entry["z_rel_alpha"] is None and entry["z_rel_theta"] is None
            for entry in scored["map_values"].values()
        )

    scored = score(measures, psd, freqs, epochs.ch_names, reference)
    assert scored["reference_status"] == "Provisional reference, n=10"
    assert scored["z_scores"]["peak_alpha_frequency"] == 20.0
    assert all(
        entry["z_rel_alpha"] is None and entry["z_rel_theta"] is None
        for entry in scored["map_values"].values()
    )

    for key in ("alpha_rel", "theta_rel"):
        reference[key] = {ch: dict(stats) for ch in config.REQUIRED_CHANNELS_1020}
    scored = score(measures, psd, freqs, epochs.ch_names, reference)
    assert len(scored["map_values"]) == 19
    assert all(
        isinstance(entry["z_rel_alpha"], float) and isinstance(entry["z_rel_theta"], float)
        for entry in scored["map_values"].values()
    )


def test_pipeline_end_to_end(edf_path):
    result = run_pipeline(edf_path)
    assert result["status"] == "done", result["failure_reason"]
    assert result["bad_channels"] == 0
    assert result["bad_channel_names"] == result["warnings"] == []
    assert result["pipeline_version"] == config.PIPELINE_VERSION
    assert result["quality_pct"] >= 85
    assert result["measures"]["peak_alpha_frequency"] == 10.0
    assert result["disclaimer"] == config.DISCLAIMER
    assert result["processing_log"][1] == (
        f"Loaded 23 channels at {SFREQ} Hz; retained 19 standard_1020 channels."
    )


@pytest.fixture(scope="module")
def research_edf(tmp_path_factory):
    raw = make_raw(duration=117.0, channels=config.REQUIRED_CHANNELS_RESEARCH_1010)
    return write_edf(raw, tmp_path_factory.mktemp("research") / "research.edf")


def test_research_recording_fails_with_clinical_defaults(research_edf):
    result = run_pipeline(research_edf, allow_partial_montage=False)
    assert result["status"] == "failed"
    assert "Re-record needed: Missing required channels: Fp1, Fp2, T7, T8." in result["failure_reason"]
    assert "19-channel 10-20" in result["failure_reason"]
    assert result["measures"] is None
    assert (result["montage_mode"], result["min_duration_sec"]) == ("standard_1020", 240.0)


def test_short_research_recording_still_needs_duration_override(research_edf):
    result = run_pipeline(research_edf, montage_mode="research_1010")
    assert result["status"] == "failed"
    assert "at least 240 s" in result["failure_reason"]


def test_research_recording_runs_end_to_end(research_edf):
    raw, bad = load_and_validate(research_edf, [], "research_1010", 60.0)
    assert tuple(raw.ch_names) == config.REQUIRED_CHANNELS_RESEARCH_1010
    assert bad == []

    before = standardise(raw, [])
    assert_blinks_attenuated(before, remove_blinks(before, []), ("AF3", "AF4"), duration=117.0)

    result = run_pipeline(
        research_edf,
        montage_mode="research_1010",
        min_duration_sec=60.0,
        artifact_repair="ica",
    )
    assert result["status"] == "done", result["failure_reason"]
    assert set(result["measures"]) == set(config.MEASURES)
    assert all(np.isfinite(v) for v in result["measures"].values())
    assert result["min_duration_sec"] == 60.0
    assert "montage_mode=research_1010, min_duration_sec=60.0" in result["processing_log"][0]
    assert any("AF3/AF4 proxy" in line for line in result["processing_log"])


@pytest.mark.parametrize(
    "settings",
    [{"montage_mode": "research"}, {"min_duration_sec": 59.9}, {"min_duration_sec": float("nan")}],
)
def test_invalid_settings_raise(research_edf, settings):
    with pytest.raises(ValueError):
        run_pipeline(research_edf, **settings)


def test_intermittent_pops_are_flagged_interpolated_and_warned(tmp_path):
    raw = make_raw(duration=250.0, blinks=False)  # quiet cap, about 23 uV peak-to-peak
    size = int(config.CHECK_WINDOW_S * SFREQ)
    t = np.arange(int(0.2 * SFREQ)) / SFREQ
    pop = 65e-6 * np.sin(2 * np.pi * 5.0 * t)  # 130 uV peak-to-peak
    row = raw.ch_names.index("F4")
    for window in range(0, raw.n_times // size, 5):  # 20% of windows
        start = window * size + size // 2
        raw._data[row, start : start + pop.size] += pop

    clean = select_channels(raw.copy()).filter(1.0, 40.0, verbose=False).get_data()
    windows = clean[:, : clean.shape[1] // size * size].reshape(19, -1, size)
    assert 20e-6 < np.median(np.ptp(windows, axis=2)) < 30e-6

    result = run_pipeline(write_edf(raw, tmp_path / "pops.edf"))
    assert result["status"] == "done", result["failure_reason"]
    assert result["bad_channels"] == 1
    assert result["bad_channel_names"] == ["F4"]
    assert "Interpolated bad channels: F4." in result["processing_log"]
    assert result["warnings"] == [
        "Interpolated bad channels: F4 (affects frontal_alpha_asymmetry, theta_alpha_ratio, "
        "beta_power); interpret with caution."
    ]


def test_low_retention_warning():
    assert quality_warnings([], 60.0) == []
    assert quality_warnings([], 45.45) == [
        "Low epoch retention (45.45%); interpret measures with caution."
    ]


def test_large_blinks_on_quiet_cap_are_left_for_ica():
    raw = select_channels(make_raw(duration=250.0, blinks=False))
    pulse = sum(np.exp(-0.5 * ((raw.times - c) / 0.07) ** 2) for c in blink_times(250.0))
    raw._data[:2] += 130e-6 * pulse  # Fp1 and Fp2 only
    check = raw.copy().filter(1.0, 40.0, verbose=False).get_data()
    size = int(config.CHECK_WINDOW_S * SFREQ)
    ptp = np.ptp(check[:, : check.shape[1] // size * size].reshape(19, -1, size), axis=2)
    cap = np.median(ptp)
    assert 20e-6 < cap < 30e-6
    limit = max(config.POP_MIN_PTP_V, config.POP_CAP_MULTIPLE * cap)
    # Without the exemption, the intermittent-spike rule would flag both channels.
    assert ((ptp[:2] > limit).mean(axis=1) > config.MAX_POP_FRACTION).all()
    assert detect_bad_channels(raw) == []

    before = standardise(raw, [])
    assert_blinks_attenuated(before, remove_blinks(before, []), ("Fp1", "Fp2"), duration=250.0)


@pytest.mark.parametrize(
    "channels, name",
    [(config.REQUIRED_CHANNELS_1020, "Fp1"), (config.REQUIRED_CHANNELS_RESEARCH_1010, "AF3")],
)
def test_popped_frontal_electrode_is_still_caught(channels, name):
    raw = make_raw(duration=100.0, channels=channels, aux=False)
    _damage(raw, name, 0.3, 400.0, "wave")  # 800 uV peak-to-peak in 30% of windows
    assert detect_bad_channels(raw) == [name]


@pytest.mark.parametrize(
    "bad, impact",
    [
        (["P8", "T7"], "none of the 5 core measures directly"),
        (["Fz"], "affects theta_alpha_ratio, beta_power"),
        (["Pz", "P8"], "affects alpha_power, peak_alpha_frequency"),
    ],
)
def test_interpolation_warning_names_affected_measures(bad, impact):
    assert quality_warnings(bad, 100.0) == [
        f"Interpolated bad channels: {', '.join(bad)} ({impact}); interpret with caution."
    ]
