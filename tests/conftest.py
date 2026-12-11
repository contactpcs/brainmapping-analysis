"""Synthetic 19-channel EEG with known sinusoids, noise and frontal eye blinks."""

import sys
from pathlib import Path

import mne
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qeeg import config  # noqa: E402

SFREQ = 500.0
DURATION_S = 300.0
BLINK_PERIOD_S = 4.0
BLINK_UV = 90.0
# How strongly a blink appears on each channel (front to back).
BLINK_GAIN = {"Fp1": 1.0, "Fp2": 1.0, "AF3": 1.0, "AF4": 1.0, "FC5": 0.2, "FC6": 0.2, "F7": 0.35, "F3": 0.4, "Fz": 0.4, "F4": 0.4, "F8": 0.35}
AUX = ["EXT", "X", "Y", "Z"]


def blink_times(duration=DURATION_S):
    return np.arange(2.0, duration - 2.0, BLINK_PERIOD_S)


def make_raw(duration=DURATION_S, sfreq=SFREQ, seed=config.RANDOM_STATE, aux=True, blinks=True,
             channels=config.REQUIRED_CHANNELS_1020):
    """Enobio-style RawArray: 19 EEG channels (legacy T3..T6 labels absent) plus aux."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * sfreq)) / sfreq
    # Laplacian (not Gaussian) noise: like real EEG, it lets FastICA converge.
    data = rng.laplace(0.0, 4.0 / np.sqrt(2.0), (len(channels), t.size))  # microvolts
    for i, name in enumerate(channels):
        alpha = 12.0 if name in config.POSTERIOR else 5.0
        data[i] += alpha * np.sin(2 * np.pi * 10.0 * t + i * 0.3)
        data[i] += 3.0 * np.sin(2 * np.pi * 6.0 * t + i * 0.7)
        data[i] += 2.0 * np.sin(2 * np.pi * 20.0 * t + i * 1.1)
    if blinks:
        pulse = sum(np.exp(-0.5 * ((t - c) / 0.07) ** 2) for c in blink_times(duration))
        for i, name in enumerate(channels):
            data[i] += BLINK_UV * BLINK_GAIN.get(name, 0.0) * pulse

    names = list(channels)
    data *= 1e-6
    if aux:
        names += AUX
        data = np.vstack([data, rng.normal(0.0, 1e-2, (len(AUX), t.size))])
    return mne.io.RawArray(data, mne.create_info(names, sfreq, "eeg"), verbose="ERROR")


def write_edf(raw, path):
    mne.export.export_raw(path, raw, fmt="edf", overwrite=True, verbose="ERROR")
    return path


@pytest.fixture(scope="session")
def edf_path(tmp_path_factory):
    return write_edf(make_raw(), tmp_path_factory.mktemp("eeg") / "synthetic.edf")
