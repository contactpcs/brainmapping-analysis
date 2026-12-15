"""Synthetic 19-channel EEG with known sinusoids, noise and frontal eye blinks."""

import sys
from pathlib import Path
from xml.sax.saxutils import escape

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
_NEDF_HDRLEN = 10240
_NEDF_CAL = 2.4 / (6.0 * 8388607)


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


def write_bdf(raw, path):
    mne.export.export_raw(path, raw, fmt="bdf", overwrite=True, verbose="ERROR")
    return path


def write_nedf(raw, path):
    """Write a Neuroelectrics .nedf v1.4 file readable by mne.io.read_raw_nedf."""
    ch_names = list(raw.ch_names)
    n_ch = len(ch_names)
    sfreq = int(round(raw.info["sfreq"]))
    n_samples = (raw.n_times // 5) * 5
    data_v = raw.get_data()[:, :n_samples]

    montage_xml = "".join(f"<Channel>{escape(c)}</Channel>" for c in ch_names)
    xml = (
        "<NEDF>"
        "<NEDFversion>1.4</NEDFversion>"
        "<AdditionalChannelStatus>OFF</AdditionalChannelStatus>"
        "<NumberOfChannelsOfAccelerometer>3</NumberOfChannelsOfAccelerometer>"
        "<EEGSettings>"
        f"<TotalNumberOfChannels>{n_ch}</TotalNumberOfChannels>"
        f"<EEGSamplingRate>{sfreq}</EEGSamplingRate>"
        f"<EEGMontage>{montage_xml}</EEGMontage>"
        f"<NumberOfRecordsOfEEG>{n_samples}</NumberOfRecordsOfEEG>"
        "</EEGSettings>"
        "<StepDetails>"
        "<StartDate_firstEEGTimestamp>1700000000000</StartDate_firstEEGTimestamp>"
        "</StepDetails>"
        "</NEDF>"
    ).encode("utf-8")
    if len(xml) >= _NEDF_HDRLEN:
        raise ValueError("NEDF XML header exceeds 10240 bytes.")
    header = xml + b"\x00" * (_NEDF_HDRLEN - len(xml))

    counts = np.clip(np.round(data_v.T / _NEDF_CAL), -(1 << 23), (1 << 23) - 1).astype(np.int32)
    u24 = counts & 0xFFFFFF
    triplets = np.stack([(u24 >> 16) & 0xFF, (u24 >> 8) & 0xFF, u24 & 0xFF], axis=-1).astype(
        np.uint8
    )

    n_blocks = n_samples // 5
    block_dt = np.dtype(
        [
            ("acc", ">u2", (3,)),
            ("data", np.dtype([("eeg", "B", (n_ch, 3)), ("trig", ">i4")]), (5,)),
        ]
    )
    blocks = np.zeros(n_blocks, dtype=block_dt)
    blocks["data"]["eeg"] = triplets.reshape(n_blocks, 5, n_ch, 3)

    path = Path(path)
    with open(path, "wb") as fid:
        fid.write(header)
        blocks.tofile(fid)
    return path


@pytest.fixture(scope="session")
def edf_path(tmp_path_factory):
    return write_edf(make_raw(), tmp_path_factory.mktemp("eeg") / "synthetic.edf")
