"""Step 1: load EDF/BDF/NEDF, sanitise channel names, check duration and bad channels."""

import re
from pathlib import Path

import mne
import numpy as np

from . import config
from .preprocess import eog_pair
from .quality import QualityError

_PREFIX = re.compile(r"^EEG[ \-_]+", re.IGNORECASE)
_SUFFIX = re.compile(r"-(REF|LE|AVG|M1|M2|A1A2|A1|A2)$", re.IGNORECASE)
_CANONICAL = {
    name.upper(): name for channels in config.MONTAGE_CHANNELS.values() for name in channels
}
_CANONICAL.update({old: new for old, new in config.LEGACY_LABELS.items()})
_READERS = {
    ".edf": mne.io.read_raw_edf,
    ".bdf": mne.io.read_raw_bdf,
    ".nedf": mne.io.read_raw_nedf,
}


def sanitize_name(name):
    """Return the canonical 10-20 label, or None for non-EEG/auxiliary channels."""
    stripped = _SUFFIX.sub("", _PREFIX.sub("", name.strip())).strip()
    return _CANONICAL.get(stripped.upper())


def validate_settings(montage_mode, min_duration_sec, condition="EC", visit="baseline"):
    if montage_mode not in config.MONTAGE_CHANNELS:
        raise ValueError(
            f"montage_mode must be one of {sorted(config.MONTAGE_CHANNELS)}, got {montage_mode!r}."
        )
    if not min_duration_sec >= config.MIN_DURATION_FLOOR_SEC:  # also rejects NaN
        raise ValueError(
            f"min_duration_sec must be at least {config.MIN_DURATION_FLOOR_SEC}, got {min_duration_sec}."
        )
    if condition not in config.VALID_CONDITIONS:
        raise ValueError(
            f"condition must be one of {config.VALID_CONDITIONS}, got {condition!r}."
        )
    if visit not in config.VALID_VISITS:
        raise ValueError(
            f"visit must be one of {config.VALID_VISITS}, got {visit!r}."
        )


def select_channels(raw, montage_mode=config.DEFAULT_MONTAGE_MODE):
    """Keep only the 19 channels of the montage mode, renamed and in a fixed order (in place).

    Everything else (EXT, X, Y, Z, ECG, A1, A2 ...) is dropped before the montage
    is set, so channels without a scalp position never reach the CAR.
    """
    required = config.MONTAGE_CHANNELS[montage_mode]
    found = {}
    for original in raw.ch_names:
        label = sanitize_name(original)
        if label not in required:
            continue
        if label in found:
            raise QualityError(f"Two channels both map to {label}.")
        found[label] = original

    missing = [name for name in required if name not in found]
    if missing:
        raise QualityError(f"Missing required channels: {', '.join(missing)}.")

    raw.pick([found[name] for name in required])
    raw.rename_channels({found[name]: name for name in required})
    raw.set_channel_types({name: "eeg" for name in required}, on_unit_change="ignore")
    raw.set_montage("colin27_1020", match_case=False)
    return raw


def detect_bad_channels(raw):
    """Flag dead, chronically noisy, spiking or popping channels (raw is not modified)."""
    check = raw.copy().filter(config.CHECK_L_FREQ, config.CHECK_H_FREQ, verbose=False)
    data = check.get_data()
    size = int(round(config.CHECK_WINDOW_S * raw.info["sfreq"]))
    count = data.shape[1] // size
    windows = data[:, : count * size].reshape(len(data), count, size)
    ptp = np.ptp(windows, axis=2)

    flat = (data.std(axis=1) < config.FLAT_STD_V) | (
        (ptp < config.FLAT_PTP_V).mean(axis=1) > config.MAX_FLAT_FRACTION
    )
    noisy = (np.median(windows.std(axis=2), axis=1) > config.NOISY_STD_V) | (
        (ptp > config.NOISY_PTP_V).mean(axis=1) > config.MAX_NOISY_FRACTION
    )
    spiky = (ptp > config.SPIKE_PTP_V).mean(axis=1) > config.MAX_SPIKE_FRACTION
    cap_median_ptp = float(np.median(ptp))
    pop_limit = max(config.POP_MIN_PTP_V, config.POP_CAP_MULTIPLE * cap_median_ptp)
    popping = (ptp > pop_limit).mean(axis=1) > config.MAX_POP_FRACTION
    # Blinks look like intermittent pops, so the blink proxy pair skips this one rule.
    popping &= ~np.isin(raw.ch_names, eog_pair(raw.ch_names))
    flagged = flat | noisy | spiky | popping
    return [name for name, is_bad in zip(raw.ch_names, flagged) if is_bad]


def load_and_validate(
    path,
    log,
    montage_mode=config.DEFAULT_MONTAGE_MODE,
    min_duration_sec=config.DEFAULT_MIN_DURATION_SEC,
):
    """Return (raw with 19 channels, bad channel list). Bad channels are interpolated."""
    validate_settings(montage_mode, min_duration_sec)
    path = Path(path)
    reader = _READERS.get(path.suffix.lower())
    if reader is None:
        raise QualityError("Unsupported file type: only .edf, .bdf, and .nedf are accepted.")
    try:
        raw = reader(path, preload=True)
    except (
        ValueError,
        RuntimeError,
        IndexError,
        KeyError,
        NotImplementedError,
        ArithmeticError,
        AssertionError,
        UnicodeDecodeError,
        SyntaxError,
        OSError,
    ) as exc:
        raise QualityError(f"Could not read the file ({type(exc).__name__}).") from exc

    n_loaded, sfreq = len(raw.ch_names), float(raw.info["sfreq"])
    duration = float(raw.times[-1])
    select_channels(raw, montage_mode)
    log.append(
        f"Loaded {n_loaded} channels at {sfreq} Hz; "
        f"retained {len(raw.ch_names)} {montage_mode} channels."
    )
    if duration < min_duration_sec:
        raise QualityError(
            f"Recording is {duration:.1f} s long; at least {min_duration_sec:.0f} s is required."
        )
    log.append(f"Duration {duration:.1f} s.")

    bad = detect_bad_channels(raw)
    if len(bad) > config.MAX_BAD_CHANNELS:
        raise QualityError(
            f"{len(bad)} bad channels ({', '.join(bad)}); "
            f"at most {config.MAX_BAD_CHANNELS} are allowed.",
            bad_channels=bad,
        )
    if bad:
        raw.info["bads"] = list(bad)
        raw.interpolate_bads(reset_bads=True)
        log.append(f"Interpolated bad channels: {', '.join(bad)}.")
    else:
        log.append("No bad channels detected.")
    return raw, bad
