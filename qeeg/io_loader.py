"""Step 1: load EDF/BDF/NEDF, sanitise channel names, check duration and bad channels.

Note: Prefer raw EDF exports (e.g., ``*_raw.edf``) over pre-filtered files
(``*_filtered.edf``) because this pipeline already applies a 50 Hz notch and
1-40 Hz FIR bandpass filter; pre-filtered files will be double-filtered.
"""

import re
from pathlib import Path

import mne
import numpy as np

from . import config
from .preprocess import eog_pair_optional
from .quality import QualityError

_PREFIX = re.compile(r"^EEG[ \-_]+", re.IGNORECASE)
_SUFFIX = re.compile(r"-(Pz|REF|LE|AVG|M1|M2|A1A2|A1|A2)$", re.IGNORECASE)
_NON_SCALP_SUBSTRINGS = (
    "TRIGGER",
    "EVENT",
    "STATUS",
    "PHOTIC",
    "ECG",
    "EOG",
    "EMG",
    "IBI",
    "ANNOT",
)
_KNOWN_CANONICAL_CASE = {
    name.upper(): name for channels in config.MONTAGE_CHANNELS.values() for name in channels
}
_CANONICAL = dict(_KNOWN_CANONICAL_CASE)
_CANONICAL.update({old: new for old, new in config.LEGACY_LABELS.items()})
_READERS = {
    ".edf": mne.io.read_raw_edf,
    ".bdf": mne.io.read_raw_bdf,
    ".nedf": mne.io.read_raw_nedf,
}


def _strip_affixes(name: str) -> str:
    """Strip leading EEG prefix and trailing reference suffix without legacy mapping."""
    return _SUFFIX.sub("", _PREFIX.sub("", name.strip())).strip()


def _is_non_scalp(raw_name: str, stripped_name: str) -> bool:
    """True if a channel is a non-scalp/auxiliary signal (LE, EVENT, ECG, etc.)."""
    upper_raw = raw_name.upper()
    upper_stripped = stripped_name.upper()
    if any(token in upper_raw for token in _NON_SCALP_SUBSTRINGS):
        return True
    # Check LE on the reference-stripped base so "EEG LE-Pz" / "LE" is flagged while "EEG-FZ-LE" is kept.
    return "LE" in upper_stripped


def sanitize_name(name):
    """Return the canonical 10-20 label, or None for non-EEG/auxiliary channels."""
    stripped = _strip_affixes(name)
    if _is_non_scalp(name, stripped):
        return None
    return _CANONICAL.get(stripped.upper())


def _read_raw_file(path):
    path = Path(path)
    reader = _READERS.get(path.suffix.lower())
    if reader is None:
        raise QualityError("Unsupported file type: only .edf, .bdf, and .nedf are accepted.")
    try:
        return reader(path, preload=True)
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


def sanitize_raw(raw):
    """Re-type non-scalp channels to misc, strip affixes, map legacy 10-20 labels, pick EEG, set montage."""
    ch_types = raw.get_channel_types()
    retype = {}
    eeg_originals = []
    for orig, ch_type in zip(raw.ch_names, ch_types):
        stripped = _strip_affixes(orig)
        if ch_type != "eeg" or _is_non_scalp(orig, stripped):
            if ch_type != "misc":
                retype[orig] = "misc"
        else:
            eeg_originals.append(orig)
    if retype:
        raw.set_channel_types(retype, on_unit_change="ignore")
    if not eeg_originals:
        raise QualityError("No EEG channels found in recording after filtering out non-scalp channels.")

    # Strip affixes and normalize canonical casing while avoiding duplicate channel names.
    stripped_names = {}
    used = set()
    for orig in eeg_originals:
        base = _strip_affixes(orig) or orig
        norm = _KNOWN_CANONICAL_CASE.get(base.upper(), base)
        candidate = norm if norm not in used else orig
        if candidate in used:
            idx = 2
            while f"{norm}_{idx}" in used:
                idx += 1
            candidate = f"{norm}_{idx}"
        stripped_names[orig] = candidate
        used.add(candidate)

    # Map legacy 10-20 temporal names (T3->T7, T4->T8, T5->P7, T6->P8) only if target does not collide.
    legacy_mapped = {}
    for orig in eeg_originals:
        cur = stripped_names[orig]
        mapped = config.LEGACY_LABELS.get(cur.upper())
        if mapped and mapped not in used:
            used.remove(cur)
            used.add(mapped)
            legacy_mapped[orig] = mapped
        else:
            legacy_mapped[orig] = cur

    rename_map = {orig: new for orig, new in legacy_mapped.items() if orig != new}
    if rename_map:
        raw.rename_channels(rename_map)

    raw.pick("eeg")
    raw.set_montage("colin27_1020", match_case=False, on_missing="ignore")
    return raw


def clean_raw_edf(path):
    """Load an EDF/BDF/NEDF recording and sanitize channels/montage before filtering or PSD.

    Prefer ``*_raw.edf`` inputs over pre-filtered ``*_filtered.edf`` files to
    avoid double-filtering. Reads sampling rate dynamically from ``raw.info["sfreq"]``.
    """
    return sanitize_raw(_read_raw_file(path))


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


def select_channels(
    raw,
    montage_mode=config.DEFAULT_MONTAGE_MODE,
    allow_partial_montage=None,
):
    """Validate and select canonical channels (in place) before CAR/PSD.

    When ``allow_partial_montage`` is False (default), requires all 19 canonical
    channels of ``montage_mode`` and raises QualityError listing detected and
    missing channels otherwise.
    """
    if allow_partial_montage is None:
        allow_partial_montage = config.ALLOW_PARTIAL_MONTAGE

    required = config.MONTAGE_CHANNELS[montage_mode]
    exact_required = {name.upper(): name for name in required}
    found = {}
    # First pass: exact canonical matches take priority (prevents T3+T7 collision).
    legacy_candidates = []
    for original in raw.ch_names:
        stripped = _strip_affixes(original)
        if _is_non_scalp(original, stripped):
            continue
        upper = stripped.upper()
        if upper in exact_required:
            label = exact_required[upper]
            if label in found:
                raise QualityError(f"Two channels both map to {label}.")
            found[label] = original
        else:
            label = _CANONICAL.get(upper)
            if label in required:
                legacy_candidates.append((label, original))

    # Second pass: map legacy temporal names only if the canonical target wasn't already present.
    exact_found = set(found)
    for label, original in legacy_candidates:
        if label in exact_found:
            continue
        if label in found:
            raise QualityError(f"Two channels both map to {label}.")
        found[label] = original

    detected = [name for name in required if name in found]
    missing = [name for name in required if name not in found]
    if missing and not (montage_mode == "standard_1020" and allow_partial_montage and detected):
        detected_text = ", ".join(detected) if detected else "none"
        raise QualityError(
            f"Missing required channels: {', '.join(missing)}. "
            f"This pipeline requires a standard 19-channel 10-20 EDF "
            f"(detected {len(detected)}/19: {detected_text})."
        )

    keep = detected if missing else list(required)
    raw.pick([found[name] for name in keep])
    raw.rename_channels({found[name]: name for name in keep})
    raw.set_channel_types({name: "eeg" for name in keep}, on_unit_change="ignore")
    raw.set_montage("colin27_1020", match_case=False, on_missing="ignore")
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
    proxy = eog_pair_optional(raw.ch_names)
    if proxy:
        popping &= ~np.isin(raw.ch_names, proxy)
    flagged = flat | noisy | spiky | popping
    return [name for name, is_bad in zip(raw.ch_names, flagged) if is_bad]


def load_and_validate(
    path,
    log,
    montage_mode=config.DEFAULT_MONTAGE_MODE,
    min_duration_sec=config.DEFAULT_MIN_DURATION_SEC,
    allow_partial_montage=None,
):
    """Return (raw, bad channel list). Bad channels are interpolated when possible."""
    validate_settings(montage_mode, min_duration_sec)
    path = Path(path)
    if path.name.lower().endswith("_filtered.edf"):
        log.append(
            "Note: input ends with '_filtered.edf'; prefer '*_raw.edf' to avoid double-filtering."
        )

    raw_orig = _read_raw_file(path)
    n_loaded, sfreq = len(raw_orig.ch_names), float(raw_orig.info["sfreq"])
    duration = float(raw_orig.times[-1])

    raw = sanitize_raw(raw_orig)
    select_channels(raw, montage_mode, allow_partial_montage=allow_partial_montage)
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
        if len(raw.ch_names) - len(bad) >= 4:
            raw.info["bads"] = list(bad)
            raw.interpolate_bads(reset_bads=True)
            log.append(f"Interpolated bad channels: {', '.join(bad)}.")
        else:
            log.append(f"Skipped interpolation on sparse partial montage; bad channels: {', '.join(bad)}.")
    else:
        log.append("No bad channels detected.")
    return raw, bad
