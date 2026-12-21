"""Step 1: load EDF/BDF/NEDF/DSI-7 CSV, sanitise channel names, check duration and bad channels.

Note: Prefer raw EDF exports (e.g., ``*_raw.edf``) over pre-filtered files
(``*_filtered.edf``) because this pipeline already applies a notch filter and
1-40 Hz FIR bandpass filter; pre-filtered files will be double-filtered.
"""

import csv
import math
import re
from pathlib import Path

import mne
import numpy as np

from . import config
from .errors import (
    CorruptHeaderError,
    InsufficientDurationError,
    MontageError,
    PoorSignalQualityError,
    UnsupportedFormatError,
)
from .preprocess import eog_pair_optional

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
_NEDF_HEADER_LEN = 10240
_HP_RE = re.compile(r"HP\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:Hz)?", re.IGNORECASE)
_LP_RE = re.compile(r"LP\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:Hz)?", re.IGNORECASE)
_FLOAT_RE = re.compile(r"[-+]?[0-9]+(?:\.[0-9]+)?")
_TIME_COL_NAMES = {"time", "timestamp", "time_(s)", "time(s)", "time_s"}
_CSV_IGNORE_COLS = {
    "time",
    "timestamp",
    "time_(s)",
    "time(s)",
    "time_s",
    "trigger",
    "triggers",
    "event",
    "events",
    "status",
    "comment",
    "comments",
    "marker",
    "markers",
    "sample",
    "index",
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


def _default_metadata(path: Path, fmt: str, sfreq: float) -> dict:
    return {
        "filename": path.name,
        "format": fmt,
        "sample_rate_hz": float(sfreq),
        "original_filter_settings": None,
        "highpass_hz": None,
        "lowpass_hz": None,
        "metadata_mains_hz": None,
        "reference_location": None,
        "units": "V",
        "trimmed_startup_s": 0.0,
        "warnings": [],
    }


def _parse_filter_settings(text: str | None) -> tuple[float | None, float | None]:
    if not text:
        return None, None
    hp_match = _HP_RE.search(text)
    lp_match = _LP_RE.search(text)
    hp = float(hp_match.group(1)) if hp_match else None
    lp = float(lp_match.group(1)) if lp_match else None
    return hp, lp


def _check_nedf_header(path: Path) -> None:
    size = path.stat().st_size
    if size < _NEDF_HEADER_LEN:
        raise CorruptHeaderError(
            f"NEDF file is too small ({size} bytes; expected at least {_NEDF_HEADER_LEN}-byte XML header).",
            details={"file_size_bytes": size, "expected_min_bytes": _NEDF_HEADER_LEN},
        )
    with path.open("rb") as fid:
        header = fid.read(_NEDF_HEADER_LEN)
    if not any(header):
        raise CorruptHeaderError(
            "NEDF 10 KB XML header is completely zeroed out.",
            details={"file_size_bytes": size, "nonzero_header_bytes": 0},
        )
    null_pos = header.find(b"\x00")
    if null_pos <= 0:
        raise CorruptHeaderError(
            "NEDF XML header is missing its null terminator or is empty.",
            details={"file_size_bytes": size},
        )
    xml_text = header[:null_pos].decode("utf-8", errors="ignore").strip()
    if not xml_text.startswith("<") or ">" not in xml_text:
        raise CorruptHeaderError(
            "NEDF header does not contain a valid XML document.",
            details={"file_size_bytes": size},
        )


def _normalize_meta_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", key.strip().lower()).strip("_")


def _parse_dsi7_csv(path: Path) -> tuple[mne.io.RawArray, dict]:
    """Dynamically parse a DSI-7 CSV export (any metadata header length) into Volts RawArray."""
    try:
        raw_text = path.read_text(encoding="utf-8-sig", errors="strict")
    except (OSError, UnicodeDecodeError) as exc:
        raise CorruptHeaderError(f"Could not read CSV text ({type(exc).__name__}).") from exc

    lines = raw_text.splitlines()
    if not lines:
        raise CorruptHeaderError("CSV file is empty.")

    header_idx = None
    meta_kv: dict[str, str] = {}

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        clean_line = stripped.lstrip("#").strip()

        # Check if this line is the column header row (contains a time column + >=1 EEG-like column).
        if not stripped.startswith("#"):
            parts = [p.strip() for p in next(csv.reader([stripped]))]
            lower_parts = [p.lower().replace(" ", "_") for p in parts]
            has_time = any(p in _TIME_COL_NAMES for p in lower_parts)
            eeg_hits = sum(1 for p in parts if sanitize_name(p) is not None)
            if has_time and len(parts) >= 2 and eeg_hits >= 1:
                header_idx = idx
                break
            if len(parts) >= 3 and eeg_hits >= 2:
                header_idx = idx
                break

        # Otherwise parse metadata key/value pairs from `# key, value`, `key, value`, `key: value`, or `key=value`.
        if "=" in clean_line and "," not in clean_line.split("=", 1)[0]:
            k, v = clean_line.split("=", 1)
            meta_kv[_normalize_meta_key(k)] = v.strip()
        elif "," in clean_line:
            cells = [c.strip() for c in next(csv.reader([clean_line]))]
            if len(cells) >= 2 and cells[0]:
                meta_kv[_normalize_meta_key(cells[0])] = ", ".join(c for c in cells[1:] if c != "")
        elif ":" in clean_line:
            k, v = clean_line.split(":", 1)
            meta_kv[_normalize_meta_key(k)] = v.strip()

    if header_idx is None:
        raise CorruptHeaderError(
            "Could not locate CSV data header row with Time and EEG channel columns.",
            details={"lines_scanned": len(lines)},
        )

    col_names = [c.strip() for c in next(csv.reader([lines[header_idx]]))]
    time_col = None
    eeg_indices = []
    eeg_names = []
    for i, col in enumerate(col_names):
        low = col.lower().replace(" ", "_")
        if time_col is None and low in _TIME_COL_NAMES:
            time_col = i
            continue
        if low in _CSV_IGNORE_COLS:
            continue
        if not col:
            continue
        eeg_indices.append(i)
        eeg_names.append(col)

    if not eeg_indices:
        raise MontageError(
            "No recognizable EEG channel columns found in CSV header.",
            details={"columns_found": col_names},
        )

    times = []
    rows = []
    for line in lines[header_idx + 1 :]:
        if not line.strip() or line.strip().startswith("#"):
            continue
        cells = next(csv.reader([line]))
        if len(cells) <= max(eeg_indices):
            continue
        try:
            vals = [float(cells[i]) for i in eeg_indices]
        except ValueError:
            continue
        if time_col is not None and time_col < len(cells):
            try:
                times.append(float(cells[time_col]))
            except ValueError:
                pass
        rows.append(vals)

    if not rows:
        raise CorruptHeaderError("CSV file contains no numeric EEG sample rows.")

    data = np.asarray(rows, dtype=np.float64).T  # (n_ch, n_samples)

    # Extract metadata fields dynamically.
    sfreq = None
    for k in ("sample_frequency_hz", "sampling_frequency_hz", "sample_frequency", "sampling_rate", "sample_rate", "sfreq"):
        if k in meta_kv:
            m = _FLOAT_RE.search(meta_kv[k])
            if m:
                sfreq = float(m.group(0))
                break
    if sfreq is None and len(times) >= 2:
        diffs = np.diff(np.asarray(times, dtype=np.float64))
        diffs = diffs[diffs > 0]
        if diffs.size > 0:
            dt = float(np.median(diffs))
            if dt > 0:
                sfreq = round(1.0 / dt, 4)
    if sfreq is None or not (math.isfinite(sfreq) and sfreq > 0):
        raise CorruptHeaderError(
            "Could not determine a valid sampling frequency from CSV metadata or timestamps.",
            details={"metadata_keys": sorted(meta_kv)},
        )

    metadata_mains_hz = None
    for k in ("mains_frequency_hz", "mains_frequency", "line_frequency_hz", "line_frequency", "notch_hz"):
        if k in meta_kv:
            m = _FLOAT_RE.search(meta_kv[k])
            if m:
                metadata_mains_hz = float(m.group(0))
                break

    filter_text = None
    for k in ("eeg_filter_settings", "filter_settings", "filters", "eeg_filters"):
        if k in meta_kv:
            filter_text = meta_kv[k]
            break
    hp_hz, lp_hz = _parse_filter_settings(filter_text)

    reference_location = None
    for k in ("reference_location", "reference", "ref"):
        if k in meta_kv:
            reference_location = meta_kv[k]
            break

    units_raw = meta_kv.get("units", meta_kv.get("unit", "")).strip().lower()
    warnings_list = []
    if units_raw in ("v", "volt", "volts"):
        scale = 1.0
        units_label = "V"
    elif units_raw in ("mv", "millivolt", "millivolts"):
        scale = 1e-3
        units_label = "mV"
    elif units_raw in ("uv", "µv", "μv", "microvolt", "microvolts"):
        scale = 1e-6
        units_label = "µV"
    else:
        # DSI-7 CSV exports store EEG channels in microvolts by default.
        scale = 1e-6
        units_label = "µV"

    data_volts = data * scale
    info = mne.create_info(ch_names=eeg_names, sfreq=sfreq, ch_types=["eeg"] * len(eeg_names))
    raw = mne.io.RawArray(data_volts, info, verbose="ERROR")

    meta = _default_metadata(path, "dsi7_csv", sfreq)
    meta.update(
        {
            "original_filter_settings": filter_text,
            "highpass_hz": hp_hz,
            "lowpass_hz": lp_hz,
            "metadata_mains_hz": metadata_mains_hz,
            "reference_location": reference_location,
            "units": units_label,
            "header_rows_skipped": header_idx,
            "warnings": warnings_list,
        }
    )

    if hp_hz is not None and hp_hz > 0:
        duration_s = float(raw.times[-1])
        trim_s = float(config.STARTUP_TRIM_HP_SEC)
        if duration_s > trim_s + config.EPOCH_S:
            raw.crop(tmin=trim_s)
            meta["trimmed_startup_s"] = trim_s
            warnings_list.append(
                f"Trimmed {trim_s:.1f} s startup transient due to pre-applied online high-pass filter (HP:{hp_hz}Hz)."
            )

    if lp_hz is not None and lp_hz < config.LOW_PASS_WARNING_HZ:
        warnings_list.append(
            f"Pre-applied low-pass filter detected (LP:{lp_hz}Hz): the {lp_hz:.0f}–40 Hz range is already attenuated."
        )

    return raw, meta


def load_recording(path) -> tuple[mne.io.BaseRaw, dict]:
    """Unified multi-format loader returning (raw in Volts, normalized metadata dict)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in config.SUPPORTED_FORMATS:
        allowed = ", ".join(config.SUPPORTED_FORMATS)
        raise UnsupportedFormatError(
            f"Unsupported file type {ext or '(none)'!r}. Only {allowed} are accepted.",
            details={"filename": path.name, "extension": ext, "supported_formats": list(config.SUPPORTED_FORMATS)},
        )

    if ext == ".csv":
        return _parse_dsi7_csv(path)

    if ext == ".nedf":
        _check_nedf_header(path)

    reader = _READERS[ext]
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
        raise CorruptHeaderError(
            f"Could not read the {ext} file ({type(exc).__name__}).",
            details={"filename": path.name, "exception_type": type(exc).__name__},
        ) from exc

    meta = _default_metadata(path, ext.lstrip("."), float(raw.info["sfreq"]))
    if getattr(raw.info, "get", None):
        hp = raw.info.get("highpass")
        lp = raw.info.get("lowpass")
        if hp is not None or lp is not None:
            meta["highpass_hz"] = float(hp) if hp is not None else None
            meta["lowpass_hz"] = float(lp) if lp is not None else None
            if lp is not None and 0 < float(lp) < config.LOW_PASS_WARNING_HZ:
                meta["warnings"].append(
                    f"Pre-applied low-pass filter detected (LP:{float(lp)}Hz): the {float(lp):.0f}–40 Hz range is already attenuated."
                )
        line_freq = raw.info.get("line_freq")
        if line_freq is not None:
            meta["metadata_mains_hz"] = float(line_freq)
    if path.name.lower().endswith("_filtered.edf"):
        meta["warnings"].append(
            "Input ends with '_filtered.edf'; prefer '*_raw.edf' to avoid double-filtering."
        )
    return raw, meta


def _read_raw_file(path):
    raw, _ = load_recording(path)
    return raw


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
        raise MontageError(
            "No EEG channels found in recording after filtering out non-scalp channels.",
            details={"original_channels": list(raw.ch_names)},
        )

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
    """Load an EDF/BDF/NEDF/CSV recording and sanitize channels/montage before filtering or PSD.

    Prefer ``*_raw.edf`` inputs over pre-filtered ``*_filtered.edf`` files to
    avoid double-filtering. Reads sampling rate dynamically from ``raw.info["sfreq"]``.
    """
    raw, _ = load_recording(path)
    return sanitize_raw(raw)


def validate_settings(
    montage_mode,
    min_duration_sec,
    condition="EC",
    visit="baseline",
    notch_mode=config.DEFAULT_NOTCH_MODE,
    artifact_repair=config.DEFAULT_ARTIFACT_REPAIR,
):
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
    if notch_mode not in config.VALID_NOTCH_MODES:
        raise ValueError(
            f"notch_mode must be one of {config.VALID_NOTCH_MODES}, got {notch_mode!r}."
        )
    if artifact_repair not in config.VALID_ARTIFACT_REPAIR_METHODS:
        raise ValueError(
            f"artifact_repair must be one of {config.VALID_ARTIFACT_REPAIR_METHODS}, got {artifact_repair!r}."
        )


def select_channels(
    raw,
    montage_mode=config.DEFAULT_MONTAGE_MODE,
    allow_partial_montage=None,
):
    """Validate and select canonical channels (in place) before CAR/PSD.

    When ``allow_partial_montage`` is False (default), requires all 19 canonical
    channels of ``montage_mode`` and raises MontageError listing detected and
    missing channels otherwise.
    """
    if allow_partial_montage is None:
        allow_partial_montage = config.ALLOW_PARTIAL_MONTAGE

    required = config.MONTAGE_CHANNELS[montage_mode]
    exact_required = {name.upper(): name for name in required}
    found = {}
    legacy_candidates = []
    for original in raw.ch_names:
        stripped = _strip_affixes(original)
        if _is_non_scalp(original, stripped):
            continue
        upper = stripped.upper()
        if upper in exact_required:
            label = exact_required[upper]
            if label in found:
                raise MontageError(f"Two channels both map to {label}.")
            found[label] = original
        else:
            label = _CANONICAL.get(upper)
            if label in required:
                legacy_candidates.append((label, original))

    exact_found = set(found)
    for label, original in legacy_candidates:
        if label in exact_found:
            continue
        if label in found:
            raise MontageError(f"Two channels both map to {label}.")
        found[label] = original

    detected = [name for name in required if name in found]
    missing = [name for name in required if name not in found]
    if missing and not (montage_mode == "standard_1020" and allow_partial_montage and detected):
        detected_text = ", ".join(detected) if detected else "none"
        raise MontageError(
            f"Missing required channels: {', '.join(missing)}. "
            f"This pipeline requires a standard 19-channel 10-20 EDF "
            f"(detected {len(detected)}/19: {detected_text}).",
            details={"detected_channels": detected, "missing_channels": missing},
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
    if count < 1:
        return []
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
    return_metadata=False,
):
    """Return (raw, bad channel list) or (raw, bad, metadata) when return_metadata=True."""
    validate_settings(montage_mode, min_duration_sec)
    path = Path(path)

    raw_orig, meta = load_recording(path)
    for w in meta.get("warnings", []):
        log.append(f"Note: {w}")

    n_loaded, sfreq = len(raw_orig.ch_names), float(raw_orig.info["sfreq"])
    duration = float(raw_orig.times[-1])

    raw = sanitize_raw(raw_orig)
    select_channels(raw, montage_mode, allow_partial_montage=allow_partial_montage)
    log.append(
        f"Loaded {n_loaded} channels at {sfreq} Hz; "
        f"retained {len(raw.ch_names)} {montage_mode} channels."
    )
    if duration < min_duration_sec or duration < config.EPOCH_S:
        raise InsufficientDurationError(
            f"Recording is {duration:.1f} s long; at least {min_duration_sec:.0f} s is required.",
            details={"duration_s": round(duration, 2), "min_duration_sec": float(min_duration_sec)},
        )
    log.append(f"Duration {duration:.1f} s.")

    bad = detect_bad_channels(raw)
    if len(bad) > config.MAX_BAD_CHANNELS:
        raise PoorSignalQualityError(
            f"{len(bad)} bad channels ({', '.join(bad)}); "
            f"at most {config.MAX_BAD_CHANNELS} are allowed.",
            bad_channels=bad,
            details={"bad_channel_names": bad, "max_bad_channels": config.MAX_BAD_CHANNELS},
        )
    interpolated = []
    if bad:
        if len(raw.ch_names) - len(bad) >= 4:
            raw.info["bads"] = list(bad)
            raw.interpolate_bads(reset_bads=True)
            interpolated = list(bad)
            log.append(f"Interpolated bad channels: {', '.join(bad)}.")
        else:
            log.append(f"Skipped interpolation on sparse partial montage; bad channels: {', '.join(bad)}.")
    else:
        log.append("No bad channels detected.")
    meta["interpolated_channels"] = interpolated
    if return_metadata:
        return raw, bad, meta
    return raw, bad
