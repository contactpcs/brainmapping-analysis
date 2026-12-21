"""Step 5 (with epoch rejection from step 4): quality score, QC metrics, pass/fail gate and warnings."""

import numpy as np

from . import config
from .errors import PipelineError, PoorSignalQualityError
from .preprocess import apply_autoreject, make_epochs

# Backwards-compatible alias matching all typed pipeline errors (MontageError, PoorSignalQualityError, etc.)
QualityError = PipelineError


def count_clean_epochs_ptp(raw) -> tuple[int, int]:
    """Return (clean_count, total_count) for 2 s non-overlapping epochs using REJECT_PTP_V."""
    epochs = make_epochs(raw)
    total = len(epochs)
    if total == 0:
        return 0, 0
    data = epochs.get_data()
    ptp = np.ptp(data, axis=2)  # (n_epochs, n_ch)
    clean_mask = (ptp <= config.REJECT_PTP_V).all(axis=1)
    return int(clean_mask.sum()), total


def build_qc_report(
    raw_clean,
    *,
    expected_channels,
    interpolated_channels=(),
    bad_channels=(),
    car_applied=True,
    car_skip_reason=None,
    clean_epochs_before_repair=None,
    clean_epochs_after_repair=None,
):
    """Build explicit per-channel and global QC dictionaries (display values in µV)."""
    epochs = make_epochs(raw_clean)
    total_epochs = len(epochs)
    data = epochs.get_data() if total_epochs > 0 else np.empty((0, len(raw_clean.ch_names), 0))
    ch_names = list(raw_clean.ch_names)
    interp_set = set(interpolated_channels)
    bad_set = set(bad_channels)

    per_channel = []
    present_set = set(ch_names)
    simultaneous_clean_mask = np.ones(total_epochs, dtype=bool) if total_epochs > 0 else np.array([], dtype=bool)

    for idx, ch in enumerate(ch_names):
        if total_epochs > 0:
            ch_data = data[:, idx, :]
            ptp = np.ptp(ch_data, axis=1)
            ch_clean_mask = ptp <= config.REJECT_PTP_V
            simultaneous_clean_mask &= ch_clean_mask
            clean_ep = int(ch_clean_mask.sum())
            bad_pct = round((1.0 - clean_ep / total_epochs) * 100.0, 2)
            std_uv = round(float(np.std(ch_data) * 1e6), 4)
            max_abs_uv = round(float(np.max(np.abs(ch_data)) * 1e6), 4)
            flatline_flag = bool(float(np.std(ch_data)) < config.FLAT_STD_V)
        else:
            clean_ep = 0
            bad_pct = 0.0
            std_uv = 0.0
            max_abs_uv = 0.0
            flatline_flag = True

        if flatline_flag:
            status = "flatline"
        elif ch in interp_set:
            status = "interpolated"
        elif ch in bad_set or bad_pct > 50.0:
            status = "bad_high_noise"
        else:
            status = "clean"

        per_channel.append(
            {
                "channel": ch,
                "status": status,
                "bad_segment_pct": bad_pct,
                "clean_epochs": clean_ep,
                "total_epochs": total_epochs,
                "std_uv": std_uv,
                "max_abs_uv": max_abs_uv,
                "flatline_flag": flatline_flag,
            }
        )

    omitted = [ch for ch in expected_channels if ch not in present_set]
    for ch in omitted:
        per_channel.append(
            {
                "channel": ch,
                "status": "omitted",
                "bad_segment_pct": None,
                "clean_epochs": 0,
                "total_epochs": total_epochs,
                "std_uv": None,
                "max_abs_uv": None,
                "flatline_flag": False,
            }
        )

    simultaneous_clean = int(simultaneous_clean_mask.sum()) if total_epochs > 0 else 0
    clean_pct = round((simultaneous_clean / total_epochs) * 100.0, 2) if total_epochs > 0 else 0.0
    after_val = clean_epochs_after_repair if clean_epochs_after_repair is not None else simultaneous_clean
    before_val = clean_epochs_before_repair if clean_epochs_before_repair is not None else after_val

    return {
        "per_channel": per_channel,
        "global": {
            "simultaneous_clean_epochs": simultaneous_clean,
            "total_epochs": total_epochs,
            "clean_epoch_pct": clean_pct,
            "clean_epochs_before_repair": int(before_val),
            "clean_epochs_after_repair": int(after_val),
            "car_applied": bool(car_applied),
            "car_skip_reason": car_skip_reason,
            "interpolated_channels": list(interpolated_channels),
            "omitted_channels": omitted,
        },
    }


def gate_epochs(
    raw_clean,
    bad_channels,
    log,
    *,
    artifact_repair: str = config.DEFAULT_ARTIFACT_REPAIR,
    extra_warnings=None,
    qc=None,
):
    """Return (clean epochs, quality_pct, clean_seconds) or raise PoorSignalQualityError."""
    epochs = make_epochs(raw_clean)
    total = len(epochs)
    if artifact_repair == "autoreject":
        epochs, used_ar, note = apply_autoreject(epochs, log)
        if note and extra_warnings is not None:
            extra_warnings.append(note)
        if not used_ar:
            epochs.drop_bad(reject={"eeg": config.REJECT_PTP_V})
    else:
        epochs.drop_bad(reject={"eeg": config.REJECT_PTP_V})

    clean_seconds = len(epochs) * config.EPOCH_S
    quality_pct = round(len(epochs) / total * 100.0, 2) if total else 0.0
    log.append(f"Kept {len(epochs)} of {total} epochs ({quality_pct}%).")

    reasons = []
    if clean_seconds < config.MIN_CLEAN_S:
        reasons.append(
            f"Only {clean_seconds:.0f} s of clean data; at least {config.MIN_CLEAN_S:.0f} s is required."
        )
    if len(bad_channels) > config.MAX_BAD_CHANNELS:
        reasons.append(f"{len(bad_channels)} bad channels.")
    if reasons:
        raise PoorSignalQualityError(
            " ".join(reasons),
            bad_channels=bad_channels,
            quality_pct=quality_pct,
            clean_seconds=clean_seconds,
            qc=qc,
            details={
                "clean_seconds": clean_seconds,
                "min_clean_seconds": config.MIN_CLEAN_S,
                "epochs_kept": len(epochs),
                "total_epochs": total,
                "bad_channel_names": list(bad_channels),
            },
        )
    return epochs, quality_pct, clean_seconds


def affected_measures(channels):
    """Measures computed directly from any of these channels, in MEASURES order."""
    sites = {
        "frontal_alpha_asymmetry": config.ASYMMETRY_PAIR,
        "theta_alpha_ratio": config.FRONTAL,
        "alpha_power": config.POSTERIOR,
        "beta_power": config.FRONTAL,
        "peak_alpha_frequency": config.POSTERIOR,
    }
    return [name for name in config.MEASURES if set(channels) & set(sites[name])]


def quality_warnings(bad_channels, quality_pct):
    """Non-blocking notes for a recording that passed with borderline quality."""
    notes = []
    if bad_channels:
        affected = ", ".join(affected_measures(bad_channels))
        impact = f"affects {affected}" if affected else "none of the 5 core measures directly"
        notes.append(
            f"Interpolated bad channels: {', '.join(bad_channels)} ({impact}); interpret with caution."
        )
    if quality_pct < config.LOW_RETENTION_PCT:
        notes.append(f"Low epoch retention ({quality_pct}%); interpret measures with caution.")
    return notes
