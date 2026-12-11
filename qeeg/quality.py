"""Step 5 (with epoch rejection from step 4): quality score, pass/fail gate and warnings."""

from . import config
from .preprocess import make_epochs


class QualityError(Exception):
    """Recording cannot be analysed; the message is shown to the technician."""

    def __init__(self, reason, bad_channels=(), quality_pct=None, clean_seconds=None):
        super().__init__(reason)
        self.bad_channels = list(bad_channels)
        self.quality_pct = quality_pct
        self.clean_seconds = clean_seconds


def gate_epochs(raw_clean, bad_channels, log):
    """Return (clean epochs, quality_pct, clean_seconds) or raise QualityError."""
    epochs = make_epochs(raw_clean)
    total = len(epochs)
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
        raise QualityError(" ".join(reasons), bad_channels, quality_pct, clean_seconds)
    return epochs, quality_pct, clean_seconds


def affected_measures(channels):
    """Measures computed directly from any of these channels, in MEASURES order."""
    sites = {
        "frontal_alpha_asymmetry": config.ASYMMETRY_PAIR,
        "theta_alpha_ratio": config.FRONTAL,
        "posterior_relative_alpha": config.POSTERIOR,
        "frontal_relative_beta": config.FRONTAL,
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
