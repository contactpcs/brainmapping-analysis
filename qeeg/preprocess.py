"""Steps 2-4: standardise, remove eye blinks with ICA, cut into epochs."""

import warnings

import mne
import numpy as np
from mne.preprocessing import ICA

from . import config


def standardise(raw, log):
    """Resample, notch, band-pass and average-reference (in place)."""
    raw.resample(config.SFREQ)
    raw.notch_filter(freqs=config.NOTCH_HZ, method="fir", fir_design="firwin")
    raw.filter(l_freq=config.L_FREQ, h_freq=config.H_FREQ, method="fir", fir_design="firwin")
    if len(raw.ch_names) >= config.PARTIAL_CAR_MIN_CHANNELS:
        raw.set_eeg_reference("average", projection=False)
        log.append(
            f"Resampled to {config.SFREQ} Hz; {config.NOTCH_HZ} Hz notch; "
            f"{config.L_FREQ}-{config.H_FREQ} Hz band-pass; average reference."
        )
    else:
        log.append(
            f"Resampled to {config.SFREQ} Hz; {config.NOTCH_HZ} Hz notch; "
            f"{config.L_FREQ}-{config.H_FREQ} Hz band-pass; skipped average reference "
            f"({len(raw.ch_names)} < {config.PARTIAL_CAR_MIN_CHANNELS} EEG channels)."
        )
    return raw


def eog_pair_optional(ch_names):
    """Return the frontal pair used as blink proxy (Fp1/Fp2, else AF3/AF4), or None."""
    for pair in config.EOG_CHANNEL_PAIRS:
        if set(pair) <= set(ch_names):
            return list(pair)
    return None


def eog_pair(ch_names):
    """The frontal pair used as the blink proxy: Fp1/Fp2, else AF3/AF4."""
    pair = eog_pair_optional(ch_names)
    if pair is None:
        raise ValueError("No frontal channel pair available for blink detection.")
    return pair


def is_blink_topography(weights, ch_names):
    """True if the frontal pair shares a sign and outweighs the back of the head."""
    index = {name: i for i, name in enumerate(ch_names)}
    frontal_pair = eog_pair_optional(ch_names)
    posterior_present = [c for c in config.POSTERIOR_GUARD_CHANNELS if c in index]
    if not frontal_pair or not posterior_present:
        return False
    frontal = weights[[index[c] for c in frontal_pair]]
    posterior = weights[[index[c] for c in posterior_present]]
    same_sign = np.sign(frontal[0]) == np.sign(frontal[1])
    return bool(same_sign and np.abs(frontal).mean() > np.abs(posterior).mean())


def remove_blinks(raw, log):
    """Return a copy of raw with verified blink components removed."""
    proxy = eog_pair_optional(raw.ch_names)
    posterior_present = [c for c in config.POSTERIOR_GUARD_CHANNELS if c in raw.ch_names]
    if not proxy or not posterior_present or len(raw.ch_names) < 2:
        log.append("Skipped ICA blink removal (required frontal/posterior proxy channels absent).")
        return raw.copy()

    n_comp = min(config.ICA_COMPONENTS, len(raw.ch_names))
    ica = ICA(
        n_components=n_comp,
        method="fastica",
        random_state=config.RANDOM_STATE,
        max_iter=config.ICA_MAX_ITER,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ica.fit(raw)
    if any("did not converge" in str(w.message) for w in caught):
        log.append("Warning: ICA did not converge within the iteration limit.")

    candidates, _ = ica.find_bads_eog(raw, ch_name=proxy, threshold=config.EOG_THRESHOLD)
    components = ica.get_components()
    ica.exclude = [
        int(i) for i in sorted(candidates) if is_blink_topography(components[:, i], ica.ch_names)
    ]
    log.append(
        f"ICA ({'/'.join(proxy)} proxy): {len(candidates)} blink candidate(s), {len(ica.exclude)} removed "
        f"after topography check."
    )
    return ica.apply(raw.copy())


def make_epochs(raw):
    """Non-overlapping fixed-length epochs (before amplitude rejection)."""
    return mne.make_fixed_length_epochs(raw, duration=config.EPOCH_S, overlap=0.0, preload=True)
