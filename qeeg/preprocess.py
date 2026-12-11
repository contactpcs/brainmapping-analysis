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
    raw.set_eeg_reference("average", projection=False)
    log.append(
        f"Resampled to {config.SFREQ} Hz; {config.NOTCH_HZ} Hz notch; "
        f"{config.L_FREQ}-{config.H_FREQ} Hz band-pass; average reference."
    )
    return raw


def eog_pair(ch_names):
    """The frontal pair used as the blink proxy: Fp1/Fp2, else AF3/AF4."""
    for pair in config.EOG_CHANNEL_PAIRS:
        if set(pair) <= set(ch_names):
            return list(pair)
    raise ValueError("No frontal channel pair available for blink detection.")


def is_blink_topography(weights, ch_names):
    """True if the frontal pair shares a sign and outweighs the back of the head."""
    index = {name: i for i, name in enumerate(ch_names)}
    frontal = weights[[index[c] for c in eog_pair(ch_names)]]
    posterior = weights[[index[c] for c in config.POSTERIOR_GUARD_CHANNELS]]
    same_sign = np.sign(frontal[0]) == np.sign(frontal[1])
    return bool(same_sign and np.abs(frontal).mean() > np.abs(posterior).mean())


def remove_blinks(raw, log):
    """Return a copy of raw with verified blink components removed."""
    ica = ICA(
        n_components=config.ICA_COMPONENTS,
        method="fastica",
        random_state=config.RANDOM_STATE,
        max_iter=config.ICA_MAX_ITER,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ica.fit(raw)
    if any("did not converge" in str(w.message) for w in caught):
        log.append("Warning: ICA did not converge within the iteration limit.")

    proxy = eog_pair(raw.ch_names)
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
