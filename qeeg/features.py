"""Steps 6-7: Welch spectrum, band powers and the 5 clinical measures."""

import numpy as np
from scipy.integrate import simpson

from . import config


def welch_psd(epochs):
    """Return (psd of shape (n_channels, n_freqs) averaged over epochs, freqs)."""
    spectrum = epochs.compute_psd(
        method="welch",
        fmin=config.TOTAL_BAND[0],
        fmax=config.H_FREQ,
        n_fft=config.N_FFT,
        n_per_seg=config.N_FFT,
        n_overlap=config.N_OVERLAP,
        window=config.WINDOW,
        n_jobs=1,
    )
    return spectrum.get_data().mean(axis=0), spectrum.freqs


def band_power(psd, freqs, band):
    """Integrate the PSD over an inclusive frequency band, per channel."""
    low, high = band
    mask = (freqs >= low) & (freqs <= high)
    return simpson(psd[:, mask], x=freqs[mask], axis=-1)


def relative_power(psd, freqs, band_name):
    """Band power divided by 1-40 Hz total power, per channel."""
    return band_power(psd, freqs, config.BANDS[band_name]) / band_power(psd, freqs, config.TOTAL_BAND)


def compute_measures(psd, freqs, ch_names):
    """The 5 measures at full precision."""
    index = {name: i for i, name in enumerate(ch_names)}
    frontal = [index[c] for c in config.FRONTAL]
    posterior = [index[c] for c in config.POSTERIOR]
    left, right = (index[c] for c in config.ASYMMETRY_PAIR)

    alpha = band_power(psd, freqs, config.BANDS["alpha"])
    theta = band_power(psd, freqs, config.BANDS["theta"])
    paf_mask = (freqs >= config.PAF_BAND[0]) & (freqs <= config.PAF_BAND[1])
    posterior_psd = psd[posterior][:, paf_mask].mean(axis=0)

    values = (
        np.log(alpha[right]) - np.log(alpha[left]),
        theta[frontal].mean() / alpha[frontal].mean(),
        relative_power(psd, freqs, "alpha")[posterior].mean(),
        relative_power(psd, freqs, "beta")[frontal].mean(),
        freqs[paf_mask][np.argmax(posterior_psd)],
    )
    return {name: float(value) for name, value in zip(config.MEASURES, values)}
