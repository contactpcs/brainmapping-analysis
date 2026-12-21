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
    """The 5 measures at full precision (returns None for measures missing required channels)."""
    index = {name: i for i, name in enumerate(ch_names)}
    alpha = band_power(psd, freqs, config.BANDS["alpha"])
    theta = band_power(psd, freqs, config.BANDS["theta"])

    results = {}

    if all(c in index for c in config.ASYMMETRY_PAIR):
        left, right = (index[c] for c in config.ASYMMETRY_PAIR)
        results["frontal_alpha_asymmetry"] = float(np.log(alpha[right]) - np.log(alpha[left]))
    else:
        results["frontal_alpha_asymmetry"] = None

    if all(c in index for c in config.FRONTAL):
        frontal = [index[c] for c in config.FRONTAL]
        results["theta_alpha_ratio"] = float(theta[frontal].mean() / alpha[frontal].mean())
        results["beta_power"] = float(relative_power(psd, freqs, "beta")[frontal].mean())
    else:
        results["theta_alpha_ratio"] = None
        results["beta_power"] = None

    if all(c in index for c in config.POSTERIOR):
        posterior = [index[c] for c in config.POSTERIOR]
        paf_mask = (freqs >= config.PAF_BAND[0]) & (freqs <= config.PAF_BAND[1])
        posterior_psd = psd[posterior][:, paf_mask].mean(axis=0)
        results["alpha_power"] = float(relative_power(psd, freqs, "alpha")[posterior].mean())
        results["peak_alpha_frequency"] = float(freqs[paf_mask][np.argmax(posterior_psd)])
    else:
        results["alpha_power"] = None
        results["peak_alpha_frequency"] = None

    return {name: results[name] for name in config.MEASURES}
