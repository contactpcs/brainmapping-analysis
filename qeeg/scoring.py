"""Steps 8-9: z-scores against a healthy-adult reference and brain-map values.

reference_stats format:
    {measure_name: {"n": int, "mean": float, "sd": float}, ...,
     "alpha_rel": {channel: {"n": ..., "mean": ..., "sd": ...}, ...},
     "theta_rel": {channel: {...}, ...}}
"""

import math

from . import config
from .features import relative_power

_MAP_KEYS = {"relative_alpha": ("alpha", "alpha_rel"), "relative_theta": ("theta", "theta_rel")}


def classify(z):
    if abs(z) < config.TYPICAL_Z:
        return "typical"
    if abs(z) <= config.CLEAR_Z:
        return "mildly_different"
    return "clearly_different"


def _z_score(value, stats, label):
    sd = float(stats["sd"])
    if not (math.isfinite(sd) and sd > 0):
        raise ValueError(f"Reference SD for {label} must be a positive number.")
    return (value - float(stats["mean"])) / sd


def _map_values(psd, freqs, ch_names, reference_stats):
    """Per-channel z-scores, or None if the per-channel reference is incomplete."""
    result = {}
    for out_key, (band, ref_key) in _MAP_KEYS.items():
        reference = reference_stats.get(ref_key) or {}
        if any(reference.get(ch, {}).get("n", 0) < config.MIN_REFERENCE_N for ch in ch_names):
            return None
        values = relative_power(psd, freqs, band)
        result[out_key] = {
            ch: round(_z_score(float(v), reference[ch], f"{ref_key}/{ch}"), config.DECIMALS)
            for ch, v in zip(ch_names, values)
        }
    return result


def score(measures, psd, freqs, ch_names, reference_stats=None):
    """Return the reference_status, z_scores, bands and map_values fields."""
    reference_stats = reference_stats or {}
    n = min(reference_stats.get(name, {}).get("n", 0) for name in config.MEASURES)
    if n < config.MIN_REFERENCE_N:
        return {
            "reference_status": "Reference being built",
            "z_scores": None,
            "bands": None,
            "map_values": None,
        }
    z = {name: _z_score(measures[name], reference_stats[name], name) for name in config.MEASURES}
    return {
        "reference_status": f"Provisional reference, n={n}",
        "z_scores": {name: round(value, config.DECIMALS) for name, value in z.items()},
        "bands": {name: classify(value) for name, value in z.items()},
        "map_values": _map_values(psd, freqs, ch_names, reference_stats),
    }
