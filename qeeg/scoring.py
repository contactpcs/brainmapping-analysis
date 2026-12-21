"""Steps 8-9: z-scores against a healthy-adult reference and 19-channel brain-map values.

Accepted reference_data formats:
1) PRD eeg_reference-style dict:
   {
     "eeg_machine": "...", "version": "...", "built_at": "...", "n": 10,
     "measures": {measure_name: {"mean": float, "sd": float, "n": int}, ...},
     "channels": {ch: {"rel_alpha": {"mean": float, "sd": float, "n": int},
                       "rel_theta": {"mean": float, "sd": float, "n": int}}, ...}
   }
2) Flat dict (per-measure top-level keys plus optional "alpha_rel"/"theta_rel" or "rel_alpha"/"rel_theta").
3) List of eeg_reference table rows (dicts with "measure", "n", "mean", "sd").
"""

import math

from . import config
from .features import relative_power

_MEASURE_ALIASES = {
    "posterior_relative_alpha": "alpha_power",
    "frontal_relative_beta": "beta_power",
}
_CHANNEL_BAND_KEYS = {
    "rel_alpha": ("rel_alpha", "alpha_rel"),
    "rel_theta": ("rel_theta", "theta_rel"),
}


def classify(z):
    """Classify a z-score into typical, mildly different, or clearly different."""
    if abs(z) < config.TYPICAL_Z:
        return "typical"
    if abs(z) <= config.CLEAR_Z:
        return "mildly different"
    return "clearly different"


def _z_score(value, stats, label):
    sd = float(stats["sd"])
    if not (math.isfinite(sd) and sd > 0):
        raise ValueError(f"Reference SD for {label} must be a positive number.")
    return (value - float(stats["mean"])) / sd


def _entry_with_n(entry, default_n):
    if not isinstance(entry, dict):
        return None
    merged = dict(entry)
    merged.setdefault("n", default_n)
    return merged


def _normalize_reference(reference_data):
    """Normalize supported reference shapes into (measure_norms, channel_norms)."""
    measure_norms = {}
    channel_norms = {"rel_alpha": {}, "rel_theta": {}}
    if not reference_data:
        return measure_norms, channel_norms

    if isinstance(reference_data, list):
        for row in reference_data:
            if not isinstance(row, dict) or "measure" not in row:
                continue
            raw_key = str(row["measure"])
            key = _MEASURE_ALIASES.get(raw_key, raw_key)
            if key in config.MEASURES:
                measure_norms[key] = dict(row)
                continue
            for band_key, aliases in _CHANNEL_BAND_KEYS.items():
                for alias in aliases:
                    for sep in (".", ":"):
                        if raw_key.startswith(f"{alias}{sep}"):
                            ch = raw_key.split(sep, 1)[1]
                            channel_norms[band_key][ch] = dict(row)
                        elif raw_key.endswith(f"{sep}{alias}"):
                            ch = raw_key.split(sep, 1)[0]
                            channel_norms[band_key][ch] = dict(row)
        return measure_norms, channel_norms

    if not isinstance(reference_data, dict):
        raise ValueError("reference_data must be a dict, list of rows, or None.")

    default_n = reference_data.get("n", 0)
    measures_src = reference_data.get("measures")
    if isinstance(measures_src, dict):
        for raw_key, stats in measures_src.items():
            key = _MEASURE_ALIASES.get(raw_key, raw_key)
            if key in config.MEASURES:
                entry = _entry_with_n(stats, default_n)
                if entry is not None:
                    measure_norms.setdefault(key, entry)
    for raw_key, stats in reference_data.items():
        key = _MEASURE_ALIASES.get(raw_key, raw_key)
        if key in config.MEASURES and key not in measure_norms:
            entry = _entry_with_n(stats, default_n)
            if entry is not None:
                measure_norms[key] = entry

    channels_src = reference_data.get("channels")
    if isinstance(channels_src, dict):
        for ch, bands in channels_src.items():
            if not isinstance(bands, dict):
                continue
            for band_key, aliases in _CHANNEL_BAND_KEYS.items():
                for alias in aliases:
                    if alias in bands:
                        entry = _entry_with_n(bands[alias], default_n)
                        if entry is not None:
                            channel_norms[band_key][ch] = entry
                        break

    for band_key, aliases in _CHANNEL_BAND_KEYS.items():
        for alias in aliases:
            band_map = reference_data.get(alias)
            if isinstance(band_map, dict):
                for ch, stats in band_map.items():
                    if ch not in channel_norms[band_key]:
                        entry = _entry_with_n(stats, default_n)
                        if entry is not None:
                            channel_norms[band_key][ch] = entry
    return measure_norms, channel_norms


def get_reference_status(reference_data=None):
    """Return (reference_status_string, effective_n, measure_norms, channel_norms)."""
    measure_norms, channel_norms = _normalize_reference(reference_data)
    n = min((measure_norms.get(name, {}).get("n", 0) for name in config.MEASURES), default=0)
    if n < config.MIN_REFERENCE_N:
        return "Reference being built", n, measure_norms, channel_norms
    return f"Provisional reference, n={n}", n, measure_norms, channel_norms


def _map_values(psd, freqs, ch_names, channel_norms, reference_active):
    """Per-channel relative alpha/theta and optional z-scores for the 2D electrode map."""
    rel_alpha = relative_power(psd, freqs, "alpha")
    rel_theta = relative_power(psd, freqs, "theta")
    alpha_norms = channel_norms.get("rel_alpha", {})
    theta_norms = channel_norms.get("rel_theta", {})

    values = {}
    for ch, ra, rt in zip(ch_names, rel_alpha, rel_theta):
        ra_f = float(ra)
        rt_f = float(rt)
        a_ref = alpha_norms.get(ch)
        t_ref = theta_norms.get(ch)
        z_ra = (
            round(_z_score(ra_f, a_ref, f"rel_alpha/{ch}"), config.DECIMALS)
            if reference_active and a_ref and a_ref.get("n", 0) >= config.MIN_REFERENCE_N
            else None
        )
        z_rt = (
            round(_z_score(rt_f, t_ref, f"rel_theta/{ch}"), config.DECIMALS)
            if reference_active and t_ref and t_ref.get("n", 0) >= config.MIN_REFERENCE_N
            else None
        )
        values[ch] = {
            "rel_alpha": round(ra_f, config.DECIMALS),
            "rel_theta": round(rt_f, config.DECIMALS),
            "z_rel_alpha": z_ra,
            "z_rel_theta": z_rt,
        }
    return values


def score(measures, psd, freqs, ch_names, reference_data=None):
    """Return reference_status, z_scores, bands and 19-channel map_values."""
    ref_status, n, measure_norms, channel_norms = get_reference_status(reference_data)
    reference_active = n >= config.MIN_REFERENCE_N
    map_values = _map_values(psd, freqs, ch_names, channel_norms, reference_active)

    if not reference_active:
        return {
            "reference_status": ref_status,
            "z_scores": None,
            "bands": None,
            "map_values": map_values,
        }

    z = {
        name: (
            _z_score(measures[name], measure_norms[name], name)
            if measures.get(name) is not None
            else None
        )
        for name in config.MEASURES
    }
    return {
        "reference_status": ref_status,
        "z_scores": {
            name: (round(value, config.DECIMALS) if value is not None else None)
            for name, value in z.items()
        },
        "bands": {
            name: (classify(value) if value is not None else None)
            for name, value in z.items()
        },
        "map_values": map_values,
    }
