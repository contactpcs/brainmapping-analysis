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
import re

import numpy as np

from . import config
from .features import relative_power

_LP_WARN_RE = re.compile(r"LP\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:Hz)?", re.IGNORECASE)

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


def _extract_channel_map(map_values) -> dict[str, dict[str, float]]:
    """Normalize map_values into {ch: {"rel_alpha": float, "rel_theta": float}}."""
    out: dict[str, dict[str, float]] = {}
    if not isinstance(map_values, dict) or not map_values:
        return out

    keys = list(map_values.keys())
    first_val = map_values[keys[0]]
    if isinstance(first_val, dict):
        if any(k in ("rel_alpha", "rel_theta", "relative_alpha", "relative_theta") for k in keys):
            # Older metric-keyed format
            for metric, aliases in _CHANNEL_BAND_KEYS.items():
                for alias in aliases:
                    sub = map_values.get(alias)
                    if isinstance(sub, dict):
                        for ch, v in sub.items():
                            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                                out.setdefault(ch, {})[metric] = float(v)
                        break
            return out

        for ch, entry in map_values.items():
            if not isinstance(entry, dict):
                continue
            vals = {}
            for metric, aliases in _CHANNEL_BAND_KEYS.items():
                for alias in aliases:
                    v = entry.get(alias)
                    if isinstance(v, (int, float)) and math.isfinite(float(v)):
                        vals[metric] = float(v)
                        break
            if vals:
                out[ch] = vals
    return out


def _get_measure_value(measures: dict | None, name: str) -> float | None:
    if not isinstance(measures, dict):
        return None
    if name in measures and measures[name] is not None:
        v = measures[name]
        return float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None
    for alias, target in _MEASURE_ALIASES.items():
        if target == name and alias in measures and measures[alias] is not None:
            v = measures[alias]
            return float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else None
    return None


def _direction_hint(name: str, delta: float) -> str:
    if abs(delta) < config.COMPARE_DIRECTION_EPS:
        return "Unchanged"
    if name == "frontal_alpha_asymmetry":
        return (
            "More positive FAA (F4 > F3 alpha) in Post"
            if delta > 0
            else "More negative FAA (F3 > F4 alpha) in Post"
        )
    if name == "theta_alpha_ratio":
        return "Higher Theta/Alpha ratio in Post" if delta > 0 else "Lower Theta/Alpha ratio in Post"
    if name == "alpha_power":
        return "Higher relative alpha in Post" if delta > 0 else "Lower relative alpha in Post"
    if name == "beta_power":
        return "Higher relative beta in Post" if delta > 0 else "Lower relative beta in Post"
    if name == "peak_alpha_frequency":
        return "Higher peak alpha frequency in Post" if delta > 0 else "Lower peak alpha frequency in Post"
    return "Higher in Post" if delta > 0 else "Lower in Post"


def _extract_lp_hz(result: dict) -> float | None:
    prov = result.get("provenance") or {}
    orig_filter = prov.get("original_filter_settings")
    if isinstance(orig_filter, str):
        m = _LP_WARN_RE.search(orig_filter)
        if m:
            return float(m.group(1))
    for w in result.get("warnings") or []:
        m = _LP_WARN_RE.search(str(w))
        if m:
            return float(m.group(1))
    return None


def _extract_clean_epochs(result: dict) -> int | None:
    qc_global = (result.get("qc") or {}).get("global") or {}
    if qc_global.get("simultaneous_clean_epochs") is not None:
        return int(qc_global["simultaneous_clean_epochs"])
    clean_s = result.get("clean_seconds")
    if isinstance(clean_s, (int, float)) and math.isfinite(float(clean_s)):
        return int(round(float(clean_s) / config.EPOCH_S))
    return None


def _extract_interpolated_channels(result: dict) -> list[str]:
    qc_global = (result.get("qc") or {}).get("global") or {}
    if isinstance(qc_global.get("interpolated_channels"), list):
        return list(qc_global["interpolated_channels"])
    if isinstance(result.get("bad_channel_names"), list):
        return list(result["bad_channel_names"])
    return []


def _align_psd_comparison(base_res: dict, post_res: dict, common_channels: list[str]):
    base_psd = base_res.get("psd")
    post_psd = post_res.get("psd")
    if not (isinstance(base_psd, dict) and isinstance(post_psd, dict)):
        return None
    b_freqs = base_psd.get("freqs_hz")
    p_freqs = post_psd.get("freqs_hz")
    b_chs = base_psd.get("channels")
    p_chs = post_psd.get("channels")
    if not (
        isinstance(b_freqs, list)
        and isinstance(p_freqs, list)
        and isinstance(b_chs, dict)
        and isinstance(p_chs, dict)
        and len(b_freqs) >= 2
        and len(p_freqs) >= 2
    ):
        return None

    bf = np.asarray(b_freqs, dtype=np.float64)
    pf = np.asarray(p_freqs, dtype=np.float64)
    f_lo = max(float(bf.min()), float(pf.min()), float(config.TOTAL_BAND[0]))
    f_hi = min(float(bf.max()), float(pf.max()), float(config.TOTAL_BAND[1]))
    if f_hi <= f_lo:
        return None

    step = float(config.COMPARE_PSD_GRID_STEP_HZ)
    grid = np.arange(f_lo, f_hi + step * 1e-6, step, dtype=np.float64)
    grid = grid[grid <= f_hi + 1e-9]
    if grid.size < 2:
        return None

    aligned = {}
    for ch in common_channels:
        if ch not in b_chs or ch not in p_chs:
            continue
        by = np.asarray(b_chs[ch], dtype=np.float64)
        py = np.asarray(p_chs[ch], dtype=np.float64)
        if by.size != bf.size or py.size != pf.size:
            continue
        bi = np.interp(grid, bf, by)
        pi = np.interp(grid, pf, py)
        di = pi - bi
        aligned[ch] = {
            "baseline": [float(v) for v in bi],
            "post": [float(v) for v in pi],
            "delta": [float(v) for v in di],
        }

    if not aligned:
        return None
    return {
        "freqs_hz": [round(float(f), 4) for f in grid],
        "units": base_psd.get("units") or post_psd.get("units") or "V^2/Hz",
        "channels": aligned,
    }


def _order_channels(channels) -> list[str]:
    canonical_order = {ch: idx for idx, ch in enumerate(config.REQUIRED_CHANNELS_1020)}
    return sorted(set(channels), key=lambda ch: (canonical_order.get(ch, 999), ch))


def compare_results(baseline_result: dict, post_result: dict) -> dict:
    """Compute within-subject comparison payload (Delta = Post - Baseline).

    Computes deltas strictly on the intersection of valid, non-omitted channels
    present in both scans and returns explicit comparability warnings.
    """
    if not isinstance(baseline_result, dict) or baseline_result.get("status") != "done":
        raise ValueError("Baseline result must be a completed ('done') analysis payload.")
    if not isinstance(post_result, dict) or post_result.get("status") != "done":
        raise ValueError("Post result must be a completed ('done') analysis payload.")

    base_map = _extract_channel_map(baseline_result.get("map_values"))
    post_map = _extract_channel_map(post_result.get("map_values"))

    base_chs = set(base_map)
    post_chs = set(post_map)
    common_channels = _order_channels(base_chs & post_chs)
    baseline_only_channels = _order_channels(base_chs - post_chs)
    post_only_channels = _order_channels(post_chs - base_chs)

    map_deltas = {}
    base_common_map = {}
    post_common_map = {}
    for ch in common_channels:
        entry = {}
        b_entry = {}
        p_entry = {}
        for band in ("rel_alpha", "rel_theta"):
            bv = base_map[ch].get(band)
            pv = post_map[ch].get(band)
            if bv is not None and pv is not None:
                entry[band] = round(pv - bv, config.DECIMALS)
                entry[f"baseline_{band}"] = round(bv, config.DECIMALS)
                entry[f"post_{band}"] = round(pv, config.DECIMALS)
                b_entry[band] = round(bv, config.DECIMALS)
                p_entry[band] = round(pv, config.DECIMALS)
        if entry:
            map_deltas[ch] = entry
            base_common_map[ch] = b_entry
            post_common_map[ch] = p_entry

    # 5 core biomarker comparisons
    biomarker_comparisons = {}
    for name in config.MEASURES:
        bv = _get_measure_value(baseline_result.get("measures"), name)
        pv = _get_measure_value(post_result.get("measures"), name)
        if bv is None or pv is None:
            biomarker_comparisons[name] = {
                "baseline": round(bv, config.DECIMALS) if bv is not None else None,
                "post": round(pv, config.DECIMALS) if pv is not None else None,
                "abs_delta": None,
                "pct_change": None,
                "direction": "Unavailable (missing electrode in one or both scans)",
            }
            continue

        abs_delta = round(pv - bv, config.DECIMALS)
        min_base = config.COMPARE_PCT_CHANGE_MIN_BASE.get(
            name, config.COMPARE_PCT_CHANGE_MIN_BASE["default"]
        )
        sign_flip = name == "frontal_alpha_asymmetry" and (bv * pv < 0)
        if abs(bv) < min_base or sign_flip:
            pct_change = None
        else:
            pct_change = round(((pv - bv) / abs(bv)) * 100.0, 2)

        biomarker_comparisons[name] = {
            "baseline": round(bv, config.DECIMALS),
            "post": round(pv, config.DECIMALS),
            "abs_delta": abs_delta,
            "pct_change": pct_change,
            "direction": _direction_hint(name, abs_delta),
        }

    # Explicit comparability warnings
    warnings_list: list[str] = []

    b_cond = baseline_result.get("condition")
    p_cond = post_result.get("condition")
    if b_cond and p_cond and b_cond != p_cond:
        warnings_list.append(
            f"Recording condition mismatch: Baseline is {b_cond}, Post is {p_cond}."
        )

    b_visit = baseline_result.get("visit")
    p_visit = post_result.get("visit")
    if b_visit and p_visit and b_visit == p_visit:
        warnings_list.append(
            f"Visit labels are identical ({b_visit} vs {p_visit}); verify Baseline and Post order."
        )
    elif b_visit == "followup" and p_visit == "baseline":
        warnings_list.append(
            "Visit labels appear reversed (Baseline slot has 'followup', Post slot has 'baseline')."
        )

    if baseline_only_channels or post_only_channels:
        excluded_parts = []
        if baseline_only_channels:
            excluded_parts.append(f"Baseline-only: {', '.join(baseline_only_channels)}")
        if post_only_channels:
            excluded_parts.append(f"Post-only: {', '.join(post_only_channels)}")
        warnings_list.append(
            f"Montage mismatch ({len(common_channels)} common channels used in Delta map; "
            f"{'; '.join(excluded_parts)} excluded)."
        )

    for label, res in (("Baseline", baseline_result), ("Post", post_result)):
        interp = _extract_interpolated_channels(res)
        if interp:
            core_hit = [c for c in interp if c in config.CORE_BIOMARKER_SITES]
            if core_hit:
                warnings_list.append(
                    f"{label} scan has interpolated channels ({', '.join(interp)}), "
                    f"including core biomarker sites: {', '.join(core_hit)}."
                )
            else:
                warnings_list.append(
                    f"{label} scan has interpolated channels ({', '.join(interp)})."
                )

    b_prov = baseline_result.get("provenance") or {}
    p_prov = post_result.get("provenance") or {}

    b_car = b_prov.get("car_applied")
    p_car = p_prov.get("car_applied")
    b_ref = b_prov.get("reference_method")
    p_ref = p_prov.get("reference_method")
    if (b_car is not None and p_car is not None and b_car != p_car) or (
        b_ref is not None and p_ref is not None and b_ref != p_ref
    ):
        warnings_list.append(
            f"Reference/CAR mismatch: Baseline (car_applied={b_car}, ref={b_ref}) vs "
            f"Post (car_applied={p_car}, ref={p_ref})."
        )

    b_lp = _extract_lp_hz(baseline_result)
    p_lp = _extract_lp_hz(post_result)
    if b_lp != p_lp:
        warnings_list.append(
            f"Pre-applied low-pass filter mismatch: Baseline LP={b_lp or 'full 40'} Hz vs "
            f"Post LP={p_lp or 'full 40'} Hz."
        )

    for field, label in (
        ("bandpass_hz", "Bandpass range"),
        ("epoch_length_s", "Epoch length (s)"),
        ("rejection_ptp_uv", "Rejection threshold (µV)"),
        ("artifact_repair_method", "Artifact repair method"),
        ("applied_notch_hz", "Applied notch frequency (Hz)"),
    ):
        bv = b_prov.get(field)
        pv = p_prov.get(field)
        if bv != pv and (bv is not None or pv is not None):
            warnings_list.append(f"{label} mismatch: Baseline={bv} vs Post={pv}.")

    b_sfreq = b_prov.get("sample_rate_hz")
    p_sfreq = p_prov.get("sample_rate_hz")
    if b_sfreq is not None and p_sfreq is not None and b_sfreq != p_sfreq:
        warnings_list.append(
            f"Sampling rate mismatch: Baseline={b_sfreq} Hz vs Post={p_sfreq} Hz."
        )

    b_clean_s = baseline_result.get("clean_seconds")
    p_clean_s = post_result.get("clean_seconds")
    if (
        isinstance(b_clean_s, (int, float))
        and isinstance(p_clean_s, (int, float))
        and max(b_clean_s, p_clean_s) > 0
    ):
        diff_pct = abs(p_clean_s - b_clean_s) / max(b_clean_s, p_clean_s) * 100.0
        if diff_pct > config.COMPARE_DURATION_DIFF_PCT:
            warnings_list.append(
                f"Usable duration differs by {diff_pct:.1f}% "
                f"(Baseline={b_clean_s:.1f} s vs Post={p_clean_s:.1f} s)."
            )

    for label, res in (("Baseline", baseline_result), ("Post", post_result)):
        ep = _extract_clean_epochs(res)
        if ep is not None and ep < config.COMPARE_LOW_CLEAN_EPOCHS:
            warnings_list.append(
                f"{label} scan has low simultaneous clean epoch count "
                f"({ep} < {config.COMPARE_LOW_CLEAN_EPOCHS})."
            )

    psd_comparison = _align_psd_comparison(baseline_result, post_result, common_channels)
    if psd_comparison is None:
        warnings_list.append(
            "PSD overlay data is missing from one or both inputs; psd_comparison set to null."
        )

    return {
        "mode": "compare_post_minus_baseline",
        "pipeline_version": config.PIPELINE_VERSION,
        "common_channels": common_channels,
        "baseline_only_channels": baseline_only_channels,
        "post_only_channels": post_only_channels,
        "delta_limits": dict(config.COMPARE_DELTA_LIMITS),
        "biomarkers": biomarker_comparisons,
        "map_values": {
            "baseline": base_common_map,
            "post": post_common_map,
            "delta": map_deltas,
        },
        "psd_comparison": psd_comparison,
        "comparability_warnings": warnings_list,
        "baseline_summary": {
            "recording_id": baseline_result.get("recording_id"),
            "filename": b_prov.get("filename"),
            "condition": b_cond,
            "visit": b_visit,
            "quality_pct": baseline_result.get("quality_pct"),
            "clean_seconds": b_clean_s,
            "clean_epochs": _extract_clean_epochs(baseline_result),
            "channel_count": len(base_chs),
        },
        "post_summary": {
            "recording_id": post_result.get("recording_id"),
            "filename": p_prov.get("filename"),
            "condition": p_cond,
            "visit": p_visit,
            "quality_pct": post_result.get("quality_pct"),
            "clean_seconds": p_clean_s,
            "clean_epochs": _extract_clean_epochs(post_result),
            "channel_count": len(post_chs),
        },
        "disclaimer": config.DISCLAIMER,
        "notice": "Descriptive research prototype - not for clinical diagnosis.",
    }
