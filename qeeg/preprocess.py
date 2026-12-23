"""Steps 2-4: mains-noise detection, standardise, optional artifact repair, and epoching."""

from collections import OrderedDict
from fractions import Fraction
import importlib.util
import threading
import time
import uuid
import warnings

import mne
import numpy as np
from mne.preprocessing import ICA
from scipy.signal import resample_poly, welch

from . import config


def detect_mains_noise(
    raw,
    notch_mode: str = config.DEFAULT_NOTCH_MODE,
    metadata_mains_hz: float | None = None,
    pre_applied_lp_hz: float | None = None,
) -> dict:
    """Estimate narrowband 50 Hz vs 60 Hz mains noise relative to +/-2-4 Hz flanking median."""
    if notch_mode not in config.VALID_NOTCH_MODES:
        raise ValueError(
            f"notch_mode must be one of {config.VALID_NOTCH_MODES}, got {notch_mode!r}."
        )

    sfreq = float(raw.info["sfreq"])
    nyquist = sfreq / 2.0
    data = raw.get_data()
    n_times = data.shape[1]
    nperseg = min(n_times, max(256, int(round(4.0 * sfreq))))

    snr_map: dict[str, float | None] = {"50": None, "60": None}
    warnings_list: list[str] = []

    if n_times >= nperseg and nperseg >= 64:
        freqs, psd = welch(
            data,
            fs=sfreq,
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
            axis=-1,
        )
        mean_psd = np.median(psd, axis=0)
        for cand in config.MAINS_CANDIDATES_HZ:
            key = str(int(cand))
            if cand + config.MAINS_FLANK_OUTER_HZ >= nyquist:
                continue
            if pre_applied_lp_hz is not None and cand >= float(pre_applied_lp_hz) - 2.0:
                continue
            line_mask = (freqs >= cand - config.MAINS_BAND_HALF_WIDTH_HZ) & (
                freqs <= cand + config.MAINS_BAND_HALF_WIDTH_HZ
            )
            flank_mask = (
                (freqs >= cand - config.MAINS_FLANK_OUTER_HZ)
                & (freqs <= cand - config.MAINS_FLANK_INNER_HZ)
            ) | (
                (freqs >= cand + config.MAINS_FLANK_INNER_HZ)
                & (freqs <= cand + config.MAINS_FLANK_OUTER_HZ)
            )
            if not (line_mask.any() and flank_mask.any()):
                continue
            line_peak = float(np.max(mean_psd[line_mask]))
            flank_med = float(np.median(mean_psd[flank_mask]))
            snr = line_peak / max(flank_med, 1e-30)
            snr_map[key] = round(snr, 2)

    detected_mains_hz = None
    best_snr = 0.0
    for cand in config.MAINS_CANDIDATES_HZ:
        val = snr_map.get(str(int(cand)))
        if val is not None and val >= config.MAINS_SNR_THRESHOLD and val > best_snr:
            best_snr = val
            detected_mains_hz = float(cand)

    if notch_mode == "none":
        applied_notch_hz = None
    elif notch_mode == "50":
        applied_notch_hz = 50.0 if 50.0 < nyquist else None
    elif notch_mode == "60":
        applied_notch_hz = 60.0 if 60.0 < nyquist else None
    else:  # "auto"
        applied_notch_hz = detected_mains_hz

    if (
        metadata_mains_hz is not None
        and detected_mains_hz is not None
        and abs(float(metadata_mains_hz) - detected_mains_hz) >= 5.0
    ):
        warnings_list.append(
            f"Metadata reports {float(metadata_mains_hz):.0f} Hz mains frequency, "
            f"but spectral detection found {detected_mains_hz:.0f} Hz line noise "
            f"(SNR 50 Hz={snr_map['50']}, 60 Hz={snr_map['60']})."
        )

    return {
        "notch_mode": notch_mode,
        "metadata_mains_hz": float(metadata_mains_hz) if metadata_mains_hz is not None else None,
        "detected_mains_hz": detected_mains_hz,
        "applied_notch_hz": applied_notch_hz,
        "mains_snr_50_60": snr_map,
        "warnings": warnings_list,
    }


def standardise(
    raw,
    log,
    notch_mode: str = config.DEFAULT_NOTCH_MODE,
    metadata_mains_hz: float | None = None,
    pre_applied_lp_hz: float | None = None,
    return_info: bool = False,
):
    """Detect mains noise, resample, notch (if applicable), band-pass, and CAR (in place)."""
    mains_info = detect_mains_noise(
        raw,
        notch_mode=notch_mode,
        metadata_mains_hz=metadata_mains_hz,
        pre_applied_lp_hz=pre_applied_lp_hz,
    )
    for w in mains_info["warnings"]:
        log.append(f"Warning: {w}")

    raw.resample(config.SFREQ)
    applied_notch = mains_info["applied_notch_hz"]
    if applied_notch is not None:
        raw.notch_filter(freqs=applied_notch, method="fir", fir_design="firwin")
        notch_msg = f"{applied_notch:.0f} Hz notch (mode={notch_mode})"
    else:
        notch_msg = f"no notch applied (mode={notch_mode})"

    raw.filter(l_freq=config.L_FREQ, h_freq=config.H_FREQ, method="fir", fir_design="firwin")

    if len(raw.ch_names) >= config.PARTIAL_CAR_MIN_CHANNELS:
        raw.set_eeg_reference("average", projection=False)
        car_applied = True
        car_skip_reason = None
        car_msg = "average reference"
    else:
        car_applied = False
        car_skip_reason = f"fewer than {config.PARTIAL_CAR_MIN_CHANNELS} EEG channels ({len(raw.ch_names)} present)"
        car_msg = f"skipped average reference ({car_skip_reason})"

    log.append(
        f"Resampled to {config.SFREQ} Hz; {notch_msg}; "
        f"{config.L_FREQ}-{config.H_FREQ} Hz band-pass; {car_msg}."
    )
    info = {
        **mains_info,
        "car_applied": car_applied,
        "car_skip_reason": car_skip_reason,
        "reference_method": "average" if car_applied else "none",
    }
    if return_info:
        return raw, info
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


def _ica_method() -> str:
    return "picard" if importlib.util.find_spec("picard") is not None else "fastica"


def remove_blinks(raw, log, return_details: bool = False):
    """Return a copy of raw with verified blink components removed (optional mne-icalabel)."""
    proxy = eog_pair_optional(raw.ch_names)
    posterior_present = [c for c in config.POSTERIOR_GUARD_CHANNELS if c in raw.ch_names]
    has_icalabel = importlib.util.find_spec("mne_icalabel") is not None

    if len(raw.ch_names) < 2 or (not has_icalabel and (not proxy or not posterior_present)):
        note = "Skipped ICA blink removal (required frontal/posterior proxy channels absent)."
        log.append(note)
        details = {"removed_components": [], "ica_method": None, "label_source": None, "warnings": [note]}
        return (raw.copy(), details) if return_details else raw.copy()

    ica_method = _ica_method()
    n_comp = min(config.ICA_COMPONENTS, len(raw.ch_names))
    ica = ICA(
        n_components=n_comp,
        method=ica_method,
        random_state=config.RANDOM_STATE,
        max_iter=config.ICA_MAX_ITER,
    )
    extra_warnings = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ica.fit(raw)
    if any("did not converge" in str(w.message) for w in caught):
        msg = "ICA did not converge within the iteration limit."
        log.append(f"Warning: {msg}")
        extra_warnings.append(msg)

    removed = []
    label_source = "eog_correlation"
    if has_icalabel:
        try:
            from mne_icalabel import label_components

            ic_labels = label_components(raw, ica, method="iclabel")
            labels = ic_labels["labels"]
            probs = ic_labels["y_pred_proba"]
            for idx, (label, prob) in enumerate(zip(labels, probs)):
                if label in ("eye blink", "muscle artifact") and float(prob) >= config.ICALABEL_CONFIDENCE_THRESHOLD:
                    removed.append(int(idx))
            label_source = "mne_icalabel"
            log.append(
                f"ICA ({ica_method}, mne-icalabel): removed {len(removed)} component(s) "
                f"(threshold={config.ICALABEL_CONFIDENCE_THRESHOLD})."
            )
        except Exception as exc:
            msg = f"mne-icalabel unavailable/failed ({type(exc).__name__}); falling back to EOG correlation."
            log.append(f"Warning: {msg}")
            extra_warnings.append(msg)
            has_icalabel = False

    if not has_icalabel:
        msg = "Automatic ICA labeling (mne-icalabel) is not installed; using frontal EOG correlation fallback."
        log.append(msg)
        extra_warnings.append(msg)
        if proxy and posterior_present:
            candidates, _ = ica.find_bads_eog(raw, ch_name=proxy, threshold=config.EOG_THRESHOLD)
            components = ica.get_components()
            removed = [
                int(i) for i in sorted(candidates) if is_blink_topography(components[:, i], ica.ch_names)
            ]
            log.append(
                f"ICA ({'/'.join(proxy)} proxy): {len(candidates)} blink candidate(s), {len(removed)} removed "
                f"after topography check."
            )
        else:
            removed = []
            log.append("ICA: no frontal/posterior proxy channels available; 0 components removed.")

    ica.exclude = removed
    cleaned = ica.apply(raw.copy())
    details = {
        "removed_components": removed,
        "ica_method": ica_method,
        "label_source": label_source,
        "warnings": extra_warnings,
    }
    return (cleaned, details) if return_details else cleaned


def apply_autoreject(epochs, log):
    """Apply optional AutoReject epoch cleaning if installed; otherwise return (epochs, False, warning)."""
    if importlib.util.find_spec("autoreject") is None:
        note = "Optional package 'autoreject' is not installed; falling back to standard peak-to-peak epoch rejection."
        log.append(f"Warning: {note}")
        return epochs, False, note
    try:
        from autoreject import AutoReject

        ar = AutoReject(random_state=config.RANDOM_STATE, verbose=False)
        cleaned = ar.fit_transform(epochs.copy())
        log.append(f"AutoReject kept {len(cleaned)} of {len(epochs)} epochs.")
        return cleaned, True, None
    except Exception as exc:
        note = f"AutoReject failed ({type(exc).__name__}); falling back to standard peak-to-peak epoch rejection."
        log.append(f"Warning: {note}")
        return epochs, False, note


def make_epochs(raw):
    """Non-overlapping fixed-length epochs (before amplitude rejection)."""
    return mne.make_fixed_length_epochs(raw, duration=config.EPOCH_S, overlap=0.0, preload=True)


def _resample_to_preview(data_uv: np.ndarray, src_sfreq: float, target_sfreq: float) -> tuple[np.ndarray, float]:
    """Anti-aliased polyphase resampling to preview rate, returning (float32 array, actual_sfreq)."""
    if src_sfreq <= target_sfreq * 1.01:
        return data_uv.astype(np.float32, copy=True), float(src_sfreq)
    ratio = Fraction(target_sfreq / src_sfreq).limit_denominator(200)
    up, down = ratio.numerator, ratio.denominator
    resampled = resample_poly(data_uv, up, down, axis=-1)
    actual_sfreq = float(src_sfreq) * (up / down)
    return resampled.astype(np.float32), actual_sfreq


def build_waveform_preview(raw_pre, raw_filtered) -> dict:
    """Build a downsampled (µV) raw-vs-filtered waveform preview with per-epoch rejection mask."""
    ch_names = list(raw_filtered.ch_names)
    src_pre_sfreq = float(raw_pre.info["sfreq"])
    src_flt_sfreq = float(raw_filtered.info["sfreq"])
    target_sfreq = float(config.PREVIEW_TARGET_SFREQ_HZ)

    pre_data_uv = raw_pre.copy().pick(ch_names).get_data() * 1e6
    flt_data_uv = raw_filtered.get_data() * 1e6

    pre_ds, pre_actual = _resample_to_preview(pre_data_uv, src_pre_sfreq, target_sfreq)
    flt_ds, flt_actual = _resample_to_preview(flt_data_uv, src_flt_sfreq, target_sfreq)

    n_samples = min(pre_ds.shape[1], flt_ds.shape[1])
    pre_ds = pre_ds[:, :n_samples]
    flt_ds = flt_ds[:, :n_samples]
    preview_sfreq = round(flt_actual, 3)
    duration_s = round(n_samples / flt_actual, 3) if flt_actual > 0 else 0.0

    # Compute exact epoch rejection mask on full-resolution filtered signal.
    epochs = make_epochs(raw_filtered)
    ep_data = epochs.get_data() if len(epochs) > 0 else np.empty((0, len(ch_names), 0))
    epoch_mask = []
    for i in range(len(epochs)):
        ptp = np.ptp(ep_data[i], axis=1)
        bad_idx = np.where(ptp > config.REJECT_PTP_V)[0]
        offending = [ch_names[j] for j in bad_idx]
        start_s = round(i * config.EPOCH_S, 3)
        end_s = round((i + 1) * config.EPOCH_S, 3)
        is_rejected = len(offending) > 0
        epoch_mask.append(
            {
                "epoch_index": i,
                "start_s": start_s,
                "end_s": end_s,
                "is_rejected": is_rejected,
                "offending_channels": offending,
                "reason": (
                    f"PTP > {config.REJECT_PTP_V * 1e6:.0f} µV on {', '.join(offending)}"
                    if is_rejected
                    else None
                ),
            }
        )

    return {
        "channels": ch_names,
        "preview_sfreq_hz": preview_sfreq,
        "source_raw_sfreq_hz": round(pre_actual, 3),
        "duration_s": duration_s,
        "epoch_length_s": float(config.EPOCH_S),
        "raw_uv": pre_ds,
        "filtered_uv": flt_ds,
        "epoch_mask": epoch_mask,
    }


class WaveformPreviewCache:
    """Thread-safe bounded LRU + TTL cache for downsampled waveform previews."""

    def __init__(
        self,
        max_entries: int = config.PREVIEW_MAX_ENTRIES,
        ttl_seconds: float = config.PREVIEW_TTL_SECONDS,
    ):
        self.max_entries = max(1, int(max_entries))
        self.ttl_seconds = float(ttl_seconds)
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[float, dict]] = OrderedDict()

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, (ts, _) in self._entries.items() if now - ts > self.ttl_seconds]
        for k in expired:
            self._entries.pop(k, None)

    def put(self, preview: dict) -> tuple[str, dict]:
        preview_id = str(uuid.uuid4())
        now = time.monotonic()
        with self._lock:
            self._evict_expired(now)
            self._entries[preview_id] = (now, preview)
            self._entries.move_to_end(preview_id)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
        meta = {
            "preview_available": True,
            "preview_id": preview_id,
            "preview_sfreq_hz": preview["preview_sfreq_hz"],
            "duration_s": preview["duration_s"],
            "max_window_s": float(config.PREVIEW_MAX_WINDOW_S),
            "channels": list(preview["channels"]),
            "epoch_length_s": preview["epoch_length_s"],
        }
        return preview_id, meta

    def get_window(
        self,
        preview_id: str,
        start_s: float = 0.0,
        window_s: float = config.PREVIEW_DEFAULT_WINDOW_S,
        channels: list[str] | None = None,
    ) -> dict | None:
        now = time.monotonic()
        with self._lock:
            self._evict_expired(now)
            item = self._entries.get(preview_id)
            if item is None:
                return None
            _, preview = item
            self._entries.move_to_end(preview_id)

        sfreq = float(preview["preview_sfreq_hz"])
        duration_s = float(preview["duration_s"])
        win = max(1.0, min(float(window_s), float(config.PREVIEW_MAX_WINDOW_S)))
        start = max(0.0, min(float(start_s), max(0.0, duration_s - 0.1)))
        end = min(duration_s, start + win)

        avail = preview["channels"]
        if channels:
            req = [c for c in channels if c in avail]
            selected = req if req else list(avail)
        else:
            selected = list(avail)
        idx_map = {ch: i for i, ch in enumerate(avail)}

        s_idx = int(round(start * sfreq))
        e_idx = min(preview["raw_uv"].shape[1], max(s_idx + 1, int(round(end * sfreq))))
        actual_start = round(s_idx / sfreq, 3)
        actual_end = round(e_idx / sfreq, 3)

        raw_slice = {
            ch: [round(float(v), 2) for v in preview["raw_uv"][idx_map[ch], s_idx:e_idx]]
            for ch in selected
        }
        flt_slice = {
            ch: [round(float(v), 2) for v in preview["filtered_uv"][idx_map[ch], s_idx:e_idx]]
            for ch in selected
        }
        overlapping = [
            ep for ep in preview["epoch_mask"]
            if ep["is_rejected"] and ep["end_s"] > actual_start and ep["start_s"] < actual_end
        ]

        return {
            "preview_id": preview_id,
            "start_s": actual_start,
            "end_s": actual_end,
            "window_s": win,
            "duration_s": duration_s,
            "preview_sfreq_hz": sfreq,
            "channels": selected,
            "raw_uv": raw_slice,
            "filtered_uv": flt_slice,
            "rejected_epochs": overlapping,
        }

    def __len__(self) -> int:
        with self._lock:
            self._evict_expired(time.monotonic())
            return len(self._entries)
