"""ANAVA Insight qEEG analysis pipeline: plain, deterministic signal processing.

For research and wellness use. Not a diagnosis. The treating doctor decides.
"""

from pathlib import Path

import mne
from threadpoolctl import threadpool_limits

from . import config
from .config import DISCLAIMER, PIPELINE_VERSION
from .features import compute_measures, welch_psd
from .io_loader import load_and_validate, validate_settings
from .preprocess import remove_blinks, standardise
from .quality import QualityError, gate_epochs, quality_warnings
from .scoring import get_reference_status, score

__all__ = ["DISCLAIMER", "PIPELINE_VERSION", "analyze_eeg_file", "run_pipeline"]


def _format_failure_reason(reason: str) -> str:
    text = str(reason).strip()
    if text.lower().startswith("re-record needed:"):
        return text
    return f"Re-record needed: {text}"


def run_pipeline(
    path,
    condition="EC",
    visit="baseline",
    reference_stats=None,
    montage_mode: str = config.DEFAULT_MONTAGE_MODE,
    min_duration_sec: float = config.DEFAULT_MIN_DURATION_SEC,
    recording_id: str | None = None,
    reference_data=None,
    allow_partial_montage: bool | None = None,
):
    """Analyse one EDF/BDF/NEDF file and return an eeg_result dict.

    Recordings that cannot be analysed return status "failed" with a reason.
    montage_mode "research_1010" and a shorter min_duration_sec are for research
    recordings only; clinical runs must keep the defaults.
    """
    validate_settings(montage_mode, min_duration_sec, condition=condition, visit=visit)
    min_duration_sec = float(min_duration_sec)
    if not Path(path).is_file():
        raise FileNotFoundError(f"No such file: {path}")

    ref = reference_data if reference_data is not None else reference_stats
    ref_status, _, _, _ = get_reference_status(ref)

    log = [f"Settings: montage_mode={montage_mode}, min_duration_sec={min_duration_sec}."]
    result = {
        "recording_id": recording_id,
        "condition": condition,
        "visit": visit,
        "pipeline_version": PIPELINE_VERSION,
        "status": "done",
        "failure_reason": None,
        "quality_pct": None,
        "clean_seconds": None,
        "bad_channels": 0,
        "bad_channel_names": [],
        "warnings": [],
        "measures": None,
        "z_scores": None,
        "bands": None,
        "reference_status": ref_status,
        "map_values": None,
        "processing_log": log,
        "montage_mode": montage_mode,
        "montage_warning": None,
        "min_duration_sec": min_duration_sec,
        "disclaimer": DISCLAIMER,
    }
    # One BLAS thread: multi-threaded reductions can change the last bits between runs.
    with threadpool_limits(limits=1), mne.use_log_level("ERROR"):
        try:
            raw, bad = load_and_validate(
                path,
                log,
                montage_mode,
                min_duration_sec,
                allow_partial_montage=allow_partial_montage,
            )
            result["bad_channel_names"] = list(bad)
            result["bad_channels"] = len(bad)
            n_retained = len(raw.ch_names)
            expected_n = len(config.MONTAGE_CHANNELS[montage_mode])
            raw_clean = remove_blinks(standardise(raw, log), log)
            epochs, quality_pct, clean_seconds = gate_epochs(raw_clean, bad, log)
        except QualityError as exc:
            bad_names = list(exc.bad_channels) if exc.bad_channels else result["bad_channel_names"]
            reason = _format_failure_reason(str(exc))
            log.append(f"Failed: {reason}")
            result.update(
                status="failed",
                failure_reason=reason,
                bad_channel_names=bad_names,
                bad_channels=len(bad_names),
                quality_pct=exc.quality_pct,
                clean_seconds=exc.clean_seconds,
                measures=None,
                z_scores=None,
                bands=None,
                map_values=None,
            )
            return result

        psd, freqs = welch_psd(epochs)
        measures = compute_measures(psd, freqs, epochs.ch_names)
        result.update(score(measures, psd, freqs, epochs.ch_names, ref))

    warnings_list = quality_warnings(bad, quality_pct)
    if n_retained < expected_n:
        montage_warning = f"Partial montage ({n_retained}/{expected_n} channels)"
        if n_retained < config.PARTIAL_CAR_MIN_CHANNELS:
            warnings_list.append(
                f"{montage_warning}; common average reference skipped (< {config.PARTIAL_CAR_MIN_CHANNELS} EEG channels)."
            )
        else:
            warnings_list.append(f"{montage_warning}; missing channels return null.")
        result["montage_warning"] = montage_warning

    result.update(
        quality_pct=quality_pct,
        clean_seconds=clean_seconds,
        warnings=warnings_list,
        measures={
            name: (round(value, config.DECIMALS) if value is not None else None)
            for name, value in measures.items()
        },
    )
    log.append(f"Computed 5 measures from the Welch spectrum ({result['reference_status']}).")
    if condition == "EO":
        log.append("Note: the measures are defined for eyes-closed data; this file is eyes-open.")
    return result


def analyze_eeg_file(
    file_path,
    recording_id=None,
    condition="EC",
    visit="baseline",
    min_duration_sec=config.DEFAULT_MIN_DURATION_SEC,
    reference_data=None,
    montage_mode: str = config.DEFAULT_MONTAGE_MODE,
    allow_partial_montage: bool | None = None,
) -> dict:
    """Queue-ready entrypoint returning an eeg_result dictionary for one EEG file."""
    return run_pipeline(
        file_path,
        condition=condition,
        visit=visit,
        reference_data=reference_data,
        montage_mode=montage_mode,
        min_duration_sec=min_duration_sec,
        recording_id=recording_id,
        allow_partial_montage=allow_partial_montage,
    )
