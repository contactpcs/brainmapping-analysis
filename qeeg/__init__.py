"""ANAVA Insight qEEG analysis pipeline: plain, deterministic signal processing."""

from pathlib import Path

import mne
from threadpoolctl import threadpool_limits

from . import config
from .config import PIPELINE_VERSION
from .features import compute_measures, welch_psd
from .io_loader import load_and_validate, validate_settings
from .preprocess import remove_blinks, standardise
from .quality import QualityError, gate_epochs, quality_warnings
from .scoring import score

__all__ = ["PIPELINE_VERSION", "run_pipeline"]


def run_pipeline(
    path,
    condition="EC",
    visit="baseline",
    reference_stats=None,
    montage_mode: str = config.DEFAULT_MONTAGE_MODE,
    min_duration_sec: float = config.DEFAULT_MIN_DURATION_SEC,
):
    """Analyse one EDF/BDF file and return an eeg_result dict.

    Recordings that cannot be analysed return status "failed" with a reason.
    montage_mode "research_1010" and a shorter min_duration_sec are for research
    recordings only; clinical runs must keep the defaults.
    """
    validate_settings(montage_mode, min_duration_sec)
    min_duration_sec = float(min_duration_sec)
    if not Path(path).is_file():
        raise FileNotFoundError(f"No such file: {path}")

    log = [f"Settings: montage_mode={montage_mode}, min_duration_sec={min_duration_sec}."]
    result = {
        "status": "done",
        "failure_reason": None,
        "pipeline_version": PIPELINE_VERSION,
        "condition": condition,
        "visit": visit,
        "montage_mode": montage_mode,
        "min_duration_sec": min_duration_sec,
        "reference_status": None,
        "quality_pct": None,
        "clean_seconds": None,
        "bad_channels": [],
        "warnings": [],
        "measures": None,
        "z_scores": None,
        "bands": None,
        "map_values": None,
        "processing_log": log,
    }
    # One BLAS thread: multi-threaded reductions can change the last bits between runs.
    with threadpool_limits(limits=1), mne.use_log_level("ERROR"):
        try:
            raw, bad = load_and_validate(path, log, montage_mode, min_duration_sec)
            result["bad_channels"] = bad
            raw_clean = remove_blinks(standardise(raw, log), log)
            epochs, quality_pct, clean_seconds = gate_epochs(raw_clean, bad, log)
        except QualityError as exc:
            log.append(f"Failed: {exc}")
            result.update(
                status="failed",
                failure_reason=str(exc),
                bad_channels=exc.bad_channels or result["bad_channels"],
                quality_pct=exc.quality_pct,
                clean_seconds=exc.clean_seconds,
            )
            return result

        psd, freqs = welch_psd(epochs)
        measures = compute_measures(psd, freqs, epochs.ch_names)
        result.update(score(measures, psd, freqs, epochs.ch_names, reference_stats))

    result.update(
        quality_pct=quality_pct,
        clean_seconds=clean_seconds,
        warnings=quality_warnings(bad, quality_pct),
        measures={name: round(value, config.DECIMALS) for name, value in measures.items()},
    )
    log.append("Computed 5 measures from the Welch spectrum.")
    if condition == "EO":
        log.append("Note: the measures are defined for eyes-closed data; this file is eyes-open.")
    return result
