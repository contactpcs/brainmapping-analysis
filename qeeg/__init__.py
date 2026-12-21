"""ANAVA Insight qEEG analysis pipeline: plain, deterministic signal processing.

For research and wellness use. Not a diagnosis. The treating doctor decides.
"""

from datetime import datetime, timezone
from pathlib import Path

import mne
from threadpoolctl import threadpool_limits

from . import config
from .config import DISCLAIMER, PIPELINE_VERSION
from .errors import (
    CorruptHeaderError,
    InsufficientDurationError,
    MontageError,
    PipelineError,
    PoorSignalQualityError,
    UnsupportedFormatError,
)
from .features import compute_measures, welch_psd
from .io_loader import load_and_validate, validate_settings
from .preprocess import remove_blinks, standardise
from .quality import QualityError, build_qc_report, count_clean_epochs_ptp, gate_epochs, quality_warnings
from .scoring import get_reference_status, score

__all__ = [
    "DISCLAIMER",
    "PIPELINE_VERSION",
    "PipelineError",
    "UnsupportedFormatError",
    "CorruptHeaderError",
    "InsufficientDurationError",
    "PoorSignalQualityError",
    "MontageError",
    "QualityError",
    "analyze_eeg_file",
    "run_pipeline",
]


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
    notch_mode: str = config.DEFAULT_NOTCH_MODE,
    artifact_repair: str = config.DEFAULT_ARTIFACT_REPAIR,
):
    """Analyse one EDF/BDF/NEDF/DSI-7 CSV file and return an eeg_result dict.

    Recordings that cannot be analysed return status "failed" with structured
    error taxonomy fields plus backwards-compatible failure_reason.
    """
    validate_settings(
        montage_mode,
        min_duration_sec,
        condition=condition,
        visit=visit,
        notch_mode=notch_mode,
        artifact_repair=artifact_repair,
    )
    min_duration_sec = float(min_duration_sec)
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"No such file: {path}")

    ref = reference_data if reference_data is not None else reference_stats
    ref_status, _, _, _ = get_reference_status(ref)
    expected_channels = list(config.MONTAGE_CHANNELS[montage_mode])

    log = [
        f"Settings: montage_mode={montage_mode}, min_duration_sec={min_duration_sec}, "
        f"notch_mode={notch_mode}, artifact_repair={artifact_repair}."
    ]
    provenance = {
        "pipeline_version": PIPELINE_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "filename": file_path.name,
        "format": file_path.suffix.lower().lstrip(".") or None,
        "sample_rate_hz": None,
        "original_filter_settings": None,
        "bandpass_hz": [config.L_FREQ, config.H_FREQ],
        "notch_mode": notch_mode,
        "metadata_mains_hz": None,
        "detected_mains_hz": None,
        "applied_notch_hz": None,
        "mains_snr_50_60": {"50": None, "60": None},
        "reference_method": None,
        "car_applied": None,
        "epoch_length_s": config.EPOCH_S,
        "rejection_ptp_uv": round(config.REJECT_PTP_V * 1e6, 2),
        "trimmed_startup_s": 0.0,
        "artifact_repair_method": artifact_repair,
        "ica_removed_components": [],
        "channels_present": [],
        "channels_missing": expected_channels,
    }
    result = {
        "recording_id": recording_id,
        "condition": condition,
        "visit": visit,
        "pipeline_version": PIPELINE_VERSION,
        "status": "done",
        "failure_reason": None,
        "error": None,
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
        "qc": None,
        "provenance": provenance,
        "processing_log": log,
        "montage_mode": montage_mode,
        "montage_warning": None,
        "min_duration_sec": min_duration_sec,
        "disclaimer": DISCLAIMER,
    }
    extra_warnings: list[str] = []

    # One BLAS thread: multi-threaded reductions can change the last bits between runs.
    with threadpool_limits(limits=1), mne.use_log_level("ERROR"):
        try:
            raw, bad, meta = load_and_validate(
                file_path,
                log,
                montage_mode,
                min_duration_sec,
                allow_partial_montage=allow_partial_montage,
                return_metadata=True,
            )
            extra_warnings.extend(meta.get("warnings", []))
            result["bad_channel_names"] = list(bad)
            result["bad_channels"] = len(bad)
            n_retained = len(raw.ch_names)
            expected_n = len(expected_channels)
            present_channels = list(raw.ch_names)
            missing_channels = [ch for ch in expected_channels if ch not in present_channels]
            provenance.update(
                {
                    "format": meta.get("format"),
                    "sample_rate_hz": meta.get("sample_rate_hz"),
                    "original_filter_settings": meta.get("original_filter_settings"),
                    "metadata_mains_hz": meta.get("metadata_mains_hz"),
                    "trimmed_startup_s": meta.get("trimmed_startup_s", 0.0),
                    "channels_present": present_channels,
                    "channels_missing": missing_channels,
                }
            )

            raw_std, std_info = standardise(
                raw,
                log,
                notch_mode=notch_mode,
                metadata_mains_hz=meta.get("metadata_mains_hz"),
                pre_applied_lp_hz=meta.get("lowpass_hz"),
                return_info=True,
            )
            extra_warnings.extend(std_info.get("warnings", []))
            provenance.update(
                {
                    "metadata_mains_hz": std_info.get("metadata_mains_hz"),
                    "detected_mains_hz": std_info.get("detected_mains_hz"),
                    "applied_notch_hz": std_info.get("applied_notch_hz"),
                    "mains_snr_50_60": std_info.get("mains_snr_50_60"),
                    "reference_method": std_info.get("reference_method"),
                    "car_applied": std_info.get("car_applied"),
                }
            )

            clean_before, _ = count_clean_epochs_ptp(raw_std)
            ica_removed = []
            if artifact_repair == "ica":
                raw_clean, ica_details = remove_blinks(raw_std, log, return_details=True)
                ica_removed = list(ica_details.get("removed_components", []))
                extra_warnings.extend(ica_details.get("warnings", []))
                provenance["ica_removed_components"] = ica_removed
            else:
                raw_clean = raw_std

            clean_after, _ = count_clean_epochs_ptp(raw_clean)
            qc = build_qc_report(
                raw_clean,
                expected_channels=expected_channels,
                interpolated_channels=meta.get("interpolated_channels", []),
                bad_channels=bad,
                car_applied=std_info.get("car_applied", False),
                car_skip_reason=std_info.get("car_skip_reason"),
                clean_epochs_before_repair=clean_before,
                clean_epochs_after_repair=clean_after,
            )
            result["qc"] = qc

            epochs, quality_pct, clean_seconds = gate_epochs(
                raw_clean,
                bad,
                log,
                artifact_repair=artifact_repair,
                extra_warnings=extra_warnings,
                qc=qc,
            )
            if artifact_repair == "autoreject":
                qc["global"]["clean_epochs_after_repair"] = len(epochs)
        except PipelineError as exc:
            bad_names = list(exc.bad_channels) if exc.bad_channels else result["bad_channel_names"]
            reason = _format_failure_reason(str(exc))
            log.append(f"Failed [{exc.error_code}]: {exc.message}")
            result.update(
                status="failed",
                failure_reason=reason,
                error=exc.to_dict(),
                bad_channel_names=bad_names,
                bad_channels=len(bad_names),
                quality_pct=exc.quality_pct,
                clean_seconds=exc.clean_seconds,
                warnings=extra_warnings,
                qc=exc.qc if exc.qc is not None else result["qc"],
                measures=None,
                z_scores=None,
                bands=None,
                map_values=None,
            )
            return result

        psd, freqs = welch_psd(epochs)
        measures = compute_measures(psd, freqs, epochs.ch_names)
        result.update(score(measures, psd, freqs, epochs.ch_names, ref))

    warnings_list = extra_warnings + quality_warnings(bad, quality_pct)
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
    notch_mode: str = config.DEFAULT_NOTCH_MODE,
    artifact_repair: str = config.DEFAULT_ARTIFACT_REPAIR,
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
        notch_mode=notch_mode,
        artifact_repair=artifact_repair,
    )
