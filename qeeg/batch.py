"""Reusable sequential batch runner with strict per-file error isolation.

For research and wellness use. Not a diagnosis. The treating doctor decides.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Iterable

from . import config


def discover_eeg_files(input_dir: str | Path, recursive: bool = False) -> list[Path]:
    """Return sorted supported EEG files inside input_dir."""
    base = Path(input_dir)
    if not base.is_dir():
        raise ValueError(f"Batch input directory does not exist: {base}")
    pattern = "**/*" if recursive else "*"
    files = [
        p
        for p in sorted(base.glob(pattern))
        if p.is_file() and p.suffix.lower() in config.SUPPORTED_FORMATS
    ]
    return files


def _row_from_result(filename: str, result: dict) -> dict:
    status = str(result.get("status") or "failed")
    err = result.get("error") or {}
    prov = result.get("provenance") or {}
    qc_global = (result.get("qc") or {}).get("global") or {}
    measures = result.get("measures") or {}
    warnings = list(result.get("warnings") or [])
    ch_present = prov.get("channels_present")
    ch_count = len(ch_present) if isinstance(ch_present, list) else (
        len(result["map_values"]) if isinstance(result.get("map_values"), dict) else None
    )
    duration_s = result.get("duration_sec")
    if duration_s is None:
        duration_s = prov.get("duration_s")

    return {
        "filename": filename,
        "status": status,
        "error_code": err.get("error_code") if status != "done" else "",
        "error_message": (err.get("message") or result.get("failure_reason") or "") if status != "done" else "",
        "format": prov.get("format") or Path(filename).suffix.lower().lstrip("."),
        "sample_rate_hz": prov.get("sample_rate_hz"),
        "duration_s": round(float(duration_s), 2) if isinstance(duration_s, (int, float)) else None,
        "channels_present": ch_count,
        "car_applied": qc_global.get("car_applied", prov.get("car_applied")),
        "original_filter_settings": prov.get("original_filter_settings") or "",
        "metadata_mains_hz": prov.get("metadata_mains_hz"),
        "detected_mains_hz": prov.get("detected_mains_hz"),
        "applied_notch_hz": prov.get("applied_notch_hz"),
        "simultaneous_clean_epochs": qc_global.get("simultaneous_clean_epochs"),
        "total_epochs": qc_global.get("total_epochs"),
        "clean_epoch_pct": qc_global.get("clean_epoch_pct", result.get("quality_pct")),
        "faa": measures.get("frontal_alpha_asymmetry"),
        "tar": measures.get("theta_alpha_ratio"),
        "posterior_alpha": measures.get("alpha_power"),
        "frontal_beta": measures.get("beta_power"),
        "peak_alpha_hz": measures.get("peak_alpha_frequency"),
        "warnings_count": len(warnings),
        "warnings_summary": " | ".join(str(w) for w in warnings),
        "pipeline_version": result.get("pipeline_version") or config.PIPELINE_VERSION,
    }


def _row_from_exception(filename: str, exc: Exception) -> dict:
    err_code = getattr(exc, "error_code", "UNEXPECTED_ERROR")
    return {
        "filename": filename,
        "status": "failed",
        "error_code": err_code,
        "error_message": str(exc),
        "format": Path(filename).suffix.lower().lstrip("."),
        "sample_rate_hz": None,
        "duration_s": None,
        "channels_present": None,
        "car_applied": None,
        "original_filter_settings": "",
        "metadata_mains_hz": None,
        "detected_mains_hz": None,
        "applied_notch_hz": None,
        "simultaneous_clean_epochs": None,
        "total_epochs": None,
        "clean_epoch_pct": None,
        "faa": None,
        "tar": None,
        "posterior_alpha": None,
        "frontal_beta": None,
        "peak_alpha_hz": None,
        "warnings_count": 0,
        "warnings_summary": "",
        "pipeline_version": config.PIPELINE_VERSION,
    }


def rows_to_csv(rows: list[dict]) -> str:
    """Serialize batch result rows to CSV with deterministic column order."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(config.BATCH_CSV_COLUMNS), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({col: ("" if row.get(col) is None else row.get(col)) for col in config.BATCH_CSV_COLUMNS})
    return buf.getvalue()


def run_batch(
    file_paths: Iterable[str | Path],
    *,
    display_names: Iterable[str] | None = None,
    condition: str = "EC",
    visit: str = "baseline",
    min_duration_sec: float = config.DEFAULT_MIN_DURATION_SEC,
    notch_mode: str = config.DEFAULT_NOTCH_MODE,
    artifact_repair: str = config.DEFAULT_ARTIFACT_REPAIR,
    montage_mode: str = config.DEFAULT_MONTAGE_MODE,
    analyzer_fn=None,
) -> dict:
    """Process files sequentially with strict per-file error isolation."""
    if analyzer_fn is None:
        from . import run_pipeline as analyzer_fn

    paths = [Path(p) for p in file_paths]
    names = list(display_names) if display_names is not None else [p.name for p in paths]

    rows: list[dict] = []
    succeeded = 0
    failed = 0
    for path, disp_name in zip(paths, names):
        try:
            res = analyzer_fn(
                path,
                condition=condition,
                visit=visit,
                min_duration_sec=float(min_duration_sec),
                notch_mode=notch_mode,
                artifact_repair=artifact_repair,
                montage_mode=montage_mode,
            )
            row = _row_from_result(disp_name, res)
        except Exception as exc:
            row = _row_from_exception(disp_name, exc)
        if row["status"] == "done":
            succeeded += 1
        else:
            failed += 1
        rows.append(row)

    return {
        "rows": rows,
        "columns": list(config.BATCH_CSV_COLUMNS),
        "summary": {
            "total": len(rows),
            "succeeded": succeeded,
            "failed": failed,
        },
        "csv": rows_to_csv(rows),
        "disclaimer": config.DISCLAIMER,
        "notice": config.REPORT_NOTICE,
    }
