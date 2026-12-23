"""Lightweight FastAPI bridge for the standalone ANAVA qEEG web demo.

For research and wellness use. Not a diagnosis. The treating doctor decides.
"""

import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.datastructures import UploadFile as StarletteUploadFile

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qeeg import PIPELINE_VERSION, compare_results, config  # noqa: E402
from qeeg.batch import run_batch  # noqa: E402
from qeeg.errors import CorruptHeaderError, PoorSignalQualityError, UnsupportedFormatError  # noqa: E402
from qeeg.preprocess import WaveformPreviewCache  # noqa: E402
from qeeg.report_pdf import _resolve_logo_path, generate_report_pdf  # noqa: E402
from qeeg.storage import get_visit_store, validate_patient_id  # noqa: E402
from worker import analyze_eeg_file  # noqa: E402

SUPPORTED_EXTENSIONS = tuple(sorted(config.SUPPORTED_FORMATS))
_ERROR_HTTP_STATUS = {
    "UNSUPPORTED_FORMAT": 415,
    "CORRUPT_HEADER": 422,
    "INSUFFICIENT_DURATION": 422,
    "POOR_SIGNAL_QUALITY": 422,
    "MONTAGE_ERROR": 422,
}
_PIPELINE_LOCK = threading.Lock()
_VISIT_STORE = None
_PREVIEW_CACHE = WaveformPreviewCache(
    max_entries=config.PREVIEW_MAX_ENTRIES,
    ttl_seconds=config.PREVIEW_TTL_SECONDS,
)


def get_store():
    global _VISIT_STORE
    if _VISIT_STORE is None:
        _VISIT_STORE = get_visit_store()
    return _VISIT_STORE

app = FastAPI(title="ANAVA qEEG Prototype Demo", version=PIPELINE_VERSION)


def _error_response(
    error_dict: dict,
    *,
    http_status: int,
    extra: dict | None = None,
    target: str | None = None,
) -> JSONResponse:
    content = {
        **error_dict,
        "detail": error_dict.get("message") or error_dict.get("title") or "Analysis failed.",
    }
    if target is not None:
        content["target"] = target
    if extra:
        content.update(extra)
    return JSONResponse(status_code=http_status, content=content)


def _run_locked_analysis(
    file_path: Path,
    *,
    condition: str,
    visit: str,
    min_duration: float,
    notch_mode: str,
    artifact_repair: str,
    preview_sink: dict | None = None,
) -> dict:
    # Serialize MNE/FastICA calls so process-level BLAS/log guards stay thread-safe.
    with _PIPELINE_LOCK:
        return analyze_eeg_file(
            file_path,
            condition=condition,
            visit=visit,
            min_duration_sec=min_duration,
            notch_mode=notch_mode,
            artifact_repair=artifact_repair,
            preview_sink=preview_sink,
        )


def _parse_json_payload(raw_value, target: str) -> tuple[dict | None, JSONResponse | None]:
    if isinstance(raw_value, dict):
        data = raw_value
    elif isinstance(raw_value, str):
        try:
            data = json.loads(raw_value)
        except json.JSONDecodeError as exc:
            err = CorruptHeaderError(
                f"Invalid JSON in {target} payload ({exc.msg}).",
                details={"target": target},
            )
            return None, _error_response(err.to_dict(), http_status=err.http_status, target=target)
    else:
        err = CorruptHeaderError(
            f"Missing or invalid {target} JSON payload.",
            details={"target": target},
        )
        return None, _error_response(err.to_dict(), http_status=err.http_status, target=target)

    # Support unwrapped result.json OR /analyze envelope {"result": ...}
    if isinstance(data, dict) and isinstance(data.get("result"), dict):
        data = data["result"]

    if not isinstance(data, dict) or data.get("status") != "done":
        err = PoorSignalQualityError(
            f"{target.capitalize()} JSON payload must be a completed ('done') result.json object.",
            details={"target": target, "status": data.get("status") if isinstance(data, dict) else None},
        )
        return None, _error_response(err.to_dict(), http_status=err.http_status, target=target)
    return data, None


async def _analyze_form_upload(
    upload: StarletteUploadFile,
    *,
    target: str,
    min_duration: float,
    condition: str,
    visit: str,
    notch_mode: str,
    artifact_repair: str,
    capture_preview: bool = False,
) -> tuple[dict | None, str, float, JSONResponse | None]:
    original_name = Path(upload.filename or f"{target}.edf").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in config.SUPPORTED_FORMATS:
        allowed = ", ".join(SUPPORTED_EXTENSIONS)
        err = UnsupportedFormatError(
            f"Unsupported file type {suffix or '(none)'!r} for {target}. Upload {allowed}.",
            details={"filename": original_name, "extension": suffix, "supported_formats": list(SUPPORTED_EXTENSIONS)},
        )
        return None, original_name, 0.0, _error_response(err.to_dict(), http_status=err.http_status, target=target)

    with tempfile.TemporaryDirectory(prefix="anava_demo_") as tmp_dir:
        temp_path = Path(tmp_dir) / f"upload{suffix}"
        try:
            with temp_path.open("wb") as buffer:
                shutil.copyfileobj(upload.file, buffer)
        finally:
            await upload.close()

        if temp_path.stat().st_size == 0:
            err = CorruptHeaderError(
                f"Uploaded {target} file is empty.",
                details={"filename": original_name, "file_size_bytes": 0},
            )
            return None, original_name, 0.0, _error_response(err.to_dict(), http_status=err.http_status, target=target)

        t0 = time.perf_counter()
        preview_sink = {} if capture_preview else None
        result = await run_in_threadpool(
            _run_locked_analysis,
            temp_path,
            condition=condition,
            visit=visit,
            min_duration=float(min_duration),
            notch_mode=notch_mode,
            artifact_repair=artifact_repair,
            preview_sink=preview_sink,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    preview_id = None
    preview_meta = None
    if capture_preview and preview_sink and preview_sink.get("preview") is not None:
        preview_id, preview_meta = _PREVIEW_CACHE.put(preview_sink["preview"])

    if isinstance(result.get("provenance"), dict):
        result["provenance"]["filename"] = original_name

    if result.get("status") == "failed":
        err_dict = result.get("error") or {
            "error_code": "POOR_SIGNAL_QUALITY",
            "title": "Analysis Failed",
            "message": result.get("failure_reason") or "Recording failed quality checks.",
            "details": None,
            "suggested_action": "Review the recording and try again.",
        }
        status_code = _ERROR_HTTP_STATUS.get(err_dict.get("error_code"), 422)
        extra_failed = {"result": result, "elapsed_ms": elapsed_ms, "filename": original_name}
        if preview_id is not None:
            extra_failed["preview_id"] = preview_id
            extra_failed["preview"] = preview_meta
        return None, original_name, elapsed_ms, _error_response(
            err_dict,
            http_status=status_code,
            target=target,
            extra=extra_failed,
        )
    if preview_id is not None:
        result["_preview_ref"] = (preview_id, preview_meta)
    return result, original_name, elapsed_ms, None


@app.get("/")
def serve_index():
    return FileResponse(DEMO_DIR / "index.html", media_type="text/html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "pipeline_version": PIPELINE_VERSION,
        "supported_extensions": list(SUPPORTED_EXTENSIONS),
        "min_duration_floor_sec": config.MIN_DURATION_FLOOR_SEC,
        "allow_partial_montage": config.ALLOW_PARTIAL_MONTAGE,
        "notch_modes": list(config.VALID_NOTCH_MODES),
        "artifact_repair_methods": list(config.VALID_ARTIFACT_REPAIR_METHODS),
        "compare_delta_limits": dict(config.COMPARE_DELTA_LIMITS),
        "preview_target_sfreq_hz": config.PREVIEW_TARGET_SFREQ_HZ,
        "preview_max_entries": config.PREVIEW_MAX_ENTRIES,
        "preview_ttl_seconds": config.PREVIEW_TTL_SECONDS,
        "preview_max_window_s": config.PREVIEW_MAX_WINDOW_S,
        "report_logo_present": _resolve_logo_path() is not None,
        "report_logo_path": config.DEFAULT_LOGO_PATH,
        "disclaimer": config.DISCLAIMER,
    }


@app.get("/waveforms/{preview_id}")
@app.get("/api/waveforms/{preview_id}")
def get_waveform_window(
    preview_id: str,
    start_s: float = 0.0,
    window_s: float = config.PREVIEW_DEFAULT_WINDOW_S,
    channels: str | None = None,
):
    ch_list = [c.strip() for c in channels.split(",") if c.strip()] if channels else None
    window = _PREVIEW_CACHE.get_window(
        preview_id,
        start_s=start_s,
        window_s=window_s,
        channels=ch_list,
    )
    if window is None:
        return _error_response(
            {
                "error_code": "PREVIEW_NOT_FOUND",
                "title": "Waveform Preview Unavailable",
                "message": f"Preview '{preview_id}' was not found or has expired from the temporary cache.",
                "details": {"preview_id": preview_id},
                "suggested_action": "Re-upload the raw EEG recording to generate a fresh live waveform preview.",
            },
            http_status=404,
        )
    return window


@app.post("/api/analyze")
async def analyze_upload(
    file: UploadFile = File(...),
    min_duration: float = Form(120.0),
    condition: str = Form("EC"),
    visit: str = Form("baseline"),
    notch_mode: str = Form(config.DEFAULT_NOTCH_MODE),
    artifact_repair: str = Form(config.DEFAULT_ARTIFACT_REPAIR),
):
    if not (math.isfinite(min_duration) and min_duration >= config.MIN_DURATION_FLOOR_SEC):
        raise HTTPException(
            status_code=422,
            detail=f"min_duration must be at least {config.MIN_DURATION_FLOOR_SEC:.0f} seconds.",
        )
    if condition not in config.VALID_CONDITIONS:
        raise HTTPException(status_code=422, detail=f"condition must be one of {config.VALID_CONDITIONS}.")
    if visit not in config.VALID_VISITS:
        raise HTTPException(status_code=422, detail=f"visit must be one of {config.VALID_VISITS}.")
    if notch_mode not in config.VALID_NOTCH_MODES:
        raise HTTPException(status_code=422, detail=f"notch_mode must be one of {config.VALID_NOTCH_MODES}.")
    if artifact_repair not in config.VALID_ARTIFACT_REPAIR_METHODS:
        raise HTTPException(
            status_code=422,
            detail=f"artifact_repair must be one of {config.VALID_ARTIFACT_REPAIR_METHODS}.",
        )

    result, original_name, elapsed_ms, err_resp = await _analyze_form_upload(
        file,
        target="file",
        min_duration=float(min_duration),
        condition=condition,
        visit=visit,
        notch_mode=notch_mode,
        artifact_repair=artifact_repair,
        capture_preview=True,
    )
    if err_resp is not None:
        return err_resp
    preview_ref = result.pop("_preview_ref", None)
    envelope = {
        "result": result,
        "elapsed_ms": elapsed_ms,
        "filename": original_name,
    }
    if preview_ref is not None:
        envelope["preview_id"], envelope["preview"] = preview_ref
    else:
        envelope["preview_id"] = None
        envelope["preview"] = {"preview_available": False}
    return envelope


@app.post("/compare")
@app.post("/api/compare")
async def compare_endpoint(request: Request):
    content_type = (request.headers.get("content-type") or "").lower()
    t_total = time.perf_counter()

    # Mode 1: application/json body {"baseline_json": ..., "post_json": ...} or {"baseline": ..., "post": ...}
    if "application/json" in content_type:
        try:
            body = await request.json()
        except Exception:
            err = CorruptHeaderError("Invalid JSON request body.")
            return _error_response(err.to_dict(), http_status=err.http_status)
        if not isinstance(body, dict):
            err = CorruptHeaderError("Expected a JSON object containing baseline_json and post_json.")
            return _error_response(err.to_dict(), http_status=err.http_status)

        base_raw = body.get("baseline_json", body.get("baseline"))
        post_raw = body.get("post_json", body.get("post"))
        base_res, err_resp = _parse_json_payload(base_raw, "baseline")
        if err_resp is not None:
            return err_resp
        post_res, err_resp = _parse_json_payload(post_raw, "post")
        if err_resp is not None:
            return err_resp

        comparison = compare_results(base_res, post_res)
        return {
            "comparison": comparison,
            "baseline": base_res,
            "post": post_res,
            "elapsed_ms": round((time.perf_counter() - t_total) * 1000.0, 2),
        }

    # Mode 2: multipart form (either raw baseline_file+post_file OR baseline_json+post_json files/strings)
    form = await request.form()
    baseline_file = form.get("baseline_file")
    post_file = form.get("post_file")
    baseline_json = form.get("baseline_json")
    post_json = form.get("post_json")

    if baseline_json is not None or post_json is not None:
        async def _read_json_field(field_val, target: str):
            if isinstance(field_val, StarletteUploadFile):
                raw_bytes = await field_val.read()
                await field_val.close()
                try:
                    return _parse_json_payload(raw_bytes.decode("utf-8-sig"), target)
                except UnicodeDecodeError:
                    err = CorruptHeaderError(f"Could not decode {target} JSON file as UTF-8.")
                    return None, _error_response(err.to_dict(), http_status=err.http_status, target=target)
            return _parse_json_payload(field_val, target)

        base_res, err_resp = await _read_json_field(baseline_json, "baseline")
        if err_resp is not None:
            return err_resp
        post_res, err_resp = await _read_json_field(post_json, "post")
        if err_resp is not None:
            return err_resp

        comparison = compare_results(base_res, post_res)
        return {
            "comparison": comparison,
            "baseline": base_res,
            "post": post_res,
            "elapsed_ms": round((time.perf_counter() - t_total) * 1000.0, 2),
        }

    if not isinstance(baseline_file, StarletteUploadFile) or not isinstance(post_file, StarletteUploadFile):
        missing = "baseline" if not isinstance(baseline_file, StarletteUploadFile) else "post"
        err = CorruptHeaderError(
            "Provide both baseline_file and post_file (or baseline_json and post_json).",
            details={"missing_target": missing},
        )
        return _error_response(err.to_dict(), http_status=err.http_status, target=missing)

    raw_min_dur = form.get("min_duration_s", form.get("min_duration", "120.0"))
    try:
        min_duration = float(raw_min_dur)
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="min_duration_s must be a valid number.")
    if not (math.isfinite(min_duration) and min_duration >= config.MIN_DURATION_FLOOR_SEC):
        raise HTTPException(
            status_code=422,
            detail=f"min_duration_s must be at least {config.MIN_DURATION_FLOOR_SEC:.0f} seconds.",
        )

    baseline_condition = str(form.get("baseline_condition") or "EC")
    post_condition = str(form.get("post_condition") or "EC")
    baseline_visit = str(form.get("baseline_visit") or "baseline")
    post_visit = str(form.get("post_visit") or "followup")
    notch_mode = str(form.get("notch_mode") or config.DEFAULT_NOTCH_MODE)
    artifact_repair = str(form.get("artifact_repair") or config.DEFAULT_ARTIFACT_REPAIR)

    for cond_name, cond_val in (("baseline_condition", baseline_condition), ("post_condition", post_condition)):
        if cond_val not in config.VALID_CONDITIONS:
            raise HTTPException(status_code=422, detail=f"{cond_name} must be one of {config.VALID_CONDITIONS}.")
    for visit_name, visit_val in (("baseline_visit", baseline_visit), ("post_visit", post_visit)):
        if visit_val not in config.VALID_VISITS:
            raise HTTPException(status_code=422, detail=f"{visit_name} must be one of {config.VALID_VISITS}.")
    if notch_mode not in config.VALID_NOTCH_MODES:
        raise HTTPException(status_code=422, detail=f"notch_mode must be one of {config.VALID_NOTCH_MODES}.")
    if artifact_repair not in config.VALID_ARTIFACT_REPAIR_METHODS:
        raise HTTPException(
            status_code=422,
            detail=f"artifact_repair must be one of {config.VALID_ARTIFACT_REPAIR_METHODS}.",
        )

    base_res, base_name, base_ms, err_resp = await _analyze_form_upload(
        baseline_file,
        target="baseline",
        min_duration=min_duration,
        condition=baseline_condition,
        visit=baseline_visit,
        notch_mode=notch_mode,
        artifact_repair=artifact_repair,
    )
    if err_resp is not None:
        return err_resp

    post_res, post_name, post_ms, err_resp = await _analyze_form_upload(
        post_file,
        target="post",
        min_duration=min_duration,
        condition=post_condition,
        visit=post_visit,
        notch_mode=notch_mode,
        artifact_repair=artifact_repair,
    )
    if err_resp is not None:
        return err_resp

    comparison = compare_results(base_res, post_res)
    return {
        "comparison": comparison,
        "baseline": base_res,
        "post": post_res,
        "baseline_filename": base_name,
        "post_filename": post_name,
        "elapsed_ms": round(base_ms + post_ms, 2),
    }


# --- Multi-Visit Patient Timeline Endpoints ---

@app.get("/patients")
def list_patients():
    return {"patients": get_store().list_patients()}


@app.post("/patients")
async def create_or_update_patient(request: Request):
    try:
        body = await request.json()
    except Exception:
        return _error_response(
            CorruptHeaderError("Invalid JSON request body.").to_dict(),
            http_status=422,
        )
    if not isinstance(body, dict):
        return _error_response(
            CorruptHeaderError("Expected a JSON object with patient_id.").to_dict(),
            http_status=422,
        )
    try:
        pid = validate_patient_id(body.get("patient_id", ""))
    except ValueError as exc:
        return _error_response(
            {
                "error_code": "INVALID_INPUT",
                "title": "Invalid Patient ID",
                "message": str(exc),
                "details": None,
                "suggested_action": "Use a de-identified ID such as ANV-001 or sub-05 (no emails or spaces).",
            },
            http_status=422,
        )
    patient = get_store().upsert_patient(pid, notes=body.get("notes", ""))
    return patient


@app.get("/patients/{patient_id}/visits")
def get_patient_visits(
    patient_id: str,
    condition: str | None = None,
    exclude_low_qc: bool = False,
    include_summary: bool = False,
):
    store = get_store()
    patient = store.get_patient(patient_id)
    if patient is None:
        raise HTTPException(status_code=404, detail=f"Patient '{patient_id}' not found.")
    min_ep = config.COMPARE_LOW_CLEAN_EPOCHS if exclude_low_qc else None
    visits = store.list_visits(
        patient_id,
        condition=condition,
        min_clean_epochs=min_ep,
        include_summary=include_summary,
    )
    return {"patient": patient, "visits": visits}


@app.post("/patients/{patient_id}/visits")
async def add_patient_visit(patient_id: str, request: Request):
    try:
        pid = validate_patient_id(patient_id)
    except ValueError as exc:
        return _error_response(
            {
                "error_code": "INVALID_INPUT",
                "title": "Invalid Patient ID",
                "message": str(exc),
                "details": None,
                "suggested_action": "Use a de-identified ID such as ANV-001 or sub-05.",
            },
            http_status=422,
        )

    store = get_store()
    content_type = (request.headers.get("content-type") or "").lower()

    if "application/json" in content_type:
        try:
            body = await request.json()
        except Exception:
            return _error_response(CorruptHeaderError("Invalid JSON request body.").to_dict(), http_status=422)
        if not isinstance(body, dict):
            return _error_response(CorruptHeaderError("Expected a JSON object.").to_dict(), http_status=422)
        raw_payload = body.get("result_json", body.get("result", body))
        result_data, err_resp = _parse_json_payload(raw_payload, "visit")
        if err_resp is not None:
            return err_resp
        raw_idx = body.get("visit_index")
        visit_index = int(raw_idx) if raw_idx not in (None, "") else None
        saved = store.save_visit(
            pid,
            result_data,
            visit_index=visit_index,
            visit_label=body.get("visit_label"),
            recorded_at=body.get("recorded_at"),
            condition=body.get("condition"),
            blob_uri=body.get("blob_uri"),
            file_sha256=body.get("file_sha256"),
            source_filename=body.get("source_filename"),
        )
        return JSONResponse(status_code=201, content=saved)

    form = await request.form()
    upload = form.get("file")
    result_json_field = form.get("result_json")
    raw_idx = form.get("visit_index")
    try:
        visit_index = int(raw_idx) if raw_idx not in (None, "") else None
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="visit_index must be an integer.")
    visit_label = str(form.get("visit_label")).strip() if form.get("visit_label") not in (None, "") else None
    recorded_at = str(form.get("recorded_at")).strip() if form.get("recorded_at") not in (None, "") else None
    condition_override = str(form.get("condition")).strip() if form.get("condition") not in (None, "") else None
    blob_uri = str(form.get("blob_uri")).strip() if form.get("blob_uri") not in (None, "") else None

    if result_json_field is not None:
        if isinstance(result_json_field, StarletteUploadFile):
            raw_bytes = await result_json_field.read()
            await result_json_field.close()
            file_sha = hashlib.sha256(raw_bytes).hexdigest()
            src_name = Path(result_json_field.filename or "result.json").name
            try:
                text = raw_bytes.decode("utf-8-sig")
            except UnicodeDecodeError:
                return _error_response(
                    CorruptHeaderError("Could not decode result_json file as UTF-8.").to_dict(),
                    http_status=422,
                )
            result_data, err_resp = _parse_json_payload(text, "visit")
        else:
            file_sha = None
            src_name = str(form.get("source_filename") or "") or None
            result_data, err_resp = _parse_json_payload(result_json_field, "visit")
        if err_resp is not None:
            return err_resp
        saved = store.save_visit(
            pid,
            result_data,
            visit_index=visit_index,
            visit_label=visit_label,
            recorded_at=recorded_at,
            condition=condition_override,
            blob_uri=blob_uri,
            file_sha256=file_sha,
            source_filename=src_name,
        )
        return JSONResponse(status_code=201, content=saved)

    if not isinstance(upload, StarletteUploadFile):
        return _error_response(
            CorruptHeaderError("Provide either a raw EEG 'file' upload or 'result_json'.").to_dict(),
            http_status=422,
        )

    original_name = Path(upload.filename or "recording.edf").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in config.SUPPORTED_FORMATS:
        allowed = ", ".join(SUPPORTED_EXTENSIONS)
        err = UnsupportedFormatError(
            f"Unsupported file type {suffix or '(none)'!r}. Upload {allowed}.",
            details={"filename": original_name, "extension": suffix},
        )
        return _error_response(err.to_dict(), http_status=err.http_status)

    raw_min_dur = form.get("min_duration_s", form.get("min_duration", "120.0"))
    try:
        min_duration = float(raw_min_dur)
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="min_duration_s must be a valid number.")
    if not (math.isfinite(min_duration) and min_duration >= config.MIN_DURATION_FLOOR_SEC):
        raise HTTPException(
            status_code=422,
            detail=f"min_duration_s must be at least {config.MIN_DURATION_FLOOR_SEC:.0f} seconds.",
        )
    pipeline_condition = condition_override if condition_override in config.VALID_CONDITIONS else "EC"
    notch_mode = str(form.get("notch_mode") or config.DEFAULT_NOTCH_MODE)
    artifact_repair = str(form.get("artifact_repair") or config.DEFAULT_ARTIFACT_REPAIR)
    if notch_mode not in config.VALID_NOTCH_MODES:
        raise HTTPException(status_code=422, detail=f"notch_mode must be one of {config.VALID_NOTCH_MODES}.")
    if artifact_repair not in config.VALID_ARTIFACT_REPAIR_METHODS:
        raise HTTPException(
            status_code=422,
            detail=f"artifact_repair must be one of {config.VALID_ARTIFACT_REPAIR_METHODS}.",
        )

    sha256 = hashlib.sha256()
    with tempfile.TemporaryDirectory(prefix="anava_demo_") as tmp_dir:
        temp_path = Path(tmp_dir) / f"upload{suffix}"
        try:
            with temp_path.open("wb") as buffer:
                while chunk := await upload.read(1024 * 1024):
                    sha256.update(chunk)
                    buffer.write(chunk)
        finally:
            await upload.close()

        if temp_path.stat().st_size == 0:
            err = CorruptHeaderError("Uploaded file is empty.", details={"filename": original_name})
            return _error_response(err.to_dict(), http_status=err.http_status)

        preview_sink = {}
        result = await run_in_threadpool(
            _run_locked_analysis,
            temp_path,
            condition=pipeline_condition,
            visit="baseline" if (visit_index or 0) == 0 else "followup",
            min_duration=min_duration,
            notch_mode=notch_mode,
            artifact_repair=artifact_repair,
            preview_sink=preview_sink,
        )

    preview_id = None
    preview_meta = None
    if preview_sink.get("preview") is not None:
        preview_id, preview_meta = _PREVIEW_CACHE.put(preview_sink["preview"])

    if isinstance(result.get("provenance"), dict):
        result["provenance"]["filename"] = original_name

    if result.get("status") == "failed":
        err_dict = result.get("error") or {
            "error_code": "POOR_SIGNAL_QUALITY",
            "title": "Analysis Failed",
            "message": result.get("failure_reason") or "Recording failed quality checks.",
            "details": None,
            "suggested_action": "Review the recording and try again.",
        }
        status_code = _ERROR_HTTP_STATUS.get(err_dict.get("error_code"), 422)
        extra_failed = {"result": result}
        if preview_id is not None:
            extra_failed["preview_id"] = preview_id
            extra_failed["preview"] = preview_meta
        return _error_response(err_dict, http_status=status_code, extra=extra_failed)

    saved = store.save_visit(
        pid,
        result,
        visit_index=visit_index,
        visit_label=visit_label,
        recorded_at=recorded_at,
        condition=condition_override or pipeline_condition,
        blob_uri=blob_uri,
        file_sha256=sha256.hexdigest(),
        source_filename=original_name,
    )
    if preview_id is not None:
        saved["preview_id"] = preview_id
        saved["preview"] = preview_meta
    return JSONResponse(status_code=201, content=saved)


@app.get("/visits/{visit_id}")
def get_single_visit(visit_id: str):
    visit = get_store().get_visit(visit_id)
    if visit is None:
        raise HTTPException(status_code=404, detail=f"Visit '{visit_id}' not found.")
    return visit


@app.patch("/visits/{visit_id}")
async def patch_single_visit(visit_id: str, request: Request):
    try:
        body = await request.json()
    except Exception:
        return _error_response(CorruptHeaderError("Invalid JSON request body.").to_dict(), http_status=422)
    if not isinstance(body, dict):
        return _error_response(CorruptHeaderError("Expected a JSON object.").to_dict(), http_status=422)
    visit_index = body.get("visit_index")
    if visit_index is not None:
        try:
            visit_index = int(visit_index)
        except (TypeError, ValueError):
            raise HTTPException(status_code=422, detail="visit_index must be an integer.")
    updated = get_store().update_visit_metadata(
        visit_id,
        visit_index=visit_index,
        visit_label=body.get("visit_label"),
        recorded_at=body.get("recorded_at"),
        condition=body.get("condition"),
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Visit '{visit_id}' not found.")
    return updated


@app.delete("/visits/{visit_id}")
def delete_single_visit(visit_id: str):
    deleted = get_store().delete_visit(visit_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Visit '{visit_id}' not found.")
    return {"deleted": True, "visit_id": visit_id}


@app.post("/patients/{patient_id}/compare")
async def compare_patient_visits(patient_id: str, request: Request):
    store = get_store()
    if store.get_patient(patient_id) is None:
        raise HTTPException(status_code=404, detail=f"Patient '{patient_id}' not found.")
    try:
        body = await request.json()
    except Exception:
        return _error_response(CorruptHeaderError("Invalid JSON request body.").to_dict(), http_status=422)
    base_id = body.get("baseline_visit_id") if isinstance(body, dict) else None
    post_id = body.get("post_visit_id") if isinstance(body, dict) else None
    if not base_id or not post_id:
        raise HTTPException(status_code=422, detail="Both baseline_visit_id and post_visit_id are required.")

    base_visit = store.get_visit(base_id)
    if base_visit is None or base_visit["patient_id"] != patient_id:
        raise HTTPException(status_code=404, detail=f"Baseline visit '{base_id}' not found for patient '{patient_id}'.")
    post_visit = store.get_visit(post_id)
    if post_visit is None or post_visit["patient_id"] != patient_id:
        raise HTTPException(status_code=404, detail=f"Post visit '{post_id}' not found for patient '{patient_id}'.")

    base_summary = base_visit["summary_json"]
    post_summary = post_visit["summary_json"]
    comparison = compare_results(base_summary, post_summary)
    return {
        "comparison": comparison,
        "baseline": base_summary,
        "post": post_summary,
        "baseline_visit": {k: v for k, v in base_visit.items() if k != "summary_json"},
        "post_visit": {k: v for k, v in post_visit.items() if k != "summary_json"},
    }


def _safe_pdf_stem(label: str) -> str:
    stem = Path(str(label or "report")).stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return cleaned[:48] or "scan"


@app.post("/report/pdf")
@app.post("/api/report/pdf")
async def report_pdf_endpoint(request: Request):
    try:
        body = await request.json()
    except Exception:
        return _error_response(CorruptHeaderError("Invalid JSON request body.").to_dict(), http_status=422)
    if not isinstance(body, dict):
        return _error_response(CorruptHeaderError("Expected a JSON object for PDF report generation.").to_dict(), http_status=422)

    mode = str(body.get("mode") or "").strip().lower()
    if not mode:
        if "comparison" in body or (isinstance(body.get("payload"), dict) and "comparison" in body["payload"]):
            mode = "compare"
        elif "patient_id" in body or "visits" in body:
            mode = "timeline"
        else:
            mode = "single"

    try:
        if mode == "timeline":
            pid = body.get("patient_id")
            if pid and not body.get("visits"):
                store = get_store()
                patient = store.get_patient(pid)
                if patient is None:
                    raise HTTPException(status_code=404, detail=f"Patient '{pid}' not found.")
                visits = store.list_visits(pid, include_summary=True)
                pdf_payload = {"patient": patient, "visits": visits}
                stem = _safe_pdf_stem(f"timeline_{pid}")
            else:
                patient = body.get("patient") or {"patient_id": pid or "ANV-PATIENT"}
                pdf_payload = {"patient": patient, "visits": list(body.get("visits") or [])}
                stem = _safe_pdf_stem(f"timeline_{patient.get('patient_id', 'patient')}")
        elif mode == "compare":
            pdf_payload = body.get("payload") if isinstance(body.get("payload"), dict) else body
            comp = pdf_payload.get("comparison") or pdf_payload
            b_name = (comp.get("baseline_summary") or {}).get("filename") or "baseline"
            p_name = (comp.get("post_summary") or {}).get("filename") or "post"
            stem = _safe_pdf_stem(f"compare_{Path(b_name).stem}_vs_{Path(p_name).stem}")
        else:
            pdf_payload = body.get("payload") or body.get("result") or body
            inner = pdf_payload.get("result") if isinstance(pdf_payload, dict) and isinstance(pdf_payload.get("result"), dict) else pdf_payload
            src_name = (inner.get("provenance") or {}).get("filename") or inner.get("recording_id") or "single_scan"
            stem = _safe_pdf_stem(str(src_name))

        pdf_bytes = await run_in_threadpool(generate_report_pdf, mode, pdf_payload)
    except HTTPException:
        raise
    except Exception as exc:
        return _error_response(
            {
                "error_code": "REPORT_GENERATION_FAILED",
                "title": "PDF Report Generation Failed",
                "message": f"Could not generate PDF report ({type(exc).__name__}: {exc}).",
                "details": {"mode": mode},
                "suggested_action": "Verify the payload contains valid analyzed qEEG results and try again.",
            },
            http_status=422,
        )

    filename = f"anava_qeeg_report_{stem}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/batch")
@app.post("/api/batch")
async def batch_endpoint(
    request: Request,
    files: list[UploadFile] = File(...),
    condition: str = Form("EC"),
    visit: str = Form("baseline"),
    min_duration_s: float = Form(120.0),
    notch_mode: str = Form(config.DEFAULT_NOTCH_MODE),
    artifact_repair: str = Form(config.DEFAULT_ARTIFACT_REPAIR),
    output_format: str = Form("json"),
):
    if not files:
        raise HTTPException(status_code=422, detail="At least one file must be uploaded for batch processing.")
    if not (math.isfinite(min_duration_s) and min_duration_s >= config.MIN_DURATION_FLOOR_SEC):
        raise HTTPException(status_code=422, detail=f"min_duration_s must be at least {config.MIN_DURATION_FLOOR_SEC:.0f} seconds.")
    if condition not in config.VALID_CONDITIONS:
        raise HTTPException(status_code=422, detail=f"condition must be one of {config.VALID_CONDITIONS}.")
    if notch_mode not in config.VALID_NOTCH_MODES:
        raise HTTPException(status_code=422, detail=f"notch_mode must be one of {config.VALID_NOTCH_MODES}.")
    if artifact_repair not in config.VALID_ARTIFACT_REPAIR_METHODS:
        raise HTTPException(status_code=422, detail=f"artifact_repair must be one of {config.VALID_ARTIFACT_REPAIR_METHODS}.")

    with tempfile.TemporaryDirectory(prefix="anava_batch_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        saved_paths: list[Path] = []
        display_names: list[str] = []
        for idx, upload in enumerate(files):
            orig_name = Path(upload.filename or f"file_{idx}.edf").name
            suffix = Path(orig_name).suffix.lower() or ".bin"
            dst = tmp_root / f"item_{idx:04d}{suffix}"
            try:
                with dst.open("wb") as buffer:
                    shutil.copyfileobj(upload.file, buffer)
            finally:
                await upload.close()
            saved_paths.append(dst)
            display_names.append(orig_name)

        def _locked_batch():
            with _PIPELINE_LOCK:
                return run_batch(
                    saved_paths,
                    display_names=display_names,
                    condition=condition,
                    visit=visit,
                    min_duration_sec=float(min_duration_s),
                    notch_mode=notch_mode,
                    artifact_repair=artifact_repair,
                )

        batch_result = await run_in_threadpool(_locked_batch)

    fmt = (request.query_params.get("format") or output_format or "json").strip().lower()
    if fmt == "csv":
        return Response(
            content=batch_result["csv"],
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="anava_batch_summary.csv"'},
        )
    return batch_result


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("demo.server:app", host="127.0.0.1", port=8000, reload=False)
