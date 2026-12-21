"""Lightweight FastAPI bridge for the standalone ANAVA qEEG web demo.

For research and wellness use. Not a diagnosis. The treating doctor decides.
"""

import math
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qeeg import PIPELINE_VERSION, config  # noqa: E402
from qeeg.errors import CorruptHeaderError, UnsupportedFormatError  # noqa: E402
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

app = FastAPI(title="ANAVA qEEG Prototype Demo", version=PIPELINE_VERSION)


def _error_response(error_dict: dict, *, http_status: int, extra: dict | None = None) -> JSONResponse:
    content = {
        **error_dict,
        "detail": error_dict.get("message") or error_dict.get("title") or "Analysis failed.",
    }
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
        )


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
        "disclaimer": config.DISCLAIMER,
    }


@app.post("/api/analyze")
async def analyze_upload(
    file: UploadFile = File(...),
    min_duration: float = Form(120.0),
    condition: str = Form("EC"),
    visit: str = Form("baseline"),
    notch_mode: str = Form(config.DEFAULT_NOTCH_MODE),
    artifact_repair: str = Form(config.DEFAULT_ARTIFACT_REPAIR),
):
    original_name = Path(file.filename or "recording.edf").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in config.SUPPORTED_FORMATS:
        allowed = ", ".join(SUPPORTED_EXTENSIONS)
        err = UnsupportedFormatError(
            f"Unsupported file type {suffix or '(none)'!r}. Upload {allowed}.",
            details={"filename": original_name, "extension": suffix, "supported_formats": list(SUPPORTED_EXTENSIONS)},
        )
        return _error_response(err.to_dict(), http_status=err.http_status)

    if not (math.isfinite(min_duration) and min_duration >= config.MIN_DURATION_FLOOR_SEC):
        raise HTTPException(
            status_code=422,
            detail=f"min_duration must be at least {config.MIN_DURATION_FLOOR_SEC:.0f} seconds.",
        )

    if condition not in config.VALID_CONDITIONS:
        raise HTTPException(
            status_code=422,
            detail=f"condition must be one of {config.VALID_CONDITIONS}.",
        )
    if visit not in config.VALID_VISITS:
        raise HTTPException(
            status_code=422,
            detail=f"visit must be one of {config.VALID_VISITS}.",
        )
    if notch_mode not in config.VALID_NOTCH_MODES:
        raise HTTPException(
            status_code=422,
            detail=f"notch_mode must be one of {config.VALID_NOTCH_MODES}.",
        )
    if artifact_repair not in config.VALID_ARTIFACT_REPAIR_METHODS:
        raise HTTPException(
            status_code=422,
            detail=f"artifact_repair must be one of {config.VALID_ARTIFACT_REPAIR_METHODS}.",
        )

    with tempfile.TemporaryDirectory(prefix="anava_demo_") as tmp_dir:
        temp_path = Path(tmp_dir) / f"upload{suffix}"
        try:
            with temp_path.open("wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
        finally:
            await file.close()

        if temp_path.stat().st_size == 0:
            err = CorruptHeaderError(
                "Uploaded file is empty.",
                details={"filename": original_name, "file_size_bytes": 0},
            )
            return _error_response(err.to_dict(), http_status=err.http_status)

        t0 = time.perf_counter()
        try:
            result = await run_in_threadpool(
                _run_locked_analysis,
                temp_path,
                condition=condition,
                visit=visit,
                min_duration=float(min_duration),
                notch_mode=notch_mode,
                artifact_repair=artifact_repair,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Preserve original uploaded filename in provenance for demo uploads.
    if isinstance(result.get("provenance"), dict):
        result["provenance"]["filename"] = original_name

    envelope = {
        "result": result,
        "elapsed_ms": elapsed_ms,
        "filename": original_name,
    }
    if result.get("status") == "failed":
        err_dict = result.get("error") or {
            "error_code": "POOR_SIGNAL_QUALITY",
            "title": "Analysis Failed",
            "message": result.get("failure_reason") or "Recording failed quality checks.",
            "details": None,
            "suggested_action": "Review the recording and try again.",
        }
        status_code = _ERROR_HTTP_STATUS.get(err_dict.get("error_code"), 422)
        return _error_response(err_dict, http_status=status_code, extra=envelope)
    return envelope


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("demo.server:app", host="127.0.0.1", port=8000, reload=False)
