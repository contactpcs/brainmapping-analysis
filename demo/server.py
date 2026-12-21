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
from qeeg.io_loader import _READERS  # noqa: E402
from worker import analyze_eeg_file  # noqa: E402

SUPPORTED_EXTENSIONS = tuple(sorted(_READERS))
_PIPELINE_LOCK = threading.Lock()

app = FastAPI(title="ANAVA qEEG Prototype Demo", version=PIPELINE_VERSION)


def _run_locked_analysis(
    file_path: Path,
    *,
    condition: str,
    visit: str,
    min_duration: float,
) -> dict:
    # Serialize MNE/FastICA calls so process-level BLAS/log guards stay thread-safe.
    with _PIPELINE_LOCK:
        return analyze_eeg_file(
            file_path,
            condition=condition,
            visit=visit,
            min_duration_sec=min_duration,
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
        "disclaimer": config.DISCLAIMER,
    }


@app.post("/api/analyze")
async def analyze_upload(
    file: UploadFile = File(...),
    min_duration: float = Form(120.0),
    condition: str = Form("EC"),
    visit: str = Form("baseline"),
):
    original_name = Path(file.filename or "recording.edf").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in _READERS:
        allowed = ", ".join(SUPPORTED_EXTENSIONS)
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type {suffix or '(none)'!r}. Upload {allowed}.",
        )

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

    with tempfile.TemporaryDirectory(prefix="anava_demo_") as tmp_dir:
        temp_path = Path(tmp_dir) / f"upload{suffix}"
        try:
            with temp_path.open("wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
        finally:
            await file.close()

        if temp_path.stat().st_size == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        t0 = time.perf_counter()
        try:
            result = await run_in_threadpool(
                _run_locked_analysis,
                temp_path,
                condition=condition,
                visit=visit,
                min_duration=float(min_duration),
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    envelope = {
        "result": result,
        "elapsed_ms": elapsed_ms,
        "filename": original_name,
    }
    if result.get("status") == "failed":
        reason = result.get("failure_reason") or "Recording failed quality checks."
        is_montage_error = any(
            token in reason
            for token in ("Missing required channels", "19-channel 10-20", "No EEG channels")
        )
        return JSONResponse(
            status_code=400 if is_montage_error else 422,
            content={
                "detail": reason,
                **envelope,
            },
        )
    return envelope


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("demo.server:app", host="127.0.0.1", port=8000, reload=False)
