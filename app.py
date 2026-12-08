import os
import uuid
import shutil
import traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any

import matplotlib
matplotlib.use("Agg")

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

RESULTS_DIR = Path("results")
STATIC_DIR = Path("static")
ICONS_DIR = Path("materials and icons")

for d in [RESULTS_DIR, STATIC_DIR]:
    d.mkdir(exist_ok=True)

jobs: Dict[str, Dict[str, Any]] = {}
_executor = ThreadPoolExecutor(max_workers=1)

app = FastAPI(title="EEG Analysis API")
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    if not file.filename.lower().endswith((".nedf", ".edf")):
        raise HTTPException(status_code=400, detail="Only .nedf or .edf files accepted")

    job_id = str(uuid.uuid4())
    job_dir = RESULTS_DIR / job_id
    job_dir.mkdir(parents=True)

    # The client chooses this name. Keep only its last part, so that "../x.nedf"
    # or an absolute path cannot write outside the job folder.
    safe_name = Path(file.filename).name
    nedf_path = job_dir / safe_name
    with open(nedf_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    jobs[job_id] = {
        "status": "queued",
        "step": "Queued — waiting for worker",
        "file": safe_name,
        "outputs": [],
        "warnings": [],
        "error": None,
    }

    _executor.submit(_run_analysis, job_id, nedf_path, job_dir)
    return {"job_id": job_id}


@app.get("/status/{job_id}")
def get_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


@app.get("/download/{job_id}/{filename:path}")
def download_file(job_id: str, filename: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job_dir = (RESULTS_DIR / job_id).resolve()
    file_path = (job_dir / filename).resolve()

    if not str(file_path).startswith(str(job_dir)):
        raise HTTPException(status_code=403, detail="Access denied")

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(str(file_path), filename=Path(filename).name)


def _step(job_id: str, msg: str):
    jobs[job_id]["step"] = msg


def _warn(job_id: str, msg: str):
    jobs[job_id]["warnings"].append(msg)


def _run_analysis(job_id: str, nedf_path: Path, job_dir: Path):
    jobs[job_id]["status"] = "running"
    try:
        import mne
        import eeg_report_script as ers

        base_name = nedf_path.stem
        target_dir = str(job_dir)
        icons_path = str(ICONS_DIR.resolve())

        # ── 1. Load ──────────────────────────────────────────────────────────
        _step(job_id, "Loading EEG data")
        ext = nedf_path.suffix.lower()
        if ext == ".nedf":
            raw = mne.io.read_raw_nedf(str(nedf_path), preload=True)
        elif ext == ".edf":
            raw = mne.io.read_raw_edf(str(nedf_path), preload=True)
            # Strip -REF suffix so channel names match standard_1020 montage
            rename_map = {ch: ch.replace("-REF", "") for ch in raw.ch_names if "-REF" in ch}
            if rename_map:
                raw.rename_channels(rename_map)
            # Mark non-EEG channels as misc so they're excluded by pick_types(eeg=True)
            non_eeg = {
                ch: "misc"
                for ch in raw.ch_names
                if ch in ("LOC-A2", "ROC-A1", "LOC", "ROC", "A1", "A2")
                or "EMG" in ch.upper()
            }
            if non_eeg:
                raw.set_channel_types(non_eeg)
        else:
            raise ValueError(f"Unsupported format: {ext}")
        raw.set_montage("standard_1020", on_missing="ignore")

        # ── 2. EEG plots ─────────────────────────────────────────────────────
        _step(job_id, "Generating raw / filtered EEG plots")
        os.makedirs(f"{target_dir}/plots", exist_ok=True)
        raw_clean = ers.save_raw_and_cleaned_data(raw, target_dir)

        # ── 3. ICA ───────────────────────────────────────────────────────────
        _step(job_id, "Computing ICA components (10-20 min)")
        ers.dipoles.clear()
        ers.save_ica_components(raw_clean, ers.dipoles, target_dir)

        # ── 4. Band topomaps ─────────────────────────────────────────────────
        _step(job_id, "Generating band topomaps")
        ers.band_topomaps(raw_clean, target_dir=target_dir, bands=ers.EEG_Bands)

        # ── 5. DOCX report ───────────────────────────────────────────────────
        _step(job_id, "Building Word report")
        metadata = ers.make_doc(
            base_name, raw, target_dir, ers.OUTPUT_DOCX, icons_path
        )

        # ── 6. PDF conversion ────────────────────────────────────────────────
        _step(job_id, "Converting DOCX → PDF")
        try:
            ers.doc_to_pdf(ers.OUTPUT_DOCX, ers.OUTPUT_PDF, target_dir)
        except Exception as e:
            _warn(job_id, f"PDF conversion failed (LibreOffice/docx2pdf): {e}")

        # ── 7. Brain indicators ──────────────────────────────────────────────
        _step(job_id, "Generating brain indicator report")
        try:
            ers.plot_indicators(raw, base_name, target_dir)
        except Exception as e:
            _warn(job_id, f"Brain indicators failed: {e}")

        # ── 8. Connectivity ──────────────────────────────────────────────────
        _step(job_id, "Computing brain connectivity report")
        try:
            ers.brain_connectivity(
                raw,
                metadata,
                ers.normative_stats,
                target_dir,
                ers.OUTPUT_BRAIN_CONNECTIVITY,
                ers.brain_image,
            )
        except Exception as e:
            _warn(job_id, f"Brain connectivity failed: {e}")

        # ── Collect outputs ──────────────────────────────────────────────────
        # Prefer PDF; fall back to DOCX only when no PDF sibling exists.
        all_files = [f for f in sorted(job_dir.rglob("*")) if f.is_file()]
        pdf_stems = {f.stem for f in all_files if f.suffix == ".pdf"}
        outputs = [
            f.relative_to(job_dir).as_posix()
            for f in all_files
            if f.suffix == ".pdf"
            or (f.suffix == ".docx" and f.stem not in pdf_stems)
        ]

        jobs[job_id].update(
            {"status": "done", "step": "Complete", "outputs": outputs}
        )

    except Exception as e:
        jobs[job_id].update(
            {
                "status": "failed",
                "step": "Failed",
                "error": f"{e}\n{traceback.format_exc()}",
            }
        )
