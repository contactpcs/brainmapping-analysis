"""Focused Phase 4 tests: ANAVA-branded PDF reports and isolated batch processing."""

import base64
import csv
import io
import os
import re
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import requests
from conftest import make_raw, write_edf
from PIL import Image

import run_cli
from qeeg import compare_results, config, run_pipeline
from qeeg.batch import discover_eeg_files, run_batch
from qeeg.report_pdf import (
    build_compare_pdf,
    build_single_scan_pdf,
    build_timeline_pdf,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract readable text from ReportLab PDF content streams (supports ASCII85+FlateDecode)."""
    chunks: list[str] = []
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", pdf_bytes, re.DOTALL):
        raw = m.group(1).strip()
        data = raw
        # ReportLab defaults to /Filter [/ASCII85Decode /FlateDecode]
        try:
            if data.rstrip().endswith(b"~>"):
                data = base64.a85decode(data, adobe=True)
        except Exception:
            pass
        try:
            data = zlib.decompress(data)
        except Exception:
            pass
        text = data.decode("latin-1", errors="ignore")
        parts = re.findall(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)", text)
        if parts:
            joined = " ".join(p.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\") for p in parts)
            chunks.append(joined)
    return "\n".join(chunks)


def _assert_anava_pdf_branding_and_safety(pdf_bytes: bytes) -> None:
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000
    text = _extract_pdf_text(pdf_bytes)
    normalized = re.sub(r"\s+", " ", text)
    assert "ANAVA CLINICS PRIVATE LIMITED" in normalized or "ANAVACLINICSPRIVATELIMITED" in normalized
    assert "contact@anavaclinics.com" in normalized
    assert "+91 724-9310743" in normalized or "+91724-9310743" in normalized
    assert "www.anavaclinics.com" in normalized
    assert "Descriptive research prototype - not for clinical diagnosis" in normalized or "Descriptiveresearchprototype" in normalized
    for banned in ("Depression", "Anxiety", "Stress", "Attention Deficit", "ICD-10"):
        assert banned.lower() not in normalized.lower(), f"Found prohibited term {banned!r} in PDF"


def _make_test_logo_png(path: Path) -> Path:
    img = Image.new("RGBA", (180, 60), (74, 135, 116, 255))
    img.save(path, format="PNG")
    return path


def test_pdf_reports_single_compare_timeline_with_and_without_logo(tmp_path):
    raw_a = make_raw(duration=130.0)
    raw_b = make_raw(duration=130.0)
    raw_b._data *= 1.15
    edf_a = write_edf(raw_a, tmp_path / "scan_a.edf")
    edf_b = write_edf(raw_b, tmp_path / "scan_b.edf")

    res_a = run_pipeline(edf_a, min_duration_sec=120.0, condition="EC", visit="baseline")
    res_b = run_pipeline(edf_b, min_duration_sec=120.0, condition="EC", visit="followup")
    assert res_a["status"] == "done" and res_b["status"] == "done"

    # 1. Missing logo fallback
    missing_logo = tmp_path / "does_not_exist.png"
    pdf_single_no_logo = build_single_scan_pdf(res_a, logo_path=missing_logo)
    _assert_anava_pdf_branding_and_safety(pdf_single_no_logo)

    # 2. With valid PNG logo + faint watermark
    logo = _make_test_logo_png(tmp_path / "test_logo.png")
    pdf_single_logo = build_single_scan_pdf(res_a, logo_path=logo)
    _assert_anava_pdf_branding_and_safety(pdf_single_logo)

    # 3. Compare PDF
    comp = compare_results(res_a, res_b)
    pdf_compare = build_compare_pdf({"comparison": comp, "baseline": res_a, "post": res_b}, logo_path=logo)
    _assert_anava_pdf_branding_and_safety(pdf_compare)

    # 4. Timeline summary PDF
    visits = [
        {
            "visit_index": 0,
            "visit_label": "Baseline",
            "recorded_at": "2026-01-01",
            "condition": "EC",
            "channel_count": 19,
            "simultaneous_clean_epochs": 60,
            "measures": res_a["measures"],
        },
        {
            "visit_index": 1,
            "visit_label": "Follow-up 1",
            "recorded_at": "2026-01-15",
            "condition": "EC",
            "channel_count": 19,
            "simultaneous_clean_epochs": 60,
            "measures": res_b["measures"],
        },
    ]
    pdf_timeline = build_timeline_pdf({"patient_id": "ANV-TEST-01"}, visits, logo_path=missing_logo)
    _assert_anava_pdf_branding_and_safety(pdf_timeline)


def test_batch_runner_error_isolation_and_cli(tmp_path):
    batch_dir = tmp_path / "batch_in"
    batch_dir.mkdir()
    write_edf(make_raw(duration=130.0), batch_dir / "valid_one.edf")
    (batch_dir / "corrupt_header.nedf").write_bytes(b"\x00" * 12000)
    (batch_dir / "unsupported.xyz").write_bytes(b"not-eeg")

    discovered = discover_eeg_files(batch_dir)
    assert [p.name for p in discovered] == ["corrupt_header.nedf", "valid_one.edf"]

    # Direct batch runner with explicit unsupported file included
    all_files = sorted(batch_dir.iterdir())
    out = run_batch(all_files, min_duration_sec=120.0, condition="EC")
    assert out["summary"] == {"total": 3, "succeeded": 1, "failed": 2}
    by_name = {r["filename"]: r for r in out["rows"]}
    assert by_name["valid_one.edf"]["status"] == "done"
    assert by_name["corrupt_header.nedf"]["error_code"] == "CORRUPT_HEADER"
    assert by_name["unsupported.xyz"]["error_code"] == "UNSUPPORTED_FORMAT"

    reader = list(csv.DictReader(io.StringIO(out["csv"])))
    assert len(reader) == 3
    assert list(reader[0].keys()) == list(config.BATCH_CSV_COLUMNS)

    # CLI --batch --out
    csv_out = tmp_path / "batch_summary.csv"
    rc = run_cli.main([
        "--batch", str(batch_dir),
        "--out", str(csv_out),
        "--min-duration", "120",
        "--condition", "EC",
    ])
    assert rc == 0
    cli_rows = list(csv.DictReader(csv_out.read_text(encoding="utf-8").splitlines()))
    assert len(cli_rows) == 2
    assert {r["filename"]: r["status"] for r in cli_rows} == {
        "corrupt_header.nedf": "failed",
        "valid_one.edf": "done",
    }


def test_pdf_and_batch_http_endpoints(tmp_path):
    db_file = tmp_path / "phase4_api.db"
    env = {**os.environ, config.DB_PATH_ENV_VAR: str(db_file)}
    port = 18014
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "demo.server:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    ready = False
    for _ in range(30):
        if proc.poll() is not None:
            break
        try:
            if requests.get(f"{base_url}/api/health", timeout=1).status_code == 200:
                ready = True
                break
        except Exception:
            time.sleep(0.5)

    edf_path = write_edf(make_raw(duration=130.0), tmp_path / "api_valid.edf")
    bad_nedf = tmp_path / "api_bad.nedf"
    bad_nedf.write_bytes(b"\x00" * 12000)

    try:
        assert ready, "Server failed to start."

        # Analyze one scan first
        with edf_path.open("rb") as fh:
            an = requests.post(
                f"{base_url}/api/analyze",
                files={"file": ("api_valid.edf", fh, "application/octet-stream")},
                data={"min_duration": "120", "condition": "EC", "visit": "baseline"},
                timeout=60,
            )
        assert an.status_code == 200, an.text
        res = an.json()["result"]

        # POST /report/pdf (single)
        pdf_r = requests.post(f"{base_url}/report/pdf", json={"mode": "single", "result": res}, timeout=30)
        assert pdf_r.status_code == 200, pdf_r.text
        assert pdf_r.headers["content-type"].startswith("application/pdf")
        assert "attachment;" in pdf_r.headers.get("content-disposition", "").lower()
        assert ".pdf" in pdf_r.headers.get("content-disposition", "").lower()
        _assert_anava_pdf_branding_and_safety(pdf_r.content)

        # POST /batch (JSON)
        with edf_path.open("rb") as f1, bad_nedf.open("rb") as f2:
            br = requests.post(
                f"{base_url}/batch",
                files=[
                    ("files", ("api_valid.edf", f1, "application/octet-stream")),
                    ("files", ("api_bad.nedf", f2, "application/octet-stream")),
                ],
                data={"condition": "EC", "min_duration_s": "120"},
                timeout=60,
            )
        assert br.status_code == 200, br.text
        bj = br.json()
        assert bj["summary"] == {"total": 2, "succeeded": 1, "failed": 1}
        assert list(csv.DictReader(io.StringIO(bj["csv"])))[0].keys() == set(config.BATCH_CSV_COLUMNS)

        # POST /batch?format=csv
        with edf_path.open("rb") as f1:
            bc = requests.post(
                f"{base_url}/batch?format=csv",
                files=[("files", ("api_valid.edf", f1, "application/octet-stream"))],
                data={"condition": "EC", "min_duration_s": "120"},
                timeout=60,
            )
        assert bc.status_code == 200
        assert bc.headers["content-type"].startswith("text/csv")
        assert "filename,status,error_code" in bc.text
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
