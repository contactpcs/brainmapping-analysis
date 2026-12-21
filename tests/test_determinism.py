"""Same file in, identical result out."""

import json
import subprocess
import sys
from pathlib import Path

from qeeg import config, run_pipeline
from worker import analyze_eeg_file

CLI = Path(__file__).resolve().parents[1] / "run_cli.py"
STATS = {"n": 10, "mean": 0.5, "sd": 0.2}
REFERENCE = {
    "eeg_machine": "Enobio 20",
    "version": "1.0",
    "built_at": "2026-12-15T00:00:00Z",
    "n": 10,
    "measures": {name: dict(STATS) for name in config.MEASURES},
    "channels": {
        ch: {"rel_alpha": dict(STATS), "rel_theta": dict(STATS)}
        for ch in config.REQUIRED_CHANNELS_1020
    },
}


def _strip_timestamp(payload: dict) -> dict:
    copied = json.loads(json.dumps(payload))
    if isinstance(copied.get("provenance"), dict):
        copied["provenance"].pop("timestamp_utc", None)
    return copied


def test_same_file_twice_is_identical(edf_path):
    first = run_pipeline(edf_path, reference_data=REFERENCE)
    second = analyze_eeg_file(edf_path, reference_data=REFERENCE)
    assert first["status"] == "done"
    assert first.keys() == second.keys()
    first_cmp = _strip_timestamp(first)
    second_cmp = _strip_timestamp(second)
    for key in first_cmp:
        assert first_cmp[key] == second_cmp[key], key
    assert json.dumps(first_cmp) == json.dumps(second_cmp)


def test_separate_processes_write_identical_bytes(edf_path, tmp_path):
    outputs = []
    for i in range(2):
        out = tmp_path / f"result{i}.json"
        subprocess.run(
            [
                sys.executable,
                str(CLI),
                "--input",
                str(edf_path),
                "--recording-id",
                "rec-det-001",
                "--condition",
                "EC",
                "--visit",
                "baseline",
                "--output",
                str(out),
            ],
            check=True,
            capture_output=True,
        )
        outputs.append(json.dumps(_strip_timestamp(json.loads(out.read_text(encoding="utf-8")))))
    assert outputs[0] == outputs[1]
