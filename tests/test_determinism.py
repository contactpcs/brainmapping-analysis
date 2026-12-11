"""Same file in, identical result out."""

import json
import subprocess
import sys
from pathlib import Path

from qeeg import config, run_pipeline

CLI = Path(__file__).resolve().parents[1] / "run_cli.py"
STATS = {"n": 10, "mean": 0.5, "sd": 0.2}
REFERENCE = {
    **{name: STATS for name in config.MEASURES},
    "alpha_rel": {ch: STATS for ch in config.REQUIRED_CHANNELS_1020},
    "theta_rel": {ch: STATS for ch in config.REQUIRED_CHANNELS_1020},
}


def test_same_file_twice_is_identical(edf_path):
    first = run_pipeline(edf_path, reference_stats=REFERENCE)
    second = run_pipeline(edf_path, reference_stats=REFERENCE)
    assert first["status"] == "done"
    assert first.keys() == second.keys()
    for key in first:
        assert first[key] == second[key], key
    assert json.dumps(first) == json.dumps(second)


def test_separate_processes_write_identical_bytes(edf_path, tmp_path):
    outputs = []
    for i in range(2):
        out = tmp_path / f"result{i}.json"
        subprocess.run(
            [sys.executable, str(CLI), "--input", str(edf_path), "--condition", "EC",
             "--visit", "baseline", "--output", str(out)],
            check=True, capture_output=True,
        )
        outputs.append(out.read_bytes())
    assert outputs[0] == outputs[1]
