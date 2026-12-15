# anava-qeeg-prototype

Deterministic qEEG analysis service for ANAVA Insight (pipeline `0.3.0`): plain signal processing, no machine-learning classifiers.
**For research and wellness use. Not a diagnosis. The treating doctor decides.**

## Install (Python 3.13)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Installs pinned `mne`, `numpy`, `scipy`, `scikit-learn` (FastICA backend), `threadpoolctl`, `defusedxml` (NEDF XML header parser), `pytest`, and `edfio`.

## Run (CLI, Worker, and Docker)

```powershell
python run_cli.py --input recording.edf --recording-id rec-001 --condition EC --visit baseline --output result.json
python -m pytest -v
```

- `--recording-id`: optional recording identifier written to `eeg_result` (`null` if omitted).
- `--condition`: `EC` (default) or `EO`; `--visit`: `baseline` (default) or `followup`.
- `--reference-json`: optional healthy-adult reference JSON (`n < 10` reports `"Reference being built"`; `n >= 10` computes Z-scores, bands, and per-channel `z_rel_alpha` / `z_rel_theta`).
- `--montage-mode`: `standard_1020` (clinical default) or `research_1010` (Enobio 20 research recordings only).
- `--min-duration`: minimum recording length in seconds (clinical default `240`, floor `60`).
- Exit codes: `0` done, `2` failed quality (`Re-record needed: ...`), `1` file or usage error.

Headless worker import (no subprocess overhead):

```python
from worker import analyze_eeg_file
result = analyze_eeg_file("recording.edf", recording_id="rec-001", condition="EC", visit="baseline")
```

Container usage (non-root `appuser`, headless execution):

```bash
docker build -t anava-qeeg .
docker run --rm -v /path/to/data:/data anava-qeeg --input /data/recording.edf --output /data/result.json
```

## Input & Quality Rules (PRD Rule R1)

Accepted formats: `.edf`, `.bdf`, and Neuroelectrics `.nedf`. Channel names are normalised case-insensitively (`EEG ` prefix and `-REF`/`-LE`/`-AVG`/`-M1`/`-M2`/`-A1`/`-A2`/`-A1A2` suffixes stripped; legacy `T3`/`T4`/`T5`/`T6` mapped to `T7`/`T8`/`P7`/`P8`). Auxiliary and extra 10-10 channels are dropped before picking the 19 canonical 10-20 channels and computing the common average reference.

Processing steps: resample to `250 Hz`, `50 Hz` FIR notch, `1–40 Hz` FIR band-pass, average reference, seeded FastICA (`random_state=42`) blink removal using `Fp1`/`Fp2`, `2.0 s` non-overlapping epochs rejecting peak-to-peak `> 150 µV`. Recordings fail with `"Re-record needed: ..."` and `null` measures/scores/map values if any canonical channel is missing, duration is below `--min-duration`, bad channels exceed `3`, or clean data is `< 60 s`.

## The 5 Measures & 19-Channel Map

Relative power divides each band power (`delta: 1–4`, `theta: 4–8`, `alpha: 8–13`, `beta: 13–30 Hz`) by total `1–40 Hz` power.

| Key | Calculation | Meaning |
|---|---|---|
| `frontal_alpha_asymmetry` | `ln(alpha F4) - ln(alpha F3)` | Left/right frontal balance |
| `theta_alpha_ratio` | `mean theta / mean alpha` over `Fz, F3, F4` | Slowing and low arousal |
| `alpha_power` | Mean posterior relative alpha (`O1, O2, Pz`) | Basic resting rhythm |
| `beta_power` | Mean frontal relative beta (`F3, F4, Fz`) | Frontal fast activity and arousal |
| `peak_alpha_frequency` | Peak frequency `7–13 Hz` in `O1, O2, Pz` mean PSD | Dominant alpha rhythm (Hz) |

`map_values` provides `rel_alpha` and `rel_theta` (plus `z_rel_alpha` and `z_rel_theta` when `n >= 10`) for all 19 channels.

## Known Limits

- PRD Section 9 drafted a Python 3.11 container, whereas pinned `numpy==2.5.5` / `scipy==1.18.1` / `scikit-learn==1.10.0` require Python `>= 3.12`; `Dockerfile` uses `python:3.13-slim`.
- Bad-channel detection inspects 2 s band-passed windows rather than raw kurtosis so blinks reach ICA; large frequent blinks (>150 µV in >50% of windows) still trigger interpolation.
- Measures are defined for eyes-closed recordings (`EO` logs a note); peak alpha frequency has `0.5 Hz` resolution; a DIMHANS clinical export and neurophysiologist-approved band cut-offs remain to be signed off.
