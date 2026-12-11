# anava-qeeg-prototype

Deterministic qEEG analysis for ANAVA Insight (pipeline `0.2.0`): plain signal processing, no machine-learning classifiers.
**For research and wellness use. Not a diagnosis. The treating doctor decides.**

## Install (Python 3.13)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Installs `mne`, `numpy`, `scipy`, `scikit-learn` (FastICA backend only), `threadpoolctl`, `pytest`, `edfio` (test fixtures).

## Run

```powershell
python run_cli.py --input recording.edf --condition EC --visit baseline --output result.json
python -m pytest
```

`--condition` is `EC` or `EO`; `--visit` is `baseline` or `followup`; `--reference stats.json` is optional (format in `qeeg/scoring.py`).
Exit code: `0` done, `2` failed quality (reason in the JSON), `1` file or usage error.
From Python: `from qeeg import run_pipeline`.

**Research overrides (not for clinical use).** Clinical runs must keep the defaults, `standard_1020` and `240` s.

```powershell
python run_cli.py --input clip.edf --condition EC --visit baseline --output result.json --montage-mode research_1010 --min-duration 60
```

- `--montage-mode research_1010`: 19-channel Enobio 10-10 set (AF3, AF4, FC5, FC6 in place of Fp1, Fp2, T7, T8). AF3/AF4 serve as the blink proxy.
- `--min-duration`: minimum length in seconds, 60 or more. The 60 s clean-data rule still applies.

Both settings are written to the result JSON. Do not score research results against a clinical (10-20) reference: the channel sets and average reference differ.

Input (defaults): `.edf`/`.bdf` with the 19 standard 10-20 channels (T3/T4/T5/T6 accepted) and at least 4 minutes; other channels are dropped.
A recording fails with more than 3 bad channels or less than 60 s of clean data.
A channel is bad if it is flat (std < 0.5 µV, or over half the windows < 1 µV peak-to-peak), noisy (median window std > 100 µV, or over half the windows > 150 µV peak-to-peak) spiking (over 20% of windows > 500 µV peak-to-peak) or popping (over 15% of windows above the larger of 100 µV and 4 × the cap's median window peak-to-peak). The blink pair (Fp1/Fp2, or AF3/AF4 in research mode) skips only this last rule, so blinks reach ICA; intermittent pops under 500 µV on those two channels are therefore not caught.
A passing result lists cautions in the `warnings` field of the JSON (also printed by the CLI): interpolated channels (naming the measures computed from them), and epoch retention below 60%. With an average reference, an interpolated channel can still shift other measures slightly. It is `[]` when there is nothing to report.
The bad-channel thresholds are an engineering refinement of the initial PRD draft and should be reviewed with the clinical team.

## The 5 measures

| Key | Calculation | Meaning |
|---|---|---|
| `frontal_alpha_asymmetry` | ln(alpha F4) − ln(alpha F3) | Left/right frontal balance; linked to depression in research |
| `theta_alpha_ratio` | mean theta ÷ mean alpha over Fz, F3, F4 | Slowing and low arousal |
| `posterior_relative_alpha` | alpha ÷ 1–30 Hz power, mean of O1, O2, Pz | Basic resting rhythm |
| `frontal_relative_beta` | beta ÷ 1–30 Hz power, mean of F3, F4, Fz | Linked to anxiety and over-arousal |
| `peak_alpha_frequency` | highest point 7–13 Hz in the O1/O2/Pz spectrum (Hz) | Linked to treatment response in some studies |

Bands: theta 4–8, alpha 8–13, beta 13–30 Hz. z-scores and bands appear only with a reference of n ≥ 10.

## Known limits

- **Departure from the spec:** bad channels are judged on a 1–40 Hz copy in 2 s windows, with no kurtosis rule (it flagged healthy channels over blinks and single transients). Thresholds are in `qeeg/config.py`.
- Large, frequent blinks (over 150 µV in more than half of the 2 s windows, most likely with eyes open) still mark the blink pair bad under the chronic-noise rule, so it is interpolated before ICA. The result then carries an interpolation warning, or fails if more than 3 channels are bad.
- Blink detection (z > 3 on Fp1/Fp2) can miss blinks spread over several ICA components. It has been tested on synthetic blinks only; check the "removed" count in `processing_log`.
- Measures are defined for eyes-closed data. One file is one condition; it is not split into EC and EO.
- Peak alpha frequency has 0.5 Hz resolution and is reported even without a clear alpha peak. Delta starts at the 1 Hz filter edge.
- Bit-identical output holds for the same machine and the pinned versions; a different CPU or library may differ in the last digits.
- The PRD names a Python 3.11 service container, but the pinned NumPy needs Python 3.12 or later.
- Not yet validated: a DIMHANS export, a full-length real recording, and the band cut-offs (awaiting neurophysiologist sign-off).
