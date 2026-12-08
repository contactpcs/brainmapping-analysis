# Brain Mapping Analysis

A small web app that takes an EEG recording and produces brain mapping reports. It is built with FastAPI and [MNE-Python](https://mne.tools).

## What it does

Upload a `.nedf` or `.edf` file. The app then:

1. Plots the raw and filtered EEG.
2. Splits the signal into independent components (ICA) and estimates where each one comes from.
3. Draws scalp maps of power by frequency band.
4. Builds the reports.

| Report | File |
|---|---|
| EEG analysis | `EEG_Report.docx` |
| Brain function connectivity | `BrainFunctionConnectivity_Report.pdf` |

Each upload gets its own folder under `results/`.

## Setup

You need Python 3 (tested with 3.12).

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

Start the server from the repository root:

```bash
python -m uvicorn app:app --port 8000
```

Open <http://127.0.0.1:8000>, choose a file and click **Upload & Analyze**.

## How long it takes

The first analysis downloads the `fsaverage` head template and builds a head model from it. Both are kept in `~/mne_data` (about 1.2 GB) and reused.

On a 4-core laptop, a 15-minute recording took about 8 minutes, including building the head model. The component step is the longest.

To rebuild the head model, delete `anava-ico4-bem-sol-mne*.pkl` from the `fsaverage/bem` folder inside `~/mne_data`.

## Limitations

- **Source coordinates are not precise.** Very small numerical differences can move a component's estimated location by more than 10 mm. Installing `numba`, or changing library versions or machines, may change them. Have them reviewed by someone who knows EEG source fitting before using them clinically.
- **No PDF of the EEG report on Linux.** `docx2pdf` needs Microsoft Word, so you get the `.docx` file and a warning.
- **No Brain Indicators report by default.** Its 3D plot needs a 3D backend that `requirements.txt` does not install. The app shows a warning and carries on.
- **Local use only.** There is no login, and uploads are not checked beyond the file extension. Do not expose the server to a network.
- **One analysis at a time.** Further uploads wait in a queue. Job status is held in memory, so restarting the server loses it.

## Patient data

EEG recordings and reports are patient data. Do not commit them. New files under `results/` are ignored by Git.

## Files

| Path | Purpose |
|---|---|
| `app.py` | Web server and job queue |
| `static/index.html` | Upload page |
| `eeg_report_script.py` | Analysis and report generation |
| `*.ipynb` | Exploratory notebooks |
| `materials and icons/` | Icons, fonts and notes |
