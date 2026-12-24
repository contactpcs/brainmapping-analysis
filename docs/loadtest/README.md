# qEEG load tests (k6)

Repeats the tests behind [../k6-performance-report.md](../k6-performance-report.md) on any machine. Local only: it starts its own server on `127.0.0.1` with a throwaway SQLite file. **Do not point it at staging or production.**

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate          # Python 3.12 or 3.13
pip install -r requirements.txt fastapi uvicorn python-multipart psutil
# install k6: https://grafana.com/docs/k6/latest/set-up/install-k6/
export EDF_DIR=/path/to/your/edf/recordings                   # real .edf files (not in the repo)
export WORK=~/qeeg-loadtest                                   # optional: fixtures, results, throwaway DB (default shown)
# optional: PY=/path/to/python  K6=/path/to/k6  PORT=8000
```

All scripts read their settings from [scripts/env.sh](scripts/env.sh). Nothing is hardcoded to one machine.

## Run, in order

```bash
cd docs/loadtest/scripts
python mkfx.py                 # 1. build 300 s / 900 s / 1800 s fixtures from your real files (+ empty and corrupt files)
./step0_all.sh                 # 2. single-request timings, no server (RUNS=5 per fixture and mode; about 10 min)
./chain.sh                     # 3. throughput at saturation, 1/2/4/6/8 workers, ICA, 30-min file (about 30 min)
                               #    more cores than 4? WORKERS="1 2 4 8 12" ./chain.sh
./stepup.sh 1 6 '[{"target":6,"duration":"2m"},{"target":12,"duration":"2m"},{"target":24,"duration":"2m"}]'
                               # 4. ramping arrival rate for 1 worker; targets from ~30% to ~150% of step 3's rate
SOAK_DUR=30m ./chain2.sh       # 5. soak + health probe + bad-input flood (default 6m; use 30-60m for a real soak)
```

Quick check that everything works: `DUR=10s WORKERS="1" ./chain.sh`.

Results land in `$WORK/results`: `step0.jsonl`, `k6_*.json` (k6 summaries), `k6_*.txt`, `sample_*.jsonl` (CPU and RSS every 2 s), `server_*.log`. `analyse.py TAG` prints per-bucket latency for step-up runs.

## Notes

- Each analysis uses one core and one process (the server serialises analyses with a global lock), so **workers = vCPUs** is the sizing variable.
- Do not run anything else heavy on the machine during a test; k6 and the server share its CPU. Note the machine's CPU model, core count and any background load next to your results.
- On EC2, check that a burstable instance (t-series) keeps a positive CPU credit balance.
- Wait for each test to finish; the scripts stop the server and delete the throwaway DB themselves.
- Do not recommend an instance size from one run.
