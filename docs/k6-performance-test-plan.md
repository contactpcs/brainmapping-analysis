# qEEG prototype — k6 performance test plan (EC2 sizing)

Branch `feature/qeeg-prototype` @ d41612a · pipeline 0.3.0 · written 2026-12-24

**Goal:** find the smallest EC2 instance (and process count) that meets the latency and throughput targets for qEEG analysis.
**Not a goal:** clinical accuracy (covered by `pytest`).

## 1. What the code tells us

| Finding | Where | Consequence for the test |
|---|---|---|
| Every analysis runs under one global `threading.Lock` (`_PIPELINE_LOCK`) | `demo/server.py:43,89`, also `/batch` at `:909` | One uvicorn process analyses **one recording at a time**. Extra vCPUs do nothing for a single process. Capacity scales by **processes**, not threads or cores. |
| BLAS pinned to 1 thread (`threadpool_limits(limits=1)`, `OMP_NUM_THREADS=1`) | `qeeg/__init__.py`, `Dockerfile` | Each analysis is single-core. Size as: 1 worker process ≈ 1 vCPU + its RAM. |
| Upload is copied to a temp file, no size limit, then queued behind the lock | `demo/server.py:133-170` | Waiting requests hold disk and an open connection. Expect queue growth, not rejection. |
| `/api/analyze` default is `artifact_repair=none`; `ica` / `autoreject` are optional | `qeeg/__init__.py` | ICA is the expensive path (`ICA_MAX_ITER=500`). Test both. |
| Analysis result includes full PSD (19 ch × freqs, ×3 encodings) | `qeeg/__init__.py` | Large JSON responses: measure payload size and serialization time. |
| `WaveformPreviewCache`: 8 entries, 1800 s TTL, in memory | `qeeg/config.py:137-138` | Bounded memory, but entries are evicted under load, so `/api/waveforms/{id}` can 404. A real signal, not an error. |
| Visits stored in one SQLite connection (`check_same_thread=False`) | `qeeg/storage.py:151` | Writes serialise. Test `POST /patients/{id}/visits` separately. Note for production (RDS/Postgres). |
| PDF via reportlab + matplotlib in threadpool, **not** under the lock | `/api/report/pdf` | Runs concurrently with analysis and competes for CPU. Test mixed load. |
| Server binds `127.0.0.1:8000`, single worker (`uvicorn.run`) | `demo/server.py:935` | For tests run `uvicorn demo.server:app --host 0.0.0.0 --workers N` or N containers behind a proxy. |

## 2. Endpoints under test

| Endpoint | Cost class | Test |
|---|---|---|
| `GET /api/health` | trivial | baseline / liveness; proves the server stays responsive while the lock is held |
| `POST /api/analyze` (multipart EDF) | **heavy, CPU + RAM** | main capacity test |
| `GET /api/waveforms/{id}` | light, memory | follows analyze; cache eviction behaviour |
| `POST /patients/{id}/visits` (multipart) | heavy + SQLite write | longitudinal flow |
| `GET /patients`, `GET /patients/{id}/visits`, `GET /visits/{id}` | light, SQLite read | read concurrency during writes |
| `POST /api/compare` | medium | JSON mode (cheap) and two-file mode (2× analysis) |
| `POST /api/report/pdf` | medium, CPU | mixed-load interference |
| `POST /api/batch` | heavy, holds lock for whole batch | single run; confirm it starves `/api/analyze` |

## 3. Test data (build first)

k6 cannot generate EEG, so create fixtures once and load them with `open(path, 'b')` in the init context.

Use `tests/conftest.py` (`make_raw`, edfio writers) to write EDF files:

| Fixture | Duration | Channels / rate | Purpose |
|---|---|---|---|
| `s_240s.edf` | 240 s (clinical minimum) | 19 ch, 250 Hz | lower bound |
| `m_300s.edf` | 300 s | 19 ch + aux, 500 Hz | **typical** (conftest default) |
| `l_900s.edf` | 15 min | 32 ch, 500 Hz | upper realistic |
| `xl_1800s.edf` | 30 min | 64 ch, 1000 Hz | worst case, memory ceiling |
| `bad_short.edf` | 30 s | 19 ch | expected 422, must fail fast |
| `bad_missing_ch.edf` | 300 s | channel removed | expected 422 |
| `empty.edf` | 0 bytes | n/a | expected 422 |

**Replace with 2-3 real DIMHANS/Enobio exports before sign-off.** Synthetic data may converge ICA faster or slower than real data, so ICA timings from synthetic files are only indicative.

## 4. Step 0: single-request baseline (no k6)

Do this first. All later numbers depend on it.

For each fixture × `artifact_repair ∈ {none, ica}`, run `run_cli.py` 5 times on the candidate instance. Record:
- **S** = wall-clock service time (median, p95)
- peak RSS (`/usr/bin/time -v`)
- CPU time vs wall time (confirms single-core)

Capacity model (single process): max throughput ≈ 1 / S. With N processes: ≈ N / S.
Example (placeholder, fill in after measuring): S = 20 s → 3 analyses/min/process.

## 5. k6 scenarios

Use **open-model executors** (`constant-arrival-rate`, `ramping-arrival-rate`) for uploads. Closed-model VUs hide queueing because a slow server throttles its own load. Use `ramping-vus` only for the read-only endpoints.

| # | Scenario | Executor | Load | Duration | Question answered |
|---|---|---|---|---|---|
| A | Smoke | 1 VU | 1 × each endpoint | 1 min | fixtures and script are valid |
| B | Baseline latency | `constant-arrival-rate` | 1 analyze / (2×S) | 10 min | latency with zero queueing; should match Step 0 |
| C | **Step-up throughput** | `ramping-arrival-rate` | start at 0.25×(N/S), +25% every 5 min until failure | ~30 min | knee: arrival rate where p95 and queue explode |
| D | Soak at 70% of knee | `constant-arrival-rate` | 0.7 × knee | 60 min | memory leaks, temp-dir leaks, preview-cache churn, SQLite growth |
| E | Spike | `ramping-arrival-rate` | 0 → 3× knee in 30 s, hold 2 min, back to 0 | 10 min | recovery; does the queue drain; connection timeouts |
| F | Mixed realistic | multiple scenarios | 70% analyze (none) / 10% analyze (ica) / 10% visits write / 10% PDF + reads | 20 min | interference (PDF vs analysis), SQLite contention |
| G | Lock starvation | 1 batch + steady analyze | `/api/batch` of 20 files while analyze runs | 10 min | confirms batch blocks interactive users |
| H | Large-file memory | 1-2 VUs | `xl_1800s.edf` only | 10 min | peak RSS → minimum instance RAM |
| I | Bad input | `constant-arrival-rate` | 5/s of invalid files | 3 min | wrong-extension and empty files return before the lock (should be fast); short or missing-channel files go through the lock like any analysis, so a flood of them can still queue behind real work |

Run C and E against **N = 1, 2, 4 workers** on the same instance to find how throughput scales per process.

## 6. Metrics and thresholds

k6 measures the client side only. Record the server side in parallel (CloudWatch agent or `pidstat`/`vmstat` every 5 s): CPU per process, RSS, `iowait`, disk used in `/tmp`, open fds, EBS burst balance.

**Proposed targets (confirm with product, these are assumptions):**

| Metric | Target |
|---|---|
| `/api/analyze` end-to-end p95 (upload + queue + analysis), typical file, no ICA | < 60 s |
| Same, with ICA | < 180 s |
| Error rate (5xx, timeouts) | < 1% |
| Expected 422s | reported separately, not counted as failures |
| `/api/health` p95 during load | < 500 ms |
| Read endpoints p95 | < 300 ms |
| Peak memory | < 75% of instance RAM |
| `/tmp` after a soak | returns to baseline (no leaked `anava_demo_*`) |

k6 script outline (custom `Trend`s per scenario, `http_req_failed` excluded for 422):

```js
import http from 'k6/http';
import { check } from 'k6';
import { Trend } from 'k6/metrics';

const FILE_M = open('./fixtures/m_300s.edf', 'b');
const analyzeMs = new Trend('analyze_ms', true);

export const options = {
  scenarios: {
    analyze_stepup: {
      executor: 'ramping-arrival-rate',
      startRate: 1, timeUnit: '1m', preAllocatedVUs: 50, maxVUs: 200,
      stages: [{ target: 2, duration: '5m' }, { target: 4, duration: '5m' }, { target: 6, duration: '5m' } /* ... */],
    },
  },
  thresholds: {
    analyze_ms: ['p(95)<60000'],
    'http_req_failed{expected_status:200}': ['rate<0.01'],
    checks: ['rate>0.99'],
  },
};

export default function () {
  const res = http.post(`${__ENV.BASE}/api/analyze`, {
    file: http.file(FILE_M, 'rec.edf', 'application/octet-stream'),
    min_duration: '120', condition: 'EC', visit: 'baseline', artifact_repair: 'none',
  }, { timeout: '300s', tags: { expected_status: '200' } });
  analyzeMs.add(res.timings.duration);
  check(res, { 'status 200': (r) => r.status === 200, 'has result': (r) => r.json('result.status') === 'done' });
}
```

(`min_duration` must be >= `MIN_DURATION_FLOOR_SEC`; check `/api/health`.)

## 7. Environment

- Run k6 from a **separate** EC2 instance in the same VPC/AZ, so it doesn't steal CPU and network isn't the bottleneck. Check that the k6 box is not saturated (upload of 100+ MB files at high rate needs bandwidth).
- Test target in a **new throwaway** staging stack or standalone instance, not shared staging or prod. Use synthetic patient IDs (`LOAD-0001`) and a fresh `ANAVA_DB_PATH`. Delete after.
- Same Docker image (`python:3.13-slim`) as planned for production. Note that the Dockerfile `ENTRYPOINT` is the CLI; the HTTP server needs `uvicorn demo.server:app`.
- Use gp3 EBS (not instance store assumptions). Temp upload files hit `/tmp`.
- Fix instance clock/turbo behaviour: burstable `t3/t4g` credits distort long tests. Check `CPUCreditBalance`; prefer non-burstable for the real sizing run.

## 8. Instance candidates (compare, then choose)

Test the same N-worker config on each; pick the cheapest that meets section 6 at the target load with 30% headroom.

| Candidate | Why |
|---|---|
| `c7i.xlarge` (4 vCPU / 8 GB) | compute-optimised, 1 worker per vCPU |
| `c7i.2xlarge` (8 vCPU / 16 GB) | if xl files need more RAM per worker |
| `m7i.xlarge` (4 vCPU / 16 GB) | if memory, not CPU, is the limit |
| `c7g.xlarge` (Graviton) | cheaper; only if all wheels (numpy/scipy/mne/sklearn) install and results match x86 |

Also check **determinism on the chosen instance**: `tests/test_determinism.py` must pass (the pipeline promises bit-identical output).

## 9. Deliverable

A short report with:
1. Step 0 table (S and RSS per fixture and mode)
2. Knee (analyses/min) per instance type × workers
3. p50/p95/p99, error rate, peak CPU/RSS for each scenario
4. Recommendation: instance type, worker count, max concurrent file size, and a scale-out trigger (e.g. queue depth or CPU)

## 10. Findings to raise with the dev team (found while reading, not performance results yet)

- **The global lock makes the HTTP demo unsuitable as the production topology.** A queue worker (`worker.py` is already queue-shaped) with N processes or containers, autoscaled on queue depth, would use cores properly and avoid holding upload connections open.
- No upload size limit and no request timeout on `/api/analyze`.
- SQLite is fine for the demo, but concurrent writers need Postgres in production.
- `/api/batch` holds the lock for the entire batch.
