# qEEG prototype: load test report and minimum EC2/ECS sizing

Branch `feature/qeeg-prototype` @ d41612a (server reports pipeline 0.7.0) · tested 2026-12-24
Plan: [k6-performance-test-plan.md](k6-performance-test-plan.md) · scripts and raw results: [loadtest/](loadtest/)

## 1. Answer: minimum configuration

**Rule of thumb: one analysis worker = 1 vCPU + 2 GB RAM.** Run one single-process worker per vCPU, not several threads in one process.

| Tier | Config | Use when |
|---|---|---|
| **Minimum (start here)** | **2 vCPU / 4 GiB**, e.g. `c7i.large` (EC2) or **2 ECS tasks of 1 vCPU / 2 GB each** (Fargate) | Recordings up to ~15 min, no ICA or occasional ICA, up to about a few dozen analyses per hour |
| **Recommended for production** | **4 vCPU / 16 GiB**, e.g. `m7i.xlarge`, running **3 workers** and leaving 1 vCPU for the OS, PDF generation and the DB | Recordings up to 30 min, ICA enabled, headroom for bursts |
| **Not enough** | 1 vCPU, or anything under 4 GiB | A 30-min recording alone peaks near 1 GB; two in flight plus the OS exceed 2 GiB |

Also needed: **20 GB gp3 disk** (uploads go to `/tmp` while queued) and, in production, **Postgres/RDS instead of the built-in SQLite file** (see section 5).

How the numbers were reached:

- **CPU:** every analysis uses exactly one core (CPU time = wall time in all 46 Step 0 runs). More vCPUs than workers sit idle.
- **Memory per worker:** about 0.6 GB (5-min file), 0.9–1.3 GB (30-min file), more while uploads queue. Hence 2 GB per worker.
- **Throughput:** measured in section 3. The minimum tier sustains tens of 5-minute analyses per minute on this laptop, far above any realistic clinic arrival rate. It is sized for latency and memory, not volume.

**Caveat on absolute numbers.** All tests ran on a laptop (i5-1035G1: 4 cores / 8 threads, 1.0 GHz base, thermally limited) that was also running the desktop and k6. Per-core speed on a current EC2 core should be similar or better, so treat the throughput numbers as conservative. Re-run `docs/loadtest/scripts` on the chosen instance to confirm before launch (about 30 minutes).

## 2. What was tested

- **Target:** the prototype's own FastAPI server (`demo/server.py`, uvicorn), analysing uploads with `POST /api/analyze`. Local only; no AWS, staging or prod was touched.
- **Data:** your 20 real EDF recordings (21 ch, 500 Hz; `_1` files about 182 s, `_2` files about 62 s). Because clinical recordings are longer, I also built 300 s, 900 s and 1800 s files by joining the real recordings end to end. Numbers for those are therefore real signal at realistic length, but not distinct patients.
- **Settings:** `min_duration=60` (your files are below the clinical 240 s default), `artifact_repair=none` unless stated, `ica` where stated.
- **Tools:** k6 v2.4.0 for the HTTP load; `psutil` sampling CPU and RSS every 2 s; a headless run of the pipeline for single-request timings.

## 3. Results

### 3.1 Single-request service time (no server, no load)

| Recording | No ICA (median, 5 runs) | With ICA | Peak RAM |
|---|---|---|---|
| 62 s (real) | 0.37 s | 1.5 s | 150 MB |
| 182 s (real) | 1.2 s | 3.0 s | 200 MB |
| 300 s | 3.0 s | 7.1 s | 250 MB |
| 900 s | 8.8 s | 21.5 s | 530 MB |
| 1800 s | 19.1 s | 38.2 s | 920 MB |

Service time grows about linearly with duration (about 0.6 s per minute of EEG without ICA, 1.3 s with ICA). ICA costs about 2×. All 20 real files ran: 19 passed; `Subject01_2` (62 s) failed quality with only 52 s of clean data, which is the pipeline working as designed.

### 3.2 Throughput at saturation (closed loop, 2 min, 5-min recording, no ICA)

| Workers | Completed per minute | Median latency | p95 | Errors |
|---|---|---|---|---|
| 1 | 33 | 5.6 s | 6.0 s | 0 |
| 2 | 49 | 5.9 s | 13 s | 0 |
| 4 | 60 | 10 s | 22 s | 0 |
| 6 | 68 | 10 s | 65 s | 0 |
| 8 | 64 | 26 s | 54 s | 0 |

Throughput stops growing at about 4–6 workers because this laptop has 4 physical cores. Beyond one worker per physical core, workers only add queueing. Peak RSS: 0.55 GB (1 worker), 1.1 GB (2), 2.1 GB (4), 3.1 GB (6), 4.1 GB (8).

The first step-up test (arrival-rate ramp) put the 1-worker knee at about 21/min, versus 33/min here. Single-core speed on this laptop varies with thermals, so plan on the lower figure.

| Scenario (1 / 4 workers) | Completed per minute | Peak RSS |
|---|---|---|
| 5-min, ICA on | 17.5 / 28 | 0.56 / 2.1 GB |
| 30-min, no ICA | 6 / 12 | 1.3 / 4.3 GB |

### 3.3 Step-up under rising arrival rate (5-min file, no ICA)

Latency is flat, then climbs sharply once arrivals exceed capacity. Errors stayed at 0; overload shows up as waiting, not failures.

| Workers | Flat (median ~3–4 s) up to | Degraded at | Worst p95 |
|---|---|---|---|
| 1 | about 18 per min | 24–30 per min | 35 s |
| 2 | about 24 per min | 36–48 per min | 46 s |
| 4 | about 60 per min | 90–120 per min | 77 s |

### 3.4 Soak (6 min, 2 workers, 34 per minute, about 70% of saturation)

- 199 requests, 0 errors, median 2.5 s but **p95 21 s, max 38 s**.
- `/api/health` stayed responsive throughout: median 3 ms, p95 14 ms, max 165 ms (1,800 probes).
- **RSS grew from about 810 MB to about 1,480 MB over the 6 minutes.** Not conclusive: queue depth was also rising, and 6 minutes is too short to separate a leak from queueing. It needs a 30–60 minute soak at a stable rate on the target instance.

### 3.5 Invalid input

A wrong extension, an empty file and a truncated EDF are rejected in 4–44 ms individually (HTTP 415/422). The k6 flood of 300 such requests ran straight after the soak and showed median 5.7 s, but that run is not clean: it followed the soak while abandoned requests were likely still draining. Treat it as inconclusive.

## 4. What this means for sizing

| Question | Answer |
|---|---|
| CPU needed | 1 vCPU per concurrent analysis. Fewer vCPUs than workers means queueing. |
| Is more RAM or CPU the bottleneck? | CPU for throughput; RAM only for 30-min recordings and queued uploads. |
| Worker count | One worker per physical core (about one per vCPU on EC2 at most), leaving about 1 vCPU free. |
| Latency target (my assumption: 60 s, no ICA, 5-min file) | Met comfortably below saturation: about 3 s service time. |
| When to scale out | Add instances or ECS tasks when queue wait (latency minus about 3 s) exceeds a few seconds, or CPU stays above 70%. |

On ECS/Fargate the clean mapping is **one task = one worker = 1 vCPU / 2 GB**, scaled on request count or CPU, instead of several workers inside one container.

## 5. Findings to raise with the developers

1. **The global `_PIPELINE_LOCK` serialises analyses inside each process.** Capacity comes only from multiple processes. This is the main reason for the sizing rule above.
2. **Multi-worker uvicorn balances badly.** Workers share a socket, so a busy worker still accepts new uploads and queues them behind its lock while another worker may be idle. The soak at about 70% utilisation still produced p95 21 s. This is inferred from the code and the latency pattern, not proven. In production use a load balancer with least-outstanding-requests across single-worker tasks, or a queue (the existing `worker.py` is already queue-shaped).
3. **Abandoned requests probably keep running.** A client that disconnects while queued still has its upload analysed. Not proven, but consistent with section 3.5. Add a request timeout and cancel on disconnect.
4. **No upload size limit or request timeout** on `/api/analyze`.
5. **Preview cache is per process** (8 entries, 30 min). With several workers, `/api/waveforms/{id}` can hit a different worker and return 404. Use a shared store or sticky routing.
6. **SQLite single connection** for visits. With several workers writing one file this will contend. Use Postgres/RDS in production. I did not load-test visit writes, PDF generation or `/api/batch`.
7. **Possible memory growth** during the soak (section 3.4). Needs a longer test.

## 6. Not covered, and why

- Longer soak (30–60 min), spike test, mixed load with PDF and visit writes, and `/api/batch` starvation: not run. The plan covers them; I stopped at the throughput, memory and soak results above to give you sizing quickly.
- ICA on real data was measured only on joined real recordings; ICA timing depends on signal content.
- Real EC2 per-core speed and network: laptop only.
- Clinical 240 s minimum duration: your files are shorter, so I used 60 s. Results for 300 s and longer use the joined files.

## 7. How to reproduce

`docs/loadtest/scripts/`: `mkfx.py` builds the long fixtures from your EDFs; `step0.py` is the single-run timer; `chain.sh` and `chain2.sh` run the k6 saturation and soak tests; `analyse.py` summarises step-up runs. Paths inside them point to this machine's scratch folder; edit the `S=` lines before reuse. Raw k6 summaries and Step 0 results are in `docs/loadtest/raw/`.
