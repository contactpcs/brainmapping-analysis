# qEEG analysis service: AWS cost estimate for a new ECS deployment

Region **ap-south-1 (Mumbai)** · USD per month · on-demand prices from the AWS public price list (published 2026-12-10) · 730 hours per month, always on  
Sizing source: [k6-performance-report.md](k6-performance-report.md)

## 1. Summary

| Option | Compute | Monthly compute | With new ALB + new small Postgres | Lean (reuse existing ALB and DB) |
|---|---|---|---|---|
| **0. Standalone, Fargate** | 1 task × 1 vCPU / 2 GB (one worker) | **$37.87** | $79.11 | $37.87 |
| **1. Minimum with redundancy, Fargate** | 2 tasks × 1 vCPU / 2 GB | **$75.73** | $116.97 | $75.73 |
| **2. Recommended, Fargate** | 3 tasks × 1 vCPU / 4 GB | **$133.98** | $175.22 | $133.98 |
| **3. Minimum, ECS on EC2** | 1 × `c7i.large` (2 vCPU / 4 GiB) + 20 GB gp3 | **$68.80** | $110.04 | $68.80 |
| **4. Recommended, ECS on EC2** | 1 × `m7i.xlarge` (4 vCPU / 16 GiB) + 20 GB gp3 | **$158.48** | $199.72 | $158.48 |

- **My pick: Option 0 to start** (one task, one worker), **Option 2 for production.** Fargate needs no instance management, and one task is one analysis worker, which is how the service has to scale (the code runs one analysis at a time per process). Option 0 has no redundancy: a crash or deploy means a short outage, and a long recording makes others wait.
- **Option 1** adds a second task for concurrency and resilience, not because one task cannot work. One 2 vCPU task with 2 workers costs the same as Option 1 but is not recommended (uneven load balancing, a per-worker waveform cache, shared SQLite).
- **Cost per analysis is negligible.** A worker costs $0.052 per hour and handles at least 1,260 five-minute analyses per hour, so about **$0.04 per 1,000 analyses** at full use. The bill is the always-on baseline, not volume.
- Add about **$37.87 per month** for each extra 1 vCPU / 2 GB Fargate task.

## 2. Unit prices used (Mumbai, on-demand)

| Item | Price |
|---|---|
| Fargate vCPU (x86) | $0.04256 per vCPU-hour |
| Fargate memory (x86) | $0.004655 per GB-hour |
| Fargate vCPU / memory (ARM, Graviton) | $0.02383 / $0.00261 |
| Fargate ephemeral storage above 20 GB | $0.000127 per GB-hour (the free 20 GB is enough here) |
| EC2 `c7i.large` / `c7i.xlarge` | $0.08925 / $0.1785 per hour |
| EC2 `m7i.large` / `m7i.xlarge` | $0.10605 / $0.2121 per hour |
| EC2 `c7g.large` / `m7g.xlarge` (ARM) | $0.0491 / $0.1166 per hour |
| EBS gp3 | $0.1824 per GB-month |
| Application Load Balancer | $0.0239 per hour + $0.008 per LCU-hour |
| RDS PostgreSQL `db.t4g.micro` / `small`, single-AZ | $0.021 / $0.042 per hour |
| RDS gp3 storage | $0.131 per GB-month |
| Public IPv4 address | $0.005 per hour (standard AWS rate, **not looked up** for this region) |

## 3. Option detail

**Fargate task cost per month** (730 h):

| Task size | x86 | ARM |
|---|---|---|
| 1 vCPU / 2 GB | $37.87 | $21.21 |
| 1 vCPU / 4 GB | $44.66 | $25.02 |

| Option | Calculation |
|---|---|
| 0 | 1 × $37.87 = $37.87 (2 GB fits recordings up to about 15 min; one analysis at a time, about 21–33 five-minute analyses per minute on my laptop; a 30-min file holds the worker for about 19 s. Use 4 GB for 30-min files: $44.66) |
| 1 | 2 × $37.87 = $75.73 (2 GB per task fits recordings up to about 15 min: a 15-min file peaks near 0.5 GB) |
| 2 | 3 × $44.66 = $133.98 (4 GB per task gives room for 30-min recordings, which peak near 1.3 GB under load) |
| 3 | `c7i.large` $65.15 + 20 GB gp3 $3.65 = $68.80. Tight: 2 workers plus the OS in 4 GiB. Use `m7i.large` ($77.42 + $3.65) for long recordings |
| 4 | `m7i.xlarge` $154.83 + $3.65 = $158.48 (3 workers, 1 vCPU left for the OS, PDF generation and the agent) |

**Shared add-ons** (not needed if you reuse the existing ones):

| Add-on | Monthly |
|---|---|
| New ALB (base $17.45 + about 1 LCU $5.84) | $23.29 |
| New RDS Postgres `db.t4g.micro` + 20 GB gp3 | $17.95 (`db.t4g.small`: $33.28) |
| Public IPv4 per address | $3.65 |

The current Render deployment already uses Postgres (the health check reports it), so a Postgres instance is needed. Your existing production RDS could host a separate database for this service at no extra instance cost, but I have not checked its load.

## 4. Ways to cut the bill

| Idea | Saving | Caveat |
|---|---|---|
| **Graviton (ARM) tasks** | about 44% on Fargate (Option 0: $37.87 → $21.21; Option 1: $75.73 → $42.42) | Not tested. The pipeline promises bit-identical output, and that has only been checked on x86. Run `tests/test_determinism.py` on ARM first |
| **Run only in clinic hours** (about 260 h per month) | Option 0: $37.87 → about $13.49; Option 1: $75.73 → about $27 | Needs scheduled scaling, and the first request after a wake-up waits for the task to start |
| **Fargate Spot, Savings Plans** | Typically large, **not priced here** | Spot tasks can be interrupted mid-analysis; Savings Plans need a commitment |
| **Per-job tasks** (queue plus on-demand task per analysis) | Pay only for about 3–10 s per analysis | Needs an architecture change. Worth it only if volume stays very low |

## 5. Not included

- **CloudWatch Logs, ECR image storage, data transfer out, NAT gateway traffic:** not priced. Volumes are small: each analysis returns about 70 KB of JSON and a PDF is about 380 KB, so 10,000 analyses per month is about 4.5 GB out, inside the free 100 GB. If tasks run in private subnets, the existing NAT gateway can be shared.
- **GST and taxes**, support plan, and any reserved or committed discounts.
- **INR conversion:** all figures are USD.

## 6. Assumptions to check

- Always-on, single environment (no separate staging). A staging copy at Option 0 size adds about $38 (Option 1: $76).
- Sizing comes from laptop tests (see the performance report). Re-run on the chosen task size before launch. If real per-core speed is lower, add tasks.
- Prices change. Re-check the AWS Pricing Calculator before committing a budget.
