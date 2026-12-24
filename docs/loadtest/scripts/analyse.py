"""Summarise a step-up run per time bucket. Usage: python analyse.py TAG [BUCKET_SECONDS]   (reads RES/k6_TAG.points.json)"""
import collections, json, os, statistics as st, sys
from datetime import datetime
RES = os.environ.get("RES") or os.path.join(os.environ.get("WORK", os.path.expanduser("~/qeeg-loadtest")), "results")
tag = sys.argv[1]; bucket = int(sys.argv[2]) if len(sys.argv) > 2 else 60
pts, t0 = [], None
for l in open(os.path.join(RES, f"k6_{tag}.points.json")):
    d = json.loads(l)
    if d.get("type") != "Point" or d["metric"] != "http_req_duration": continue
    t = datetime.fromisoformat(d["data"]["time"]).timestamp(); t0 = t if t0 is None else min(t0, t)
    pts.append((t, d["data"]["value"] / 1000, d["data"]["tags"].get("status")))
rows = collections.defaultdict(list)
for t, v, s in pts: rows[int((t - t0) // bucket)].append((v, s))
print("bucket | n | ok | non200 | med s | p95 s | max s")
for b in sorted(rows):
    d = sorted(x for x, _ in rows[b]); ok = sum(1 for _, s in rows[b] if s == "200")
    print(f"{b:>6} | {len(d):>3} | {ok:>3} | {len(d)-ok:>2} | {st.median(d):6.1f} | {d[max(int(len(d)*.95)-1,0)]:6.1f} | {d[-1]:6.1f}")
