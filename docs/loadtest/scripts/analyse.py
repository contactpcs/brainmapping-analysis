import json, sys, collections, statistics as st
tag=sys.argv[1]; bucket=int(sys.argv[2]) if len(sys.argv)>2 else 60
pts=[]; t0=None
for l in open(f"/tmp/claude-1000/s/053495260609/scratchpad/results/k6_{tag}.points.json"):
    d=json.loads(l)
    if d.get("type")!="Point": continue
    m=d["metric"]; 
    if m not in ("http_req_duration","http_reqs"): continue
    from datetime import datetime
    t=datetime.fromisoformat(d["data"]["time"]).timestamp()
    t0=t if t0 is None else min(t0,t)
    pts.append((t,m,d["data"]["value"],d["data"]["tags"].get("status")))
rows=collections.defaultdict(list); sent=collections.Counter()
for t,m,v,s in pts:
    b=int((t-t0)//bucket)
    if m=="http_req_duration": rows[b].append((v/1000,s))
print("min | n done | ok | non200 | med s | p95 s | max s")
for b in sorted(rows):
    d=[x for x,s in rows[b]]; ok=sum(1 for x,s in rows[b] if s=="200"); d.sort()
    print(f"{b:>3} | {len(d):>3} | {ok:>3} | {len(d)-ok:>2} | {st.median(d):7.1f} | {d[int(len(d)*.95)-1 if len(d)>1 else 0]:7.1f} | {d[-1]:7.1f}")
