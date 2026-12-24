"""One timed pipeline run in a fresh process. Usage: python step0.py FILE MODE(none|ica) MIN_DURATION  -> one JSON line."""
import json, os, resource, sys, time
sys.path.insert(0, os.environ.get("REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))))
from worker import analyze_eeg_file
f, mode, mind = sys.argv[1], sys.argv[2], float(sys.argv[3])
t = time.perf_counter(); c = time.process_time()
r = analyze_eeg_file(f, min_duration_sec=mind, artifact_repair=mode)
print(json.dumps(dict(file=os.path.basename(f), mode=mode, wall=round(time.perf_counter() - t, 2), cpu=round(time.process_time() - c, 2),
    rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), status=r["status"], quality=r["quality_pct"],
    reason=r["failure_reason"], bytes=len(json.dumps(r)))))
