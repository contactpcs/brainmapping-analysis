#!/bin/bash
# Step 0: single-request timings, no server. Needs fixtures (python mkfx.py) and EDF_DIR for the all-files pass.
source "$(dirname "$0")/env.sh"
: "${EDF_DIR:?set EDF_DIR}"; RUNS="${RUNS:-5}"
: > "$RES/step0.jsonl"; : > "$RES/step0_real.jsonl"
for m in none ica; do for f in real_62s real_182s m_300s l_900s xl_1800s; do
  n=$RUNS; [ $f = xl_1800s ] && n=3
  for i in $(seq 1 $n); do "$PY" "$SCRIPTS/step0.py" "$FX/$f.edf" $m 60 2>/dev/null | tail -1 >> "$RES/step0.jsonl"; done
done; done
for f in "$EDF_DIR"/*.edf; do for m in none ica; do "$PY" "$SCRIPTS/step0.py" "$f" $m 60 2>/dev/null | tail -1 >> "$RES/step0_real.jsonl"; done; done
echo "results in $RES/step0.jsonl and step0_real.jsonl"
