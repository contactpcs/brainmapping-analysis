#!/bin/bash
# Soak with a concurrent health probe, then the bad-input flood. Override: SOAK_WORKERS=2 SOAK_RATE=34 (analyses/min, ~70% of saturation) SOAK_DUR=6m (use 30m-60m for a real soak)
source "$(dirname "$0")/env.sh"; SOAK_WORKERS="${SOAK_WORKERS:-2}"; SOAK_RATE="${SOAK_RATE:-34}"; SOAK_DUR="${SOAK_DUR:-6m}"
start_server $SOAK_WORKERS soak || exit 1
"$K6" run -q --summary-export "$RES/k6_health_soak.json" --env BASE=$BASE --env DUR=$SOAK_DUR "$SCRIPTS/health.js" > "$RES/k6_health_soak.txt" 2>&1 &
HEALTH_PID=$!
"$K6" run -q --out json="$RES/k6_soak.points.json" --summary-export "$RES/k6_soak.json" --env BASE=$BASE --env FX="$FX" --env FILE=m --env REPAIR=none --env START=$SOAK_RATE \
  --env STAGES="[{\"target\":$SOAK_RATE,\"duration\":\"$SOAK_DUR\"}]" "$SCRIPTS/analyze.js" > "$RES/k6_soak.txt" 2>&1
wait $HEALTH_PID          # waits for the health probe only, not the sampler
sleep 60                  # let abandoned/queued requests drain, or the next test is contaminated
"$K6" run -q --summary-export "$RES/k6_bad.json" --env BASE=$BASE --env FX="$FX" "$SCRIPTS/bad.js" > "$RES/k6_bad.txt" 2>&1
stop_server
echo done > "$RES/chain2.done"
