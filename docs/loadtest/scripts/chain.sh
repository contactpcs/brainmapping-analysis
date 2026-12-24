#!/bin/bash
# Saturation tests: closed loop, VUs = 3 x workers. Override: DUR=2m, WORKERS="1 2 4 6 8" (add more if you have more cores).
source "$(dirname "$0")/env.sh"; DUR="${DUR:-2m}"; WORKERS="${WORKERS:-1 2 4 6 8}"
run() { # tag workers vus file repair
  start_server $2 $1 || return 1
  "$K6" run -q --summary-export "$RES/k6_$1.json" --env BASE=$BASE --env FX="$FX" --env VUS=$3 --env FILE=$4 --env REPAIR=$5 --env DUR=$DUR "$SCRIPTS/sat.js" > "$RES/k6_$1.txt" 2>&1
  stop_server
}
for w in $WORKERS; do run sat_w$w $w $((3*w)) m none; done
run satica_w1 1 3 m ica
run satica_w4 4 12 m ica
run satxl_w1 1 2 xl none
run satxl_w4 4 8 xl none
echo done > "$RES/chain.done"
