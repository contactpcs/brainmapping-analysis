#!/bin/bash
# Step-up (ramping arrival rate). Usage: stepup.sh WORKERS START_PER_MIN STAGES_JSON [FILE=m] [REPAIR=none]
#   e.g. stepup.sh 1 6 '[{"target":6,"duration":"2m"},{"target":12,"duration":"2m"},{"target":24,"duration":"2m"}]'
# Pick targets from about 30% to about 150% of the saturation throughput you measured with chain.sh.
source "$(dirname "$0")/env.sh"; W=$1; START=$2; STAGES=$3; FILE=${4:-m}; REPAIR=${5:-none}; TAG="stepup_w${W}_${FILE}_${REPAIR}"
start_server $W $TAG || exit 1
"$K6" run -q --out json="$RES/k6_$TAG.points.json" --summary-export "$RES/k6_$TAG.json" --env BASE=$BASE --env FX="$FX" --env FILE=$FILE --env REPAIR=$REPAIR --env START=$START --env STAGES="$STAGES" "$SCRIPTS/analyze.js" > "$RES/k6_$TAG.txt" 2>&1
stop_server
"$PY" "$SCRIPTS/analyse.py" "$TAG" 120
