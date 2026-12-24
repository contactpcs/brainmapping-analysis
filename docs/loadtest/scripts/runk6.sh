#!/bin/bash
# usage: runk6.sh TAG FILE REPAIR START STAGES_JSON
S=/tmp/claude-1000/s/053495260609/scratchpad
$S/k6bin/k6 run -q --out json=$S/results/k6_$1.points.json --summary-export $S/results/k6_$1.json --env BASE=http://127.0.0.1:8000 --env FILE=$2 --env REPAIR=$3 --env START=$4 --env STAGES="$5" $S/k6/analyze.js > $S/results/k6_$1.txt 2>&1
echo done > $S/results/k6_$1.done
