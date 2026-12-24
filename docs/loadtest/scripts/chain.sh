#!/bin/bash
S=/tmp/claude-1000/s/053495260609/scratchpad; cd $S
run() { # tag workers vus file repair dur
  ./startsrv.sh $2 $1; sleep 10
  ./venv/bin/python sampler.py $(cat srv.pid) results/sample_$1.jsonl >/dev/null 2>&1 &
  ./k6bin/k6 run -q --summary-export results/k6_$1.json --env BASE=http://127.0.0.1:8000 --env VUS=$3 --env FILE=$4 --env REPAIR=$5 --env DUR=$6 k6/sat.js > results/k6_$1.txt 2>&1
  kill $(cat srv.pid); pkill -f sampler.py; sleep 4
}
run sat_w1 1 3 m none 2m
run sat_w2 2 6 m none 2m
run sat_w4 4 12 m none 2m
run sat_w6 6 18 m none 2m
run sat_w8 8 24 m none 2m
run satica_w1 1 3 m ica 2m
run satica_w4 4 12 m ica 2m
run satxl_w1 1 2 xl none 2m
run satxl_w4 4 8 xl none 2m
echo done > results/chain.done
