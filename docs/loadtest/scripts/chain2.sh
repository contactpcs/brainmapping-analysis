#!/bin/bash
S=/tmp/claude-1000/s/053495260609/scratchpad; cd $S
up() { ./startsrv.sh $1 $2; for i in $(seq 1 60); do curl -sf localhost:8000/api/health >/dev/null && break; sleep 1; done
  ./venv/bin/python sampler.py $(cat srv.pid) results/sample_$2.jsonl >/dev/null 2>&1 & }
down() { kill $(cat srv.pid); pkill -f sampler.py; sleep 4; }
up 1 sat_w1
./k6bin/k6 run -q --summary-export results/k6_sat_w1.json --env BASE=http://127.0.0.1:8000 --env VUS=3 --env FILE=m --env REPAIR=none --env DUR=2m k6/sat.js > results/k6_sat_w1.txt 2>&1
down
up 2 soak_w2
./k6bin/k6 run -q --summary-export results/k6_health_soak.json --env BASE=http://127.0.0.1:8000 --env DUR=6m k6/health.js > results/k6_health_soak.txt 2>&1 &
./k6bin/k6 run -q --out json=results/k6_soak_w2.points.json --summary-export results/k6_soak_w2.json --env BASE=http://127.0.0.1:8000 --env FILE=m --env REPAIR=none --env START=34 --env STAGES='[{"target":34,"duration":"6m"}]' k6/analyze.js > results/k6_soak_w2.txt 2>&1
wait
./k6bin/k6 run -q --summary-export results/k6_bad.json --env BASE=http://127.0.0.1:8000 k6/bad.js > results/k6_bad.txt 2>&1
down
echo done > results/chain2.done
