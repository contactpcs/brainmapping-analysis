#!/bin/bash
# usage: startsrv.sh WORKERS TAG
S=/tmp/claude-1000/s/053495260609/scratchpad
rm -f $S/db_$2.db; cd /home/jaswanthkrishna/projects/anava/brainmapping-analysis
ANAVA_DB_PATH=$S/db_$2.db OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MNE_LOGGING_LEVEL=ERROR \
  nohup $S/venv/bin/uvicorn demo.server:app --host 127.0.0.1 --port 8000 --workers $1 --log-level warning > $S/results/server_$2.log 2>&1 &
echo $! > $S/srv.pid
