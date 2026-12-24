# Shared settings. Source this from the other scripts; override any of these with environment variables.
#   EDF_DIR  folder with the real *.edf recordings (required for mkfx.py and step0_all.sh)
#   WORK     where fixtures, results and the throwaway DB go (default ~/qeeg-loadtest)
#   PY       python with the repo requirements + fastapi uvicorn python-multipart psutil installed (default python3)
#   K6       k6 binary (default k6 on PATH)
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SCRIPTS="$_HERE"
export REPO="${REPO:-$(cd "$_HERE/../../.." && pwd)}"
export WORK="${WORK:-$HOME/qeeg-loadtest}"
export FX="$WORK/fx" RES="$WORK/results"
export PY="${PY:-python3}" K6="${K6:-k6}"
export PORT="${PORT:-8000}" BASE="http://127.0.0.1:${PORT:-8000}"
export EDF_DIR="${EDF_DIR:-}"
mkdir -p "$FX" "$RES"

# start_server WORKERS TAG  -> starts uvicorn on a throwaway DB, waits for /api/health, starts the CPU/RSS sampler
start_server() {
  if curl -sf "$BASE/api/health" >/dev/null 2>&1; then echo "something is already serving on $BASE; stop it first (pkill -f 'uvicorn demo.server')" >&2; return 1; fi
  rm -f "$WORK/db_$2.db"
  ( cd "$REPO"; ANAVA_DB_PATH="$WORK/db_$2.db" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MNE_LOGGING_LEVEL=ERROR \
      nohup "$PY" -m uvicorn demo.server:app --host 127.0.0.1 --port "$PORT" --workers "$1" --log-level warning > "$RES/server_$2.log" 2>&1 &
    echo $! > "$WORK/srv.pid" )
  for _ in $(seq 1 90); do curl -sf "$BASE/api/health" >/dev/null && break; sleep 1; done
  curl -sf "$BASE/api/health" >/dev/null || { echo "server did not start, see $RES/server_$2.log" >&2; return 1; }
  nohup "$PY" "$SCRIPTS/sampler.py" "$(cat "$WORK/srv.pid")" "$RES/sample_$2.jsonl" >/dev/null 2>&1 &
  echo $! > "$WORK/sampler.pid"
}
stop_server() {
  kill "$(cat "$WORK/sampler.pid")" 2>/dev/null
  kill "$(cat "$WORK/srv.pid")" 2>/dev/null
  for _ in $(seq 1 20); do curl -sf "$BASE/api/health" >/dev/null 2>&1 || break; sleep 1; done
  pkill -f "uvicorn demo.server:app --host 127.0.0.1 --port $PORT" 2>/dev/null   # any stragglers (worker processes)
  sleep 2
  rm -f "$WORK"/db_*.db
}
