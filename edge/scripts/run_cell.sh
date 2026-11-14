#!/usr/bin/env bash
# Roda uma célula de medição: sobe o worker (1 thread) num escopo do systemd com a memória contada, o amostrador
# fora desse escopo e, entre os dois, o comando do cliente de carga. Ao fim, derruba o worker e o amostrador.
# Uso: edge/scripts/run_cell.sh MODEL_ID -- COMANDO_DO_CLIENTE [ARGS...]
# Saída em OUT: resources.ndjson (amostrador), run_meta.json (o /meta do worker), server.log e sampler.log.
# Variáveis: EDGE_BUNDLE (outputs/paper_protocol/pi/bundle), OUT (outputs/device/cells/<modelo>_<hora>), PORT (8768),
#            WORKER_CORE (2), SAMPLER_CORE (1), STRESS_CORES (lista separada por vírgula, reservada aos estressores;
#            só é conferida aqui), INTERVAL (1, em segundos).
# Precisa do controlador memory do cgroup v2 delegado ao usuário (o amostrador recusa sem ele) e de curl.
set -u
cd "$(dirname "$0")/../.."
MODEL=${1:?uso: run_cell.sh MODEL_ID -- COMANDO...}
shift
[ "${1:-}" = "--" ] && shift
[ "$#" -gt 0 ] || { echo "falta o comando do cliente depois de --" >&2; exit 2; }

PORT=${PORT:-8768}
WORKER_CORE=${WORKER_CORE:-2}
SAMPLER_CORE=${SAMPLER_CORE:-1}
STRESS_CORES=${STRESS_CORES:-}
INTERVAL=${INTERVAL:-1}
OUT=${OUT:-outputs/device/cells/${MODEL}_$(date +%Y%m%d-%H%M%S)}
export EDGE_BUNDLE=${EDGE_BUNDLE:-outputs/paper_protocol/pi/bundle}
export EDGE_MODEL=$MODEL
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1

repeated=$(echo "$WORKER_CORE $SAMPLER_CORE ${STRESS_CORES//,/ }" | tr ' ' '\n' | sort | uniq -d)
[ -z "$repeated" ] || { echo "worker, amostrador e estressores precisam de núcleos distintos; repetido: $repeated" >&2; exit 2; }
[ ! -e "$OUT" ] || { echo "$OUT já existe; use outro OUT" >&2; exit 2; }
mkdir -p "$OUT"

WORKER_PID=
SAMPLER_PID=
cleanup() {
  if [ -n "$WORKER_PID" ]; then kill "$WORKER_PID" 2>/dev/null; else pkill -f 'edge_bench.api:app_from_env' 2>/dev/null; fi
  [ -n "$SAMPLER_PID" ] && { wait "$SAMPLER_PID" 2>/dev/null || true; }
  wait 2>/dev/null
}
trap cleanup EXIT

systemd-run --user --scope --quiet -p MemoryAccounting=yes \
  taskset -c "$WORKER_CORE" uv run --package edge-bench uvicorn --factory edge_bench.api:app_from_env \
  --workers 1 --host 127.0.0.1 --port "$PORT" --log-level warning > "$OUT/server.log" 2>&1 &

for _ in $(seq 1 120); do
  curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break
  sleep 0.5
done
curl -sf "http://127.0.0.1:$PORT/health" > /dev/null || { echo "o serviço não subiu; veja $OUT/server.log" >&2; exit 1; }

curl -sf "http://127.0.0.1:$PORT/meta" > "$OUT/run_meta.json"
python3 - "$OUT/run_meta.json" <<'EOF' || exit 1
import json, sys
threads = sorted({p["num_threads"] for p in json.load(open(sys.argv[1]))["threadpool_info"]})
sys.exit(0 if threads in ([], [1]) else f"o /meta mostra threads {threads}; esperado só 1")
EOF

WORKER_PID=$(pgrep -n -f 'edge_bench.api:app_from_env')
[ -n "$WORKER_PID" ] || { echo "não achei o processo do worker" >&2; exit 1; }
taskset -c "$SAMPLER_CORE" uv run --package edge-bench python -m edge_bench.sampler \
  --pid "$WORKER_PID" --out "$OUT/resources.ndjson" --interval "$INTERVAL" > "$OUT/sampler.log" 2>&1 &
SAMPLER_PID=$!
sleep 2
kill -0 "$SAMPLER_PID" 2>/dev/null || { echo "o amostrador parou:" >&2; cat "$OUT/sampler.log" >&2; exit 1; }

echo "célula $MODEL | worker pid $WORKER_PID (núcleo $WORKER_CORE) | saída $OUT"
echo "antes: $(vcgencmd measure_temp 2>/dev/null) $(vcgencmd get_throttled 2>/dev/null)"
"$@"
STATUS=$?
echo "depois: $(vcgencmd measure_temp 2>/dev/null) $(vcgencmd get_throttled 2>/dev/null)"
echo "cliente saiu com $STATUS"
exit "$STATUS"
