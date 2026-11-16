#!/usr/bin/env bash
# Mede a latência via HTTP (B = 1) em loopback: servidor no núcleo 2, cliente no núcleo 3, 1 thread.
# Variáveis opcionais: OUT, N_CALLS, WARMUP, REPS, MODELS (lista separada por espaço), REP_LIST (ex.: "3" ou "2 4"; vale no lugar de REPS), SERVER_CORE, CLIENT_CORE.
cd "$(dirname "$0")/../.."
OUT=${OUT:-outputs/device/latencia_http_loopback}
N_CALLS=${N_CALLS:-2000}
WARMUP=${WARMUP:-200}
REPS=${REPS:-5}
SERVER_CORE=${SERVER_CORE:-2}
CLIENT_CORE=${CLIENT_CORE:-3}
MODELS=${MODELS:-"LowVariance__DecisionTree LowVariance__LDA LowVariance__GaussianNB LowVariance__QDA LowVariance__GradientBoosting LowVariance__SVM LowVariance__RandomForest"}
BUNDLE=outputs/paper_protocol/pi/bundle
PORT=8768
mkdir -p "$OUT"
echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) lightdm=$(systemctl is-active lightdm) inicio=$(date +%T)"

rodar() {
  m=$1; rep=$2
  sleep 20
  echo "antes: $(date +%T) $(vcgencmd measure_temp) $(vcgencmd get_throttled) $m rep$rep"
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 EDGE_BUNDLE=$BUNDLE EDGE_MODEL=$m \
    taskset -c $SERVER_CORE uv run --package edge-bench uvicorn --factory edge_bench.api:app_from_env \
    --workers 1 --host 127.0.0.1 --port $PORT --log-level warning > "$OUT/servidor_${m}_rep$rep.log" 2>&1 &
  taskset -c $CLIENT_CORE uv run --package edge-bench python analises-pi/latencia-http-loopback-2026-11-12/cliente_http.py \
    --port $PORT --bundle $BUNDLE --model "$m" --out "$OUT" --rep "$rep" \
    --n-calls "$N_CALLS" --warmup "$WARMUP" || echo "FALHOU: $m rep$rep"
  pkill -f 'uvicorn --factory edge_bench.api'; wait
  echo "depois: $(date +%T) $(vcgencmd measure_temp) $(vcgencmd get_throttled)"
}

for rep in ${REP_LIST:-$(seq 1 "$REPS")}; do
  lista=$MODELS
  [ $((rep % 2)) -eq 0 ] && lista=$(echo $MODELS | tr ' ' '\n' | tac | tr '\n' ' ')   # rodadas pares em ordem inversa
  for m in $lista; do rodar "$m" "$rep"; done
done
echo "fim=$(date +%T)"
