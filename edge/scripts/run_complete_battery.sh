#!/usr/bin/env bash
# Bateria completa de inferência no rasp 5, numa corrida só: custo do medidor, verificação de manipulação e, com o
# medidor ligado em todas as células, os perfis de dispositivo e os níveis de carga, cada um nos lotes 1, 32, 1.024 e
# 18.925. Os processos entram em três rodadas (1-2, 3-4, 5-6), alternando perfis e níveis, para espalhar a deriva da
# sessão. Nada interrompe a corrida: erro, verificação reprovada e throttling viram AVISO no log.
# Antes: edge/scripts/platform_setup.sh apply. Depois: restore. Precisa de stress-ng e mosquitto (serviço parado).
# Uso: nohup edge/scripts/run_complete_battery.sh > outputs/device/bateria_completa.log 2>&1 &
#      TESTE_RAPIDO=1 edge/scripts/run_complete_battery.sh     # só a árvore, 1 processo, poucas chamadas (~10 min)
# Variáveis: OUT (outputs/device/bateria_completa_rasp5), PAUSA_S (120, entre etapas), ESFRIAR (opções de espera).
# Relançar o mesmo comando retoma de onde parou: célula válida já gravada não se repete.
set -u
cd "$(dirname "$0")/../.." || exit 1
export PATH=$PATH:/usr/sbin
BUNDLE=outputs/paper_protocol/pi/bundle
LOTES="--batch 1 --batch 32 --batch 1024 --batch 18925"
if [ -n "${TESTE_RAPIDO:-}" ]; then
  OUT=${OUT:-outputs/device/bateria_completa_rasp5_teste_rapido}
  PAUSA_S=${PAUSA_S:-0}; ESFRIAR=${ESFRIAR:-}
  MODELOS="--config LowVariance__DecisionTree"; CHAMADAS="--n-calls 300 --warmup 20"
  RODADAS="1"; CUSTO="--blocks 1 --n-calls 300 --warmup 20"; CANARIO="--processes 1 --calls 20"
else
  OUT=${OUT:-outputs/device/bateria_completa_rasp5}
  PAUSA_S=${PAUSA_S:-120}; ESFRIAR=${ESFRIAR:-"--cool-to 60 --cool-max-wait 300"}
  MODELOS=""; CHAMADAS=""; RODADAS="2 4 6"; CUSTO=""; CANARIO=""
fi
MATRIZ="uv run --package edge-bench python -m edge_bench.matrix"
temp() { vcgencmd measure_temp | tr -dc '0-9.'; }
throttled() { vcgencmd get_throttled | cut -d= -f2; }

grep -q "Raspberry Pi 5" /proc/device-tree/model 2>/dev/null \
  || echo "== AVISO: não é um rasp 5; o nível de 6.144 MiB ocupados pode faltar memória"
mkdir -p "$OUT"
[ -e "$OUT/host.txt" ] || OUT="$OUT/host.txt" edge/scripts/host_survey.sh > /dev/null
echo "== inicio $(date --iso-8601=seconds) commit=$(git rev-parse --short HEAD 2>/dev/null || echo desconhecido) $(temp) °C throttled $(throttled)"

etapa() { # nome comando...
  local nome=$1; shift
  local log=$OUT/etapa_$nome.log
  local t; t=$(throttled)
  [ "$t" = 0x0 ] || echo "== AVISO antes de $nome: throttled $t"
  echo "== $nome começou $(date +%T), $(temp) °C; log em $log"
  # shellcheck disable=SC2068
  if ! $@ > "$log" 2>&1; then
    echo "== AVISO: $nome terminou com erro $(date +%T); seguindo. Final do log:"; tail -n 3 "$log"
  fi
  echo "== $nome terminou $(date +%T): $(grep -c ' ok ' "$log") ok, $(grep -cE 'falhou|DESCARTADA' "$log") com problema"
  sleep "$PAUSA_S"
}

# shellcheck disable=SC2086
etapa custo_do_medidor uv run --package edge-bench python -m edge_bench.validation custo-do-medidor \
  --configs-dir $BUNDLE/configs --out $OUT/custo_do_medidor --no-analyze $CUSTO
# shellcheck disable=SC2086
etapa verificacao_de_manipulacao $MATRIZ verificacao-de-manipulacao --out $OUT --no-analyze $CANARIO
for n in $RODADAS; do
  for parte in perfis-de-dispositivo niveis-de-carga; do
    # shellcheck disable=SC2086
    etapa "${parte}_ate_o_processo_$n" $MATRIZ $parte --out $OUT --no-analyze --processes "$n" \
      --skip-manipulation-check --sampler $LOTES $MODELOS $CHAMADAS $ESFRIAR
  done
done
if [ -n "${TESTE_RAPIDO:-}" ]; then
  echo "== análise do teste rápido"
  $MATRIZ analyze --out "$OUT" --n-boot 50 > "$OUT/analise.log" 2>&1 && echo "análise ok" || tail -n 20 "$OUT/analise.log"
  ls "$OUT"/*.csv
fi
echo "== fim $(date --iso-8601=seconds); $(temp) °C; throttled $(throttled)"
