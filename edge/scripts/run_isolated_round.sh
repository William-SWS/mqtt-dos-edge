#!/usr/bin/env bash
# Roda no rasp a rodada final sem estresse: latência em processo, latência via HTTP em loopback e memória, uma parte
# depois da outra, cada uma com a própria ordem sorteada. Só mede (`--no-analyze`); a análise roda no PC.
# Antes: edge/scripts/platform_setup.sh apply (a medição recusa começar fora de `performance`). Depois: restore.
# Uso: nohup edge/scripts/run_isolated_round.sh > rodada.log 2>&1 &
# Variáveis: OUT (outputs/device/rodada_final_sem_estresse), PARTS (as três partes, separadas por espaço, na ordem em
#            que rodam), EXTRA (opções a mais para todas as partes, por exemplo "--processes 6").
# Relançar o mesmo comando depois de uma queda retoma de onde parou: uma célula válida já gravada não se repete.
set -eu
cd "$(dirname "$0")/../.."
OUT=${OUT:-outputs/device/rodada_final_sem_estresse}
PARTS=${PARTS:-"latencia-em-processo latencia-http-loopback memoria"}
EXTRA=${EXTRA:-}
mkdir -p "$OUT"
[ -e "$OUT/host.txt" ] || OUT="$OUT/host.txt" edge/scripts/host_survey.sh > /dev/null
echo "inicio=$(date --iso-8601=seconds) commit=$(git rev-parse --short HEAD 2>/dev/null || echo desconhecido)"
for part in $PARTS; do
  echo "== $part $(date +%T)"
  # shellcheck disable=SC2086
  uv run --package edge-bench python -m edge_bench.isolated_round "$part" --out "$OUT" --no-analyze $EXTRA
done
echo "fim=$(date --iso-8601=seconds)"
