#!/usr/bin/env bash
# Roda no rasp a matriz de estresse, uma parte depois da outra, cada uma com a própria ordem sorteada. Só mede
# (`--no-analyze`); a análise roda no PC. A verificação de manipulação vem primeiro: se ela não passar, o script para
# e nenhuma célula de modelo roda.
# Antes: edge/scripts/platform_setup.sh apply (a medição recusa começar fora de `performance`). Depois: restore.
# Precisa de stress-ng e mosquitto no PATH (sudo apt install stress-ng mosquitto) e do serviço mosquitto parado.
# Uso: nohup edge/scripts/run_matrix.sh > matriz.log 2>&1 &
# Variáveis: OUT (outputs/device/matriz_de_estresse), PARTS (as seis partes, separadas por espaço, na ordem em que
#            rodam), EXTRA (opções a mais para todas as partes, por exemplo "--processes 2").
# Relançar o mesmo comando depois de uma queda retoma de onde parou: uma célula válida já gravada não se repete.
set -eu
cd "$(dirname "$0")/../.."
OUT=${OUT:-outputs/device/matriz_de_estresse}
PARTS=${PARTS:-"verificacao-de-manipulacao niveis-de-carga perfis-de-dispositivo lotes-sem-carga capacidade-em-processo capacidade-http-loopback"}
EXTRA=${EXTRA:-}
mkdir -p "$OUT"
[ -e "$OUT/host.txt" ] || OUT="$OUT/host.txt" edge/scripts/host_survey.sh > /dev/null
echo "inicio=$(date --iso-8601=seconds) commit=$(git rev-parse --short HEAD 2>/dev/null || echo desconhecido)"
for part in $PARTS; do
  echo "== $part $(date +%T)"
  # shellcheck disable=SC2086
  uv run --package edge-bench python -m edge_bench.matrix "$part" --out "$OUT" --no-analyze $EXTRA
done
echo "fim=$(date --iso-8601=seconds)"
