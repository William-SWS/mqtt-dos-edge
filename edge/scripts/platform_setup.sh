#!/usr/bin/env bash
# Prepara o rasp para medir: governor em performance, IRQs de rede fora do núcleo do worker e desktop desligado.
# Guarda o estado de antes em STATE e o devolve com `restore`.
# Uso: edge/scripts/platform_setup.sh apply | restore | status
# Variáveis: WORKER_CORE (2), IRQ_CORES (0, lista separada por vírgula), STOP_DESKTOP (1; 0 deixa o lightdm),
#            STATE (outputs/device/platform_before.txt), DRY_RUN (qualquer valor: imprime os comandos de escrita em vez de rodá-los).
set -u
cd "$(dirname "$0")/../.."
WORKER_CORE=${WORKER_CORE:-2}
IRQ_CORES=${IRQ_CORES:-0}
STOP_DESKTOP=${STOP_DESKTOP:-1}
STATE=${STATE:-outputs/device/platform_before.txt}
GOVERNORS=(/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor)

net_irqs() { awk '$1 ~ /^[0-9]+:$/ && $NF ~ /^(eth|en|wl)[a-z0-9]*$/ { sub(":", "", $1); print $1 }' /proc/interrupts; }
desktop() { systemctl is-active lightdm 2>/dev/null; }
run() { if [ -n "${DRY_RUN:-}" ]; then echo "+ $*"; else "$@"; fi; }
write_as_root() { # valor arquivo
  if [ -n "${DRY_RUN:-}" ]; then echo "+ echo $1 > $2"; else echo "$1" | sudo tee "$2" > /dev/null; fi
}

status() {
  for file in "${GOVERNORS[@]}"; do echo "$(basename "$(dirname "$(dirname "$file")")") governor=$(cat "$file")"; done
  for irq in $(net_irqs); do echo "irq$irq afinidade=$(cat "/proc/irq/$irq/smp_affinity_list")"; done
  echo "lightdm=$(desktop)"
}

apply() {
  if [ -e "$STATE" ]; then echo "$STATE já existe: o rasp já foi preparado; rode 'restore' antes" >&2; exit 1; fi
  case ",$IRQ_CORES," in *",$WORKER_CORE,"*) echo "IRQ_CORES ($IRQ_CORES) inclui o núcleo do worker ($WORKER_CORE)" >&2; exit 1 ;; esac
  mkdir -p "$(dirname "$STATE")"
  {
    for file in "${GOVERNORS[@]}"; do echo "governor $file $(cat "$file")"; done
    for irq in $(net_irqs); do echo "irq $irq $(cat "/proc/irq/$irq/smp_affinity_list")"; done
    echo "desktop $(desktop)"
  } > "$STATE"
  for file in "${GOVERNORS[@]}"; do write_as_root performance "$file"; done
  for irq in $(net_irqs); do
    write_as_root "$IRQ_CORES" "/proc/irq/$irq/smp_affinity_list" || echo "aviso: não consegui mover o IRQ $irq" >&2
  done
  if [ "$STOP_DESKTOP" = 1 ] && [ "$(desktop)" = active ]; then run sudo systemctl stop lightdm; fi
  echo "estado de antes guardado em $STATE"
  status
}

restore() {
  [ -e "$STATE" ] || { echo "sem $STATE: nada a restaurar" >&2; exit 1; }
  while read -r kind first second; do
    case $kind in
      governor) write_as_root "$second" "$first" ;;
      irq) write_as_root "$second" "/proc/irq/$first/smp_affinity_list" || echo "aviso: IRQ $first não restaurado" >&2 ;;
      desktop) if [ "$first" = active ]; then run sudo systemctl start lightdm; fi ;;
    esac
  done < "$STATE"
  rm -f "$STATE"
  status
}

case ${1:-} in
  apply) apply ;;
  restore) restore ;;
  status) status ;;
  *) echo "uso: $0 apply | restore | status" >&2; exit 2 ;;
esac
