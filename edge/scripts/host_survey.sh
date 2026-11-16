#!/usr/bin/env bash
# Levantamento do host (C1 a C16, como no relatório, mais C17 e C18 da condição de referência): hardware, kernel, cgroup,
# PSI, governor, saúde (subtensão e temperatura), serviços e rede. Só lê; não muda nada no rasp.
# Uso: edge/scripts/host_survey.sh            # grava em OUT e mostra na tela
# Variáveis: OUT (outputs/device/host.txt; o script recusa sobrescrever um arquivo que já existe).
set -u
cd "$(dirname "$0")/../.."
OUT=${OUT:-outputs/device/host.txt}
[ ! -e "$OUT" ] || { echo "$OUT já existe; mova-o ou use outro OUT" >&2; exit 2; }
mkdir -p "$(dirname "$OUT")"

{
  echo "## cabeçalho"
  echo "data: $(date --iso-8601=seconds)"
  echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo desconhecido)"
  echo "## C1"; cat /proc/device-tree/model; echo; free -m; getconf PAGESIZE
  echo "## C2"; uname -r; head -3 /etc/os-release
  echo "## C3"; stat -fc %T /sys/fs/cgroup; cat /sys/fs/cgroup/cgroup.controllers
  echo "## C4"; cat /proc/self/cgroup; systemd-run --user --scope -p MemoryAccounting=yes true && echo user-scope-ok
  echo "## C5"; cat /proc/pressure/cpu
  echo "## C6"; for a in get_throttled measure_temp "measure_clock arm" "get_mem arm" "get_mem gpu"; do vcgencmd $a; done
  echo "## C7"; cat /sys/devices/system/cpu/cpu0/cpufreq/{scaling_governor,scaling_available_governors,scaling_max_freq}
  echo "## C8"; python3 --version; uv python list | head
  echo "## C9"; uv run --package edge-bench python -m threadpoolctl -i numpy sklearn
  echo "## C10"; docker info --format '{{.CgroupVersion}} {{.CgroupDriver}}'
  echo "## C11"; findmnt -no SOURCE,FSTYPE /; ethtool eth0 | grep Speed
  echo "## C12"; systemctl list-units --type=service --state=running --no-pager
  echo "## C13"; uv run --package edge-bench python -c "import sklearn; print(sklearn.__version__)"
  echo "## C14"; ip -br addr
  echo "## C15"; tailscale status
  echo "## C16"; ps -C tailscaled -o pid,pcpu,rss,comm
  echo "## C17 (condição de referência: governor de cada núcleo, desktop, processos ao lado, IRQs de rede)"
  for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor; do echo "$f $(cat "$f")"; done
  echo "lightdm=$(systemctl is-active lightdm)"
  pgrep -fa 'uvicorn|edge_bench|ambiente.log' || echo "nada rodando ao lado"
  awk '$1 ~ /^[0-9]+:$/ && $NF ~ /^(eth|en|wl)[a-z0-9]*$/ { sub(":", "", $1); print $1, $NF }' /proc/interrupts \
    | while read -r irq dev; do echo "irq $irq $dev afinidade=$(cat "/proc/irq/$irq/smp_affinity_list")"; done
  echo "## C18 (escopo de usuário: controladores e arquivos de memória e pressão)"
  systemd-run --user --scope --quiet -p MemoryAccounting=yes bash -c \
    'd=/sys/fs/cgroup$(sed "s/^0:://" /proc/self/cgroup); echo $d; cat $d/cgroup.controllers; ls $d/memory.peak $d/memory.current $d/cpu.pressure; ls /proc/pressure'
  echo "## fim"
} 2>&1 | tee "$OUT"
