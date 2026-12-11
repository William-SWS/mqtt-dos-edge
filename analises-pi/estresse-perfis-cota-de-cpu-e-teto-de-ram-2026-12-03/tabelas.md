# Resumo: perfis de dispositivo contra o sem limite (rasp, 2026-12-03)

Processos por condição: 6. Faixas entre os 7 modelos. Medidor ligado (uma amostra por segundo de memória, temperatura, frequência e `get_throttled`). Sem carga nos outros núcleos. Detalhe por modelo na subpasta de cada perfil. Gerado por `gerar_tabelas_e_figuras.py`.

| Perfil | média ÷ sem limite | p50 ÷ sem limite | p95, 6 modelos sem o random forest (ms) | p95 do random forest (ms) | degradação do p95 | pico de memória, cgroup (MiB) | PSS máximo (MiB) | pico ÷ teto de RAM | temperatura durante (°C) | frequência mínima (MHz) | amostras em throttling |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sem-limite-referencia | 1,00 – 1,00 | 1,00 – 1,00 | 3,7 – 6,9 | 23,9 | 1,00 – 1,00 | 111 – 119 | 129 – 138 | — | 57,0 – 71,1 | 1.800 | 0/3720 |
| 1-nucleo-e-1024-mib | 0,99 – 1,01 | 1,00 – 1,01 | 3,7 – 6,9 | 23,8 | 0,99 – 1,01 | 111 – 119 | 129 – 138 | 0,11 – 0,12 | 57,0 – 72,5 | 1.800 | 0/3709 |
| meio-nucleo-e-512-mib | 2,00 – 2,03 | 1,00 – 1,02 | 53,5 – 57,7 | 75,6 | 3,16 – 14,44 | 111 – 119 | 129 – 138 | 0,22 – 0,23 | 55,0 – 68,7 | 1.800 | 0/7440 |
| um-quinto-de-nucleo-e-256-mib | 5,03 – 5,11 | 1,01 – 4,59 | 84,4 – 88,6 | 185,2 | 7,74 – 22,78 | 111 – 119 | 129 – 138 | 0,43 – 0,47 | 53,6 – 67,2 | 1.800 | 0/18801 |
