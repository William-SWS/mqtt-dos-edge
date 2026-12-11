# Resumo: todos os níveis de carga contra o sem carga (rasp, 2026-12-02)

Processos por condição: 6 a 6. Faixas entre os 7 modelos. Temperatura e limite térmico lidos só no começo e no fim de cada célula (sem medidor por segundo). Detalhe por modelo na subpasta de cada nível. Gerado por `gerar_tabelas_e_figuras.py`.

| Nível | média ÷ sem carga | degradação do p95 | p95 da árvore (ms) | p95 do random forest (ms) | canário de CPU | canário de memória | temperatura no fim (°C) | células acima de 80 °C no fim | células com limite térmico ativo no fim |
|---|---|---|---|---|---|---|---|---|---|
| sem-carga | 1,00 – 1,00 | 1,00 – 1,00 | 3,66 | 23,1 | 1,00 – 1,00 | 1,00 – 1,00 | 66,2 – 71,6 | 0/42 | 0/42 |
| cpu-2-nucleos-50pct | 1,02 – 1,04 | 1,10 – 1,17 | 4,25 | 25,3 | 0,98 – 1,01 | 1,00 – 1,01 | 72,1 – 80,3 | 1/42 | 0/42 |
| cpu-2-nucleos-100pct | 1,06 – 1,09 | 1,14 – 1,17 | 4,27 | 26,9 | 0,98 – 1,01 | 1,04 – 1,04 | 76,0 – 83,8 | 13/42 | 5/42 |
| cpu-2-nucleos-100pct-e-mqtt-130-msg-por-s | 1,08 – 1,11 | 1,15 – 1,20 | 4,34 | 27,7 | 0,98 – 1,04 | 1,05 – 1,07 | 76,4 – 84,2 | 12/42 | 6/42 |
| cpu-2-nucleos-100pct-e-mqtt-2000-msg-por-s | 1,17 – 1,21 | 1,25 – 1,33 | 4,68 | 30,7 | 0,98 – 1,02 | 1,16 – 1,16 | 74,0 – 83,8 | 8/42 | 4/42 |
| cpu-2-nucleos-100pct-e-1536-mib-de-ram-ocupados | 1,07 – 1,09 | 1,15 – 1,17 | 4,28 | 27,1 | 0,98 – 1,02 | 1,04 – 1,05 | 76,4 – 84,2 | 15/42 | 6/42 |
| cpu-2-nucleos-100pct-ram-banda-de-memoria-e-cartao-sd | 2,32 – 2,78 | 4,88 – 6,68 | 18,17 | 154,5 | 0,99 – 1,04 | 1,63 – 2,23 | 77,9 – 84,7 | 37/42 | 22/42 |
