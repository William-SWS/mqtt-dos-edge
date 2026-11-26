# RandomForest em processo: 6 contra 10 processos

Gerada por `comparar_randomforest_seis_e_dez_processos.py`. Mesmo bootstrap da rodada (dois níveis, blocos de 29 chamadas, 2.000 reamostragens; no p95, a união com o IC-t dos p95 por processo). R = 6 são os processos 01 a 06 do plano; R = 10 soma os 07 a 10, coletados pela decisão 189 depois de ver a meia-largura de 1,14%.

![RandomForest: 6 contra 10 processos](figuras/tabela-randomforest-seis-contra-dez-processos.png)

| Processos | p95 (µs) [IC95%] | Meia-largura do p95 | Média (µs) | p95 contra R = 6 |
|---|---|---|---|---|
| 6 | 23.307,6 [22.912,7; 23.442,1] | ±1,14% | 22.825,3 | 0,00% |
| 10 | 23.363,1 [23.023,1; 23.453,0] | ±0,92% | 22.873,4 | 0,24% |
