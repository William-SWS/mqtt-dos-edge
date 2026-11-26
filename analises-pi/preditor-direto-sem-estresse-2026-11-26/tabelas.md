# Tabelas: preditor direto contra o Pipeline, sem estresse (rasp)

Geradas por `gerar_tabelas_e_figuras.py`. Cada tabela também está em PNG (texto em inglês) em `figuras/`. B = pacotes
por chamada. **Preditor direto:** rodada de 2026-11-26 (6 processos por lote, 3 por capacidade). **Pipeline:** B = 1 da
rodada final de 15/11 e os outros lotes e a capacidade da rodada de 24/11 (outras sessões). IC95% por bootstrap de dois
níveis (processos e blocos de 29 chamadas). As predições do preditor direto são idênticas às do Pipeline nas 18.925
linhas do teste, conferidas no início de cada processo. Definições no `README.md`.

## Latência por chamada, Pipeline contra preditor direto

![Latência por chamada, Pipeline contra preditor direto](figuras/tabela-latencia-por-chamada-pipeline-contra-preditor-direto.png)

| Modelo | Preditor | Pacotes por chamada | Média (µs) [IC95%] | p95 (µs) [IC95%] | Pipeline ÷ direto (média) |
|---|---|---|---|---|---|
| DecisionTree | Pipeline | 1 | 3.564 [3.548; 3.581] | 3.674 [3.645; 3.695] | — |
| DecisionTree | Pipeline | 32 | 3.642 [3.621; 3.660] | 3.754 [3.721; 3.781] | — |
| DecisionTree | Pipeline | 1.024 | 4.868 [4.831; 4.925] | 5.063 [4.998; 5.146] | — |
| DecisionTree | Pipeline | 18.925 | 34.471 [34.219; 34.703] | 35.034 [33.997; 37.208] | — |
| DecisionTree | direto | 1 | 51,5 [51,4; 51,7] | 52,8 [52,5; 52,9] | 69,19× |
| DecisionTree | direto | 32 | 148,0 [146,3; 149,7] | 169,9 [168,9; 170,6] | 24,61× |
| DecisionTree | direto | 1.024 | 4.000 [3.941; 4.070] | 4.807 [4.572; 4.906] | 1,22× |
| DecisionTree | direto | 18.925 | 102.942 [100.806; 105.039] | 103.319 [101.139; 109.540] | 0,33× |
| LDA | Pipeline | 1 | 4.132 [4.108; 4.153] | 4.252 [4.215; 4.281] | — |
| LDA | Pipeline | 32 | 4.236 [4.211; 4.261] | 4.363 [4.324; 4.393] | — |
| LDA | Pipeline | 1.024 | 5.866 [5.816; 5.926] | 6.048 [5.948; 6.197] | — |
| LDA | Pipeline | 18.925 | 44.618 [44.149; 45.377] | 46.676 [44.016; 47.415] | — |
| LDA | direto | 1 | 79,1 [78,9; 79,3] | 79,9 [79,1; 80,9] | 52,24× |
| LDA | direto | 32 | 99,7 [99,4; 100,0] | 101,3 [100,6; 102,1] | 42,47× |
| LDA | direto | 1.024 | 565,8 [554,3; 582,5] | 634,6 [550,4; 797,3] | 10,37× |
| LDA | direto | 18.925 | 14.671 [14.500; 14.852] | 15.045 [14.633; 15.248] | 3,04× |

## Vazão (pacotes/s) e razão sobre o p99 da taxa por segundo na captura (2.035)

![Vazão (pacotes/s) e razão sobre o p99 da taxa por segundo na captura (2.035)](figuras/tabela-vazao-pipeline-contra-preditor-direto.png)

| Modelo | Preditor | B = 1 | B = 32 | B = 1.024 | B = 18.925 |
|---|---|---|---|---|---|
| DecisionTree | Pipeline | 281 (0,14×) | 8.787 (4,32×) | 210.342 (103,36×) | 549.018 (269,79×) |
| DecisionTree | direto | 19.413 (9,54×) | 216.215 (106,25×) | 256.020 (125,81×) | 183.842 (90,34×) |
| LDA | Pipeline | 242 (0,12×) | 7.555 (3,71×) | 174.566 (85,78×) | 424.156 (208,43×) |
| LDA | direto | 12.643 (6,21×) | 320.876 (157,68×) | 1.809.817 (889,35×) | 1.289.992 (633,90×) |

## Tempo até o alarme no pior caso, a 2.035 pacotes/s (ms)

![Tempo até o alarme no pior caso, a 2.035 pacotes/s (ms)](figuras/tabela-tempo-ate-o-alarme-pipeline-contra-preditor-direto.png)

| Modelo | Preditor | B = 1 | B = 32 | B = 1.024 | B = 18.925 |
|---|---|---|---|---|---|
| DecisionTree | Pipeline | fila cresce | 19,5 | 508,3 | 9.334,8 |
| DecisionTree | direto | 0,54 | 15,9 | 508,0 | 9.403,1 |
| LDA | Pipeline | fila cresce | 20,1 | 509,2 | 9.346,4 |
| LDA | direto | 0,57 | 15,8 | 503,8 | 9.314,8 |

## Capacidade em processo, um pacote por pedido

![Capacidade em processo, um pacote por pedido](figuras/tabela-capacidade-pipeline-contra-preditor-direto.png)

| Modelo | Preditor | Processos | Capacidade (pacotes/s), mediana | Mínima – máxima | 1 ÷ latência média com 1 pacote | Diferença | Capacidade ÷ 2.035 |
|---|---|---|---|---|---|---|---|
| DecisionTree | Pipeline | 3 | 278 | 278 – 278 | 281 | -0,9% | 0,14× |
| DecisionTree | direto | 3 | 16.818 | 16.818 – 17.298 | 19.413 | -13,4% | 8,26× |
| LDA | Pipeline | 3 | 239 | 239 – 239 | 242 | -1,2% | 0,12× |
| LDA | direto | 3 | 11.666 | 11.666 – 11.666 | 12.643 | -7,7% | 5,73× |

## Precisão do IC e condições da rodada do preditor direto (26/11)

![Precisão do IC e condições da rodada do preditor direto (26/11)](figuras/tabela-precisao-e-condicoes-do-preditor-direto.png)

| Modelo | Pacotes por chamada | Processos × chamadas | Meia-largura do p95 | p95 dentro de 1% | Meia-largura da média | Temperatura antes (°C) | Processos com throttling | Faltas de página maiores |
|---|---|---|---|---|---|---|---|---|
| DecisionTree | 1 | 6 × 10.000 | ±0,38% | sim | ±0,29% | 59,4 – 67,7 | 0 | 0 |
| DecisionTree | 32 | 6 × 2.000 | ±0,51% | sim | ±1,15% | 63,3 – 68,2 | 0 | 0 |
| DecisionTree | 1.024 | 6 × 200 | ±3,47% | não | ±1,61% | 62,8 – 67,2 | 0 | 0 |
| DecisionTree | 18.925 | 6 × 20 | ±4,07% | não | ±2,06% | 60,9 – 66,7 | 0 | 0 |
| LDA | 1 | 6 × 10.000 | ±1,16% | não | ±0,28% | 60,9 – 66,7 | 0 | 0 |
| LDA | 32 | 6 × 2.000 | ±0,72% | sim | ±0,30% | 56,5 – 68,2 | 0 | 0 |
| LDA | 1.024 | 6 × 200 | ±19,45% | não | ±2,50% | 56,5 – 67,7 | 0 | 0 |
| LDA | 18.925 | 6 × 20 | ±2,04% | não | ±1,20% | 57,9 – 67,2 | 0 | 0 |
