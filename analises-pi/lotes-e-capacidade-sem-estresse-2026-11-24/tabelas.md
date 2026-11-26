# Tabelas: varredura de lote e capacidade em processo, sem estresse (rasp, 2026-11-24)

Geradas por `gerar_tabelas_e_figuras.py` a partir de `dados/`. Cada tabela também está em PNG (texto em inglês) em
`figuras/`. B = pacotes por chamada. B = 1 vem da rodada final de 15/11 (6 processos × 10.000 chamadas; 10 processos no
random forest); os outros lotes, da varredura de 24/11 (6 processos novos por condição). IC95% por bootstrap de dois
níveis (processos e blocos de 29 chamadas). Definições no `README.md`.

## Latência por chamada e custo por pacote

![Latência por chamada e custo por pacote](figuras/tabela-latencia-por-chamada-e-custo-por-pacote.png)

| Modelo | Pacotes por chamada | Processos × chamadas | Média (µs) [IC95%] | p95 (µs) [IC95%] | Meia-largura do p95 | Custo por pacote (µs) |
|---|---|---|---|---|---|---|
| DecisionTree | 1 | 6 × 10.000 | 3.564 [3.548; 3.581] | 3.674 [3.645; 3.695] | ±0,69% | 3.564,0 |
| DecisionTree | 32 | 6 × 2.000 | 3.642 [3.621; 3.660] | 3.754 [3.721; 3.781] | ±0,80% | 113,8 |
| DecisionTree | 1.024 | 6 × 200 | 4.868 [4.831; 4.925] | 5.063 [4.998; 5.146] | ±1,47% | 4,75 |
| DecisionTree | 18.925 | 6 × 20 | 34.471 [34.219; 34.703] | 35.034 [33.997; 37.208] | ±4,58% | 1,82 |
| LDA | 1 | 6 × 10.000 | 4.132 [4.108; 4.153] | 4.252 [4.215; 4.281] | ±0,77% | 4.132,3 |
| LDA | 32 | 6 × 2.000 | 4.236 [4.211; 4.261] | 4.363 [4.324; 4.393] | ±0,78% | 132,4 |
| LDA | 1.024 | 6 × 200 | 5.866 [5.816; 5.926] | 6.048 [5.948; 6.197] | ±2,06% | 5,73 |
| LDA | 18.925 | 6 × 20 | 44.618 [44.149; 45.377] | 46.676 [44.016; 47.415] | ±3,64% | 2,36 |
| GradientBoosting | 1 | 6 × 10.000 | 4.262 [4.248; 4.276] | 4.371 [4.347; 4.390] | ±0,49% | 4.261,9 |
| GradientBoosting | 32 | 6 × 2.000 | 4.639 [4.623; 4.657] | 4.848 [4.822; 4.874] | ±0,54% | 145,0 |
| GradientBoosting | 1.024 | 6 × 200 | 8.260 [8.225; 8.304] | 9.564 [9.485; 9.646] | ±0,85% | 8,07 |
| GradientBoosting | 18.925 | 6 × 20 | 89.449 [89.329; 89.591] | 89.831 [89.182; 90.789] | ±0,89% | 4,73 |
| GaussianNB | 1 | 6 × 10.000 | 5.880 [5.861; 5.897] | 6.021 [5.991; 6.044] | ±0,44% | 5.879,7 |
| GaussianNB | 32 | 6 × 2.000 | 6.035 [6.010; 6.062] | 6.185 [6.142; 6.216] | ±0,60% | 188,6 |
| GaussianNB | 1.024 | 6 × 200 | 8.546 [8.515; 8.580] | 8.721 [8.675; 8.743] | ±0,39% | 8,35 |
| GaussianNB | 18.925 | 6 × 20 | 65.334 [64.930; 65.732] | 66.198 [64.865; 67.961] | ±2,34% | 3,45 |
| QDA | 1 | 6 × 10.000 | 5.938 [5.908; 5.967] | 6.087 [6.031; 6.125] | ±0,77% | 5.938,2 |
| QDA | 32 | 6 × 2.000 | 6.123 [6.063; 6.174] | 6.288 [6.177; 6.355] | ±1,41% | 191,3 |
| QDA | 1.024 | 6 × 200 | 9.778 [9.694; 9.866] | 10.120 [9.799; 10.483] | ±3,38% | 9,55 |
| QDA | 18.925 | 6 × 20 | 79.433 [79.112; 79.751] | 80.226 [79.316; 80.947] | ±1,02% | 4,20 |
| SVM | 1 | 6 × 10.000 | 6.721 [6.690; 6.751] | 6.855 [6.801; 6.888] | ±0,63% | 6.721,3 |
| SVM | 32 | 6 × 2.000 | 16.461 [16.382; 16.548] | 16.721 [16.526; 16.785] | ±0,77% | 514,4 |
| SVM | 1.024 | 6 × 200 | 323.450 [319.249; 330.271] | 339.723 [316.993; 340.430] | ±3,45% | 315,9 |
| SVM | 18.925 | 6 × 20 | 5.848.331 [5.819.555; 5.877.488] | 5.902.111 [5.816.426; 5.905.251] | ±0,75% | 309,0 |
| RandomForest | 1 | 10 × 10.000 | 22.873 [22.762; 22.998] | 23.363 [23.023; 23.453] | ±0,92% | 22.873,4 |
| RandomForest | 32 | 6 × 2.000 | 23.713 [23.592; 23.862] | 24.467 [24.185; 24.662] | ±0,98% | 741,0 |
| RandomForest | 1.024 | 6 × 200 | 33.656 [33.466; 33.869] | 38.340 [38.067; 38.669] | ±0,79% | 32,9 |
| RandomForest | 18.925 | 6 × 20 | 232.837 [232.448; 233.197] | 233.723 [232.943; 234.226] | ±0,27% | 12,3 |

## Vazão (pacotes/s) e razão sobre o p99 da taxa por segundo na captura (2.035)

![Vazão (pacotes/s) e razão sobre o p99 da taxa por segundo na captura (2.035)](figuras/tabela-vazao-por-pacotes-por-chamada.png)

| Modelo | B = 1 | B = 32 | B = 1.024 | B = 18.925 |
|---|---|---|---|---|
| DecisionTree | 281 (0,14×) | 8.787 (4,32×) | 210.342 (103,36×) | 549.018 (269,79×) |
| LDA | 242 (0,12×) | 7.555 (3,71×) | 174.566 (85,78×) | 424.156 (208,43×) |
| GradientBoosting | 235 (0,12×) | 6.898 (3,39×) | 123.972 (60,92×) | 211.574 (103,97×) |
| GaussianNB | 170 (0,08×) | 5.302 (2,61×) | 119.818 (58,88×) | 289.666 (142,34×) |
| QDA | 168 (0,08×) | 5.226 (2,57×) | 104.727 (51,46×) | 238.253 (117,08×) |
| SVM | 149 (0,07×) | 1.944 (0,96×) | 3.166 (1,56×) | 3.236 (1,59×) |
| RandomForest | 44 (0,02×) | 1.349 (0,66×) | 30.426 (14,95×) | 81.280 (39,94×) |

## Tempo até o alarme no pior caso, a 2.035 pacotes/s (ms)

![Tempo até o alarme no pior caso, a 2.035 pacotes/s (ms)](figuras/tabela-tempo-ate-o-alarme-por-pacotes-por-chamada.png)

| Modelo | B = 1 | B = 32 | B = 1.024 | B = 18.925 |
|---|---|---|---|---|
| DecisionTree | fila cresce | 19,5 | 508,3 | 9.334,8 |
| LDA | fila cresce | 20,1 | 509,2 | 9.346,4 |
| GradientBoosting | fila cresce | 20,6 | 512,8 | 9.389,6 |
| GaussianNB | fila cresce | 21,9 | 511,9 | 9.366,0 |
| QDA | fila cresce | 22,0 | 513,3 | 9.380,0 |
| SVM | fila cresce | fila cresce | 842,9 | 15.201,9 |
| RandomForest | fila cresce | fila cresce | 541,5 | 9.533,5 |

## Menor lote que sustenta 2.035 pacotes/s (estimado)

![Menor lote que sustenta 2.035 pacotes/s (estimado)](figuras/tabela-menor-lote-que-acompanha-o-ataque.png)

| Modelo | Lotes medidos que cercam | Custo fixo por chamada (µs) | Custo por pacote a mais (µs) | Menor lote (estimado) | Tempo até o alarme, pior caso (ms) |
|---|---|---|---|---|---|
| DecisionTree | 1 → 32 | 3.561 | 2,5 | 8 | 7,5 |
| LDA | 1 → 32 | 4.129 | 3,3 | 9 | 8,6 |
| GradientBoosting | 1 → 32 | 4.250 | 12,2 | 9 | 8,8 |
| GaussianNB | 1 → 32 | 5.875 | 5,0 | 13 | 12,3 |
| QDA | 1 → 32 | 5.932 | 6,0 | 13 | 12,4 |
| SVM | 32 → 1.024 | 6.558 | 309,5 | 37 | 36,2 |
| RandomForest | 32 → 1.024 | 23.392 | 10,0 | 49 | 48,0 |

## Custo por chamada relativo à árvore de decisão

![Custo por chamada relativo à árvore de decisão](figuras/tabela-custo-relativo-a-arvore-de-decisao.png)

| Modelo | B = 1 | B = 32 | B = 1.024 | B = 18.925 |
|---|---|---|---|---|
| DecisionTree | 1,00× | 1,00× | 1,00× | 1,00× |
| LDA | 1,16× | 1,16× | 1,20× | 1,29× |
| GradientBoosting | 1,20× | 1,27× | 1,70× | 2,59× |
| GaussianNB | 1,65× | 1,66× | 1,76× | 1,90× |
| QDA | 1,67× | 1,68× | 2,01× | 2,30× |
| SVM | 1,89× | 4,52× | 66,44× | 169,66× |
| RandomForest | 6,42× | 6,51× | 6,91× | 6,75× |

## Capacidade em processo, um pacote por pedido

![Capacidade em processo, um pacote por pedido](figuras/tabela-capacidade-em-processo.png)

| Modelo | Processos | Capacidade (pacotes/s), mediana | Mínima – máxima | 1 / latência média com 1 pacote | Diferença | Capacidade ÷ 2.035 |
|---|---|---|---|---|---|---|
| DecisionTree | 3 | 278 | 278 – 278 | 281 | -0,9% | 0,137× |
| LDA | 3 | 239 | 239 – 239 | 242 | -1,2% | 0,117× |
| GradientBoosting | 3 | 234 | 234 – 234 | 235 | -0,3% | 0,115× |

## Precisão do IC e condições da varredura de 24/11

![Precisão do IC e condições da varredura de 24/11](figuras/tabela-precisao-e-condicoes-da-varredura-de-lote.png)

| Modelo | Pacotes por chamada | Meia-largura do p95 | p95 dentro de 1% | Meia-largura da média | Temperatura antes (°C) | Processos com throttling | Faltas de página maiores |
|---|---|---|---|---|---|---|---|
| DecisionTree | 32 | ±0,80% | sim | ±0,54% | 59,4 – 73,5 | 0 | 0 |
| DecisionTree | 1.024 | ±1,47% | não | ±0,97% | 71,6 – 75,5 | 0 | 0 |
| DecisionTree | 18.925 | ±4,58% | não | ±0,70% | 73,5 – 76,9 | 0 | 0 |
| LDA | 32 | ±0,78% | sim | ±0,60% | 65,7 – 75,0 | 0 | 0 |
| LDA | 1.024 | ±2,06% | não | ±0,94% | 66,7 – 71,6 | 0 | 0 |
| LDA | 18.925 | ±3,64% | não | ±1,38% | 68,2 – 76,0 | 0 | 0 |
| GradientBoosting | 32 | ±0,54% | sim | ±0,37% | 63,8 – 74,5 | 0 | 0 |
| GradientBoosting | 1.024 | ±0,85% | sim | ±0,47% | 65,2 – 75,0 | 0 | 0 |
| GradientBoosting | 18.925 | ±0,89% | sim | ±0,15% | 68,2 – 74,0 | 0 | 0 |
| GaussianNB | 32 | ±0,60% | sim | ±0,43% | 66,2 – 75,5 | 0 | 0 |
| GaussianNB | 1.024 | ±0,39% | sim | ±0,38% | 70,6 – 77,4 | 0 | 0 |
| GaussianNB | 18.925 | ±2,34% | não | ±0,61% | 69,6 – 76,0 | 0 | 0 |
| QDA | 32 | ±1,41% | não | ±0,91% | 57,0 – 76,4 | 0 | 0 |
| QDA | 1.024 | ±3,38% | não | ±0,88% | 59,9 – 74,5 | 0 | 0 |
| QDA | 18.925 | ±1,02% | não | ±0,40% | 64,3 – 74,0 | 0 | 0 |
| SVM | 32 | ±0,77% | sim | ±0,50% | 65,2 – 74,0 | 0 | 0 |
| SVM | 1.024 | ±3,45% | não | ±1,70% | 60,4 – 75,5 | 0 | 0 |
| SVM | 18.925 | ±0,75% | sim | ±0,50% | 68,7 – 75,0 | 0 | 0 |
| RandomForest | 32 | ±0,98% | sim | ±0,57% | 71,1 – 76,9 | 0 | 0 |
| RandomForest | 1.024 | ±0,79% | sim | ±0,60% | 68,2 – 75,0 | 0 | 0 |
| RandomForest | 18.925 | ±0,27% | sim | ±0,16% | 65,2 – 74,5 | 0 | 0 |
