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
| DecisionTree | 1.024 | 30 × 200 | 4.842 [4.827; 4.860] | 5.030 [5.015; 5.063] | ±0,48% | 4,73 |
| DecisionTree | 18.925 | 30 × 20 | 34.640 [34.492; 34.848] | 36.118 [34.957; 37.138] | ±3,02% | 1,83 |
| LDA | 1 | 6 × 10.000 | 4.132 [4.108; 4.153] | 4.252 [4.215; 4.281] | ±0,77% | 4.132,3 |
| LDA | 32 | 6 × 2.000 | 4.236 [4.211; 4.261] | 4.363 [4.324; 4.393] | ±0,78% | 132,4 |
| LDA | 1.024 | 30 × 200 | 5.854 [5.834; 5.878] | 6.058 [6.011; 6.114] | ±0,85% | 5,72 |
| LDA | 18.925 | 30 × 20 | 44.725 [44.488; 45.022] | 46.932 [45.049; 47.187] | ±2,28% | 2,36 |
| GradientBoosting | 1 | 6 × 10.000 | 4.262 [4.248; 4.276] | 4.371 [4.347; 4.390] | ±0,49% | 4.261,9 |
| GradientBoosting | 32 | 6 × 2.000 | 4.639 [4.623; 4.657] | 4.848 [4.822; 4.874] | ±0,54% | 145,0 |
| GradientBoosting | 1.024 | 6 × 200 | 8.260 [8.225; 8.304] | 9.564 [9.485; 9.646] | ±0,85% | 8,07 |
| GradientBoosting | 18.925 | 6 × 20 | 89.449 [89.329; 89.591] | 89.831 [89.182; 90.789] | ±0,89% | 4,73 |
| GaussianNB | 1 | 6 × 10.000 | 5.880 [5.861; 5.897] | 6.021 [5.991; 6.044] | ±0,44% | 5.879,7 |
| GaussianNB | 32 | 6 × 2.000 | 6.035 [6.010; 6.062] | 6.185 [6.142; 6.216] | ±0,60% | 188,6 |
| GaussianNB | 1.024 | 6 × 200 | 8.546 [8.515; 8.580] | 8.721 [8.675; 8.743] | ±0,39% | 8,35 |
| GaussianNB | 18.925 | 30 × 20 | 65.334 [65.161; 65.564] | 66.880 [65.695; 67.923] | ±1,67% | 3,45 |
| QDA | 1 | 6 × 10.000 | 5.938 [5.908; 5.967] | 6.087 [6.031; 6.125] | ±0,77% | 5.938,2 |
| QDA | 32 | 30 × 2.000 | 6.145 [6.128; 6.160] | 6.300 [6.271; 6.316] | ±0,36% | 192,0 |
| QDA | 1.024 | 30 × 200 | 9.816 [9.787; 9.847] | 10.045 [9.986; 10.090] | ±0,52% | 9,59 |
| QDA | 18.925 | 30 × 20 | 79.861 [79.702; 80.035] | 80.805 [80.299; 81.183] | ±0,55% | 4,22 |
| SVM | 1 | 6 × 10.000 | 6.721 [6.690; 6.751] | 6.855 [6.801; 6.888] | ±0,63% | 6.721,3 |
| SVM | 32 | 6 × 2.000 | 16.461 [16.382; 16.548] | 16.721 [16.526; 16.785] | ±0,77% | 514,4 |
| SVM | 1.024 | 30 × 200 | 323.939 [321.502; 327.189] | 339.433 [323.091; 360.746] | ±5,55% | 316,3 |
| SVM | 18.925 | 6 × 20 | 5.848.331 [5.819.555; 5.877.488] | 5.902.111 [5.816.426; 5.905.251] | ±0,75% | 309,0 |
| RandomForest | 1 | 10 × 10.000 | 22.873 [22.762; 22.998] | 23.363 [23.023; 23.453] | ±0,92% | 22.873,4 |
| RandomForest | 32 | 6 × 2.000 | 23.713 [23.592; 23.862] | 24.467 [24.185; 24.662] | ±0,98% | 741,0 |
| RandomForest | 1.024 | 6 × 200 | 33.656 [33.466; 33.869] | 38.340 [38.067; 38.669] | ±0,79% | 32,9 |
| RandomForest | 18.925 | 6 × 20 | 232.837 [232.448; 233.197] | 233.723 [232.943; 234.226] | ±0,27% | 12,3 |

## Vazão (pacotes/s) e razão sobre o p99 da taxa por segundo na captura (2.035)

![Vazão (pacotes/s) e razão sobre o p99 da taxa por segundo na captura (2.035)](figuras/tabela-vazao-por-pacotes-por-chamada.png)

| Modelo | B = 1 | B = 32 | B = 1.024 | B = 18.925 |
|---|---|---|---|---|
| DecisionTree | 281 (0,14×) | 8.787 (4,32×) | 211.503 (103,93×) | 546.340 (268,47×) |
| LDA | 242 (0,12×) | 7.555 (3,71×) | 174.916 (85,95×) | 423.143 (207,93×) |
| GradientBoosting | 235 (0,12×) | 6.898 (3,39×) | 123.972 (60,92×) | 211.574 (103,97×) |
| GaussianNB | 170 (0,08×) | 5.302 (2,61×) | 119.818 (58,88×) | 289.666 (142,34×) |
| QDA | 168 (0,08×) | 5.208 (2,56×) | 104.316 (51,26×) | 236.973 (116,45×) |
| SVM | 149 (0,07×) | 1.944 (0,96×) | 3.161 (1,55×) | 3.236 (1,59×) |
| RandomForest | 44 (0,02×) | 1.349 (0,66×) | 30.426 (14,95×) | 81.280 (39,94×) |

## Tempo até o alarme no pior caso, a 2.035 pacotes/s (ms)

![Tempo até o alarme no pior caso, a 2.035 pacotes/s (ms)](figuras/tabela-tempo-ate-o-alarme-por-pacotes-por-chamada.png)

| Modelo | B = 1 | B = 32 | B = 1.024 | B = 18.925 |
|---|---|---|---|---|
| DecisionTree | fila cresce | 19,5 | 508,2 | 9.335,9 |
| LDA | fila cresce | 20,1 | 509,3 | 9.346,7 |
| GradientBoosting | fila cresce | 20,6 | 512,8 | 9.389,6 |
| GaussianNB | fila cresce | 21,9 | 511,9 | 9.366,6 |
| QDA | fila cresce | 22,0 | 513,2 | 9.380,6 |
| SVM | fila cresce | fila cresce | 842,6 | 15.201,9 |
| RandomForest | fila cresce | fila cresce | 541,5 | 9.533,5 |

## Menor lote que sustenta 2.035 pacotes/s (estimado)

![Menor lote que sustenta 2.035 pacotes/s (estimado)](figuras/tabela-menor-lote-que-acompanha-o-ataque.png)

| Modelo | Lotes medidos que cercam | Custo fixo por chamada (µs) | Custo por pacote a mais (µs) | Menor lote (estimado) | Tempo até o alarme, pior caso (ms) |
|---|---|---|---|---|---|
| DecisionTree | 1 → 32 | 3.561 | 2,5 | 8 | 7,5 |
| LDA | 1 → 32 | 4.129 | 3,3 | 9 | 8,6 |
| GradientBoosting | 1 → 32 | 4.250 | 12,2 | 9 | 8,8 |
| GaussianNB | 1 → 32 | 5.875 | 5,0 | 13 | 12,3 |
| QDA | 1 → 32 | 5.931 | 6,7 | 13 | 12,4 |
| SVM | 32 → 1.024 | 6.542 | 310,0 | 37 | 36,2 |
| RandomForest | 32 → 1.024 | 23.392 | 10,0 | 49 | 48,0 |

## Custo por chamada relativo à árvore de decisão

![Custo por chamada relativo à árvore de decisão](figuras/tabela-custo-relativo-a-arvore-de-decisao.png)

| Modelo | B = 1 | B = 32 | B = 1.024 | B = 18.925 |
|---|---|---|---|---|
| DecisionTree | 1,00× | 1,00× | 1,00× | 1,00× |
| LDA | 1,16× | 1,16× | 1,21× | 1,29× |
| GradientBoosting | 1,20× | 1,27× | 1,71× | 2,58× |
| GaussianNB | 1,65× | 1,66× | 1,77× | 1,89× |
| QDA | 1,67× | 1,69× | 2,03× | 2,31× |
| SVM | 1,89× | 4,52× | 66,91× | 168,83× |
| RandomForest | 6,42× | 6,51× | 6,95× | 6,72× |

## Capacidade em processo, um pacote por pedido

![Capacidade em processo, um pacote por pedido](figuras/tabela-capacidade-em-processo.png)

| Modelo | Processos | Capacidade (pacotes/s), mediana | Mínima – máxima | 1 / latência média com 1 pacote | Diferença | Capacidade ÷ 2.035 |
|---|---|---|---|---|---|---|
| DecisionTree | 3 | 278 | 278 – 278 | 281 | -0,9% | 0,137× |
| LDA | 3 | 239 | 239 – 239 | 242 | -1,2% | 0,117× |
| GradientBoosting | 3 | 234 | 234 – 234 | 235 | -0,3% | 0,115× |
| GaussianNB | 3 | 169 | 169 – 169 | 170 | -0,5% | 0,083× |
| QDA | 3 | 166 | 166 – 169 | 168 | -1,6% | 0,081× |
| SVM | 3 | 149 | 145 – 149 | 149 | -0,1% | 0,073× |
| RandomForest | 3 | 44 | 43 – 44 | 44 | 1,5% | 0,022× |

## Precisão do IC e condições da varredura de 24/11

![Precisão do IC e condições da varredura de 24/11](figuras/tabela-precisao-e-condicoes-da-varredura-de-lote.png)

| Modelo | Pacotes por chamada | Meia-largura do p95 | p95 dentro de 1% | Meia-largura da média | Temperatura antes (°C) | Processos com throttling | Faltas de página maiores |
|---|---|---|---|---|---|---|---|
| DecisionTree | 32 | ±0,80% | sim | ±0,54% | 59,4 – 73,5 | 0 | 0 |
| DecisionTree | 1.024 | ±0,48% | sim | ±0,34% | 71,1 – 75,5 | 0 | 0 |
| DecisionTree | 18.925 | ±3,02% | não | ±0,51% | 70,6 – 76,9 | 0 | 0 |
| LDA | 32 | ±0,78% | sim | ±0,60% | 65,7 – 75,0 | 0 | 0 |
| LDA | 1.024 | ±0,85% | sim | ±0,38% | 66,7 – 74,0 | 0 | 0 |
| LDA | 18.925 | ±2,28% | não | ±0,60% | 68,2 – 76,0 | 0 | 0 |
| GradientBoosting | 32 | ±0,54% | sim | ±0,37% | 63,8 – 74,5 | 0 | 0 |
| GradientBoosting | 1.024 | ±0,85% | sim | ±0,47% | 65,2 – 75,0 | 0 | 0 |
| GradientBoosting | 18.925 | ±0,89% | sim | ±0,15% | 68,2 – 74,0 | 0 | 0 |
| GaussianNB | 32 | ±0,60% | sim | ±0,43% | 66,2 – 75,5 | 0 | 0 |
| GaussianNB | 1.024 | ±0,39% | sim | ±0,38% | 70,6 – 77,4 | 0 | 0 |
| GaussianNB | 18.925 | ±1,67% | não | ±0,31% | 69,6 – 76,0 | 0 | 0 |
| QDA | 32 | ±0,36% | sim | ±0,26% | 57,0 – 76,4 | 0 | 0 |
| QDA | 1.024 | ±0,52% | sim | ±0,31% | 59,9 – 74,5 | 0 | 0 |
| QDA | 18.925 | ±0,55% | sim | ±0,21% | 64,3 – 74,5 | 0 | 0 |
| SVM | 32 | ±0,77% | sim | ±0,50% | 65,2 – 74,0 | 0 | 0 |
| SVM | 1.024 | ±5,55% | não | ±0,88% | 60,4 – 79,4 | 0 | 0 |
| SVM | 18.925 | ±0,75% | sim | ±0,50% | 68,7 – 75,0 | 0 | 0 |
| RandomForest | 32 | ±0,98% | sim | ±0,57% | 71,1 – 76,9 | 0 | 0 |
| RandomForest | 1.024 | ±0,79% | sim | ±0,60% | 68,2 – 75,0 | 0 | 0 |
| RandomForest | 18.925 | ±0,27% | sim | ±0,16% | 65,2 – 74,5 | 0 | 0 |
