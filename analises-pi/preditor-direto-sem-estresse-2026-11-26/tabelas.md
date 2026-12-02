# Tabelas: preditor direto contra o Pipeline, sem estresse (rasp)

Geradas por `gerar_tabelas_e_figuras.py`. Cada tabela também está em PNG (texto em inglês) em `figuras/`. B = pacotes
por chamada. **Preditor direto:** rodadas de 2026-11-26 (6 processos por lote, 3 por capacidade; o SVM direto só com
B = 1 e 32). **Pipeline:** B = 1 da rodada final de 15/11; os outros lotes e a capacidade das rodadas de 24/11 e 26/11
(6 ou 30 processos por lote; ver a coluna de processos). IC95% por bootstrap de dois níveis (processos e blocos de 29
chamadas). As predições do preditor direto são idênticas às do Pipeline nas 18.925 linhas do teste, conferidas no
início de cada processo. "—" = não medido. Definições no `README.md`.

## Latência por chamada, Pipeline contra preditor direto

![Latência por chamada, Pipeline contra preditor direto](figuras/tabela-latencia-por-chamada-pipeline-contra-preditor-direto.png)

| Modelo | Preditor | Pacotes por chamada | Processos | Média (µs) [IC95%] | p95 (µs) [IC95%] | Pipeline ÷ direto (média) |
|---|---|---|---|---|---|---|
| DecisionTree | Pipeline | 1 | 6 | 3.564 [3.548; 3.581] | 3.674 [3.645; 3.695] | — |
| DecisionTree | Pipeline | 32 | 6 | 3.642 [3.621; 3.660] | 3.754 [3.721; 3.781] | — |
| DecisionTree | Pipeline | 1.024 | 30 | 4.842 [4.827; 4.860] | 5.030 [5.015; 5.063] | — |
| DecisionTree | Pipeline | 18.925 | 30 | 34.640 [34.492; 34.848] | 36.118 [34.957; 37.138] | — |
| DecisionTree | direto | 1 | 6 | 51,5 [51,4; 51,7] | 52,8 [52,5; 52,9] | 69,19× |
| DecisionTree | direto | 32 | 6 | 148,0 [146,3; 149,7] | 169,9 [168,9; 170,6] | 24,61× |
| DecisionTree | direto | 1.024 | 6 | 4.000 [3.941; 4.070] | 4.807 [4.572; 4.906] | 1,21× |
| DecisionTree | direto | 18.925 | 6 | 102.942 [100.806; 105.039] | 103.319 [101.139; 109.540] | 0,34× |
| LDA | Pipeline | 1 | 6 | 4.132 [4.108; 4.153] | 4.252 [4.215; 4.281] | — |
| LDA | Pipeline | 32 | 6 | 4.236 [4.211; 4.261] | 4.363 [4.324; 4.393] | — |
| LDA | Pipeline | 1.024 | 30 | 5.854 [5.834; 5.878] | 6.058 [6.011; 6.114] | — |
| LDA | Pipeline | 18.925 | 30 | 44.725 [44.488; 45.022] | 46.932 [45.049; 47.187] | — |
| LDA | direto | 1 | 6 | 79,1 [78,9; 79,3] | 79,9 [79,1; 80,9] | 52,24× |
| LDA | direto | 32 | 6 | 99,7 [99,4; 100,0] | 101,3 [100,6; 102,1] | 42,47× |
| LDA | direto | 1.024 | 6 | 565,8 [554,3; 582,5] | 634,6 [550,4; 797,3] | 10,35× |
| LDA | direto | 18.925 | 6 | 14.671 [14.500; 14.852] | 15.045 [14.633; 15.248] | 3,05× |
| GradientBoosting | Pipeline | 1 | 6 | 4.262 [4.248; 4.276] | 4.371 [4.347; 4.390] | — |
| GradientBoosting | Pipeline | 32 | 6 | 4.639 [4.623; 4.657] | 4.848 [4.822; 4.874] | — |
| GradientBoosting | Pipeline | 1.024 | 6 | 8.260 [8.225; 8.304] | 9.564 [9.485; 9.646] | — |
| GradientBoosting | Pipeline | 18.925 | 6 | 89.449 [89.329; 89.591] | 89.831 [89.182; 90.789] | — |
| GradientBoosting | direto | 1 | 6 | 575,5 [573,2; 578,3] | 600,8 [595,9; 604,4] | 7,41× |
| GradientBoosting | direto | 32 | 6 | 1.388 [1.375; 1.406] | 1.514 [1.435; 1.623] | 3,34× |
| GradientBoosting | direto | 1.024 | 6 | 33.544 [33.402; 33.699] | 35.564 [35.178; 35.946] | 0,25× |
| GradientBoosting | direto | 18.925 | 6 | 680.983 [678.817; 683.586] | 688.551 [682.839; 692.312] | 0,13× |
| GaussianNB | Pipeline | 1 | 6 | 5.880 [5.861; 5.897] | 6.021 [5.991; 6.044] | — |
| GaussianNB | Pipeline | 32 | 6 | 6.035 [6.010; 6.062] | 6.185 [6.142; 6.216] | — |
| GaussianNB | Pipeline | 1.024 | 6 | 8.546 [8.515; 8.580] | 8.721 [8.675; 8.743] | — |
| GaussianNB | Pipeline | 18.925 | 30 | 65.334 [65.161; 65.564] | 66.880 [65.695; 67.923] | — |
| GaussianNB | direto | 1 | 6 | 339,5 [338,0; 341,6] | 351,7 [344,6; 361,8] | 17,32× |
| GaussianNB | direto | 32 | 6 | 402,3 [398,9; 406,5] | 419,3 [407,0; 445,0] | 15,00× |
| GaussianNB | direto | 1.024 | 6 | 1.828 [1.806; 1.860] | 1.942 [1.880; 1.957] | 4,68× |
| GaussianNB | direto | 18.925 | 6 | 46.374 [46.045; 46.727] | 46.972 [45.759; 48.398] | 1,41× |
| QDA | Pipeline | 1 | 6 | 5.938 [5.908; 5.967] | 6.087 [6.031; 6.125] | — |
| QDA | Pipeline | 32 | 30 | 6.145 [6.128; 6.160] | 6.300 [6.271; 6.316] | — |
| QDA | Pipeline | 1.024 | 30 | 9.816 [9.787; 9.847] | 10.045 [9.986; 10.090] | — |
| QDA | Pipeline | 18.925 | 30 | 79.861 [79.702; 80.035] | 80.805 [80.299; 81.183] | — |
| QDA | direto | 1 | 6 | 182,2 [181,7; 182,7] | 190,6 [187,9; 191,6] | 32,60× |
| QDA | direto | 32 | 6 | 256,3 [255,6; 257,0] | 268,5 [267,5; 269,8] | 23,97× |
| QDA | direto | 1.024 | 6 | 2.217 [2.192; 2.253] | 2.341 [2.277; 2.376] | 4,43× |
| QDA | direto | 18.925 | 6 | 63.486 [63.307; 63.662] | 64.020 [63.271; 65.224] | 1,26× |
| SVM | Pipeline | 1 | 6 | 6.721 [6.690; 6.751] | 6.855 [6.801; 6.888] | — |
| SVM | Pipeline | 32 | 6 | 16.461 [16.382; 16.548] | 16.721 [16.526; 16.785] | — |
| SVM | Pipeline | 1.024 | 30 | 323.939 [321.502; 327.189] | 339.433 [323.091; 360.746] | — |
| SVM | Pipeline | 18.925 | 6 | 5.848.331 [5.819.555; 5.877.488] | 5.902.111 [5.816.426; 5.905.251] | — |
| SVM | direto | 1 | 6 | 977,5 [971,4; 984,3] | 1.039,4 [1.024,0; 1.051,2] | 6,88× |
| SVM | direto | 32 | 6 | 37.861 [37.615; 38.138] | 38.452 [37.674; 38.539] | 0,43× |
| RandomForest | Pipeline | 1 | 10 | 22.873 [22.762; 22.998] | 23.363 [23.023; 23.453] | — |
| RandomForest | Pipeline | 32 | 6 | 23.713 [23.592; 23.862] | 24.467 [24.185; 24.662] | — |
| RandomForest | Pipeline | 1.024 | 6 | 33.656 [33.466; 33.869] | 38.340 [38.067; 38.669] | — |
| RandomForest | Pipeline | 18.925 | 6 | 232.837 [232.448; 233.197] | 233.723 [232.943; 234.226] | — |
| RandomForest | direto | 1 | 6 | 736,4 [730,4; 742,6] | 930,7 [925,5; 935,5] | 31,06× |
| RandomForest | direto | 32 | 6 | 3.155 [3.133; 3.180] | 3.848 [3.806; 3.877] | 7,52× |
| RandomForest | direto | 1.024 | 6 | 83.863 [83.632; 84.086] | 89.488 [89.133; 89.706] | 0,40× |
| RandomForest | direto | 18.925 | 6 | 1.470.298 [1.461.249; 1.477.878] | 1.488.081 [1.471.775; 1.489.462] | 0,16× |

## Vazão (pacotes/s) e razão sobre o p99 da taxa por segundo na captura (2.035)

![Vazão (pacotes/s) e razão sobre o p99 da taxa por segundo na captura (2.035)](figuras/tabela-vazao-pipeline-contra-preditor-direto.png)

| Modelo | Preditor | B = 1 | B = 32 | B = 1.024 | B = 18.925 |
|---|---|---|---|---|---|
| DecisionTree | Pipeline | 281 (0,14×) | 8.787 (4,32×) | 211.503 (103,93×) | 546.340 (268,47×) |
| DecisionTree | direto | 19.413 (9,54×) | 216.215 (106,25×) | 256.020 (125,81×) | 183.842 (90,34×) |
| LDA | Pipeline | 242 (0,12×) | 7.555 (3,71×) | 174.916 (85,95×) | 423.143 (207,93×) |
| LDA | direto | 12.643 (6,21×) | 320.876 (157,68×) | 1.809.817 (889,35×) | 1.289.992 (633,90×) |
| GradientBoosting | Pipeline | 235 (0,12×) | 6.898 (3,39×) | 123.972 (60,92×) | 211.574 (103,97×) |
| GradientBoosting | direto | 1.738 (0,85×) | 23.053 (11,33×) | 30.527 (15,00×) | 27.791 (13,66×) |
| GaussianNB | Pipeline | 170 (0,08×) | 5.302 (2,61×) | 119.818 (58,88×) | 289.666 (142,34×) |
| GaussianNB | direto | 2.945 (1,45×) | 79.539 (39,09×) | 560.237 (275,30×) | 408.091 (200,54×) |
| QDA | Pipeline | 168 (0,08×) | 5.208 (2,56×) | 104.316 (51,26×) | 236.973 (116,45×) |
| QDA | direto | 5.490 (2,70×) | 124.853 (61,35×) | 461.838 (226,95×) | 298.100 (146,49×) |
| SVM | Pipeline | 149 (0,07×) | 1.944 (0,96×) | 3.161 (1,55×) | 3.236 (1,59×) |
| SVM | direto | 1.023 (0,50×) | 845 (0,42×) | — | — |
| RandomForest | Pipeline | 44 (0,02×) | 1.349 (0,66×) | 30.426 (14,95×) | 81.280 (39,94×) |
| RandomForest | direto | 1.358 (0,67×) | 10.142 (4,98×) | 12.210 (6,00×) | 12.872 (6,33×) |

## Tempo até o alarme no pior caso, a 2.035 pacotes/s (ms)

![Tempo até o alarme no pior caso, a 2.035 pacotes/s (ms)](figuras/tabela-tempo-ate-o-alarme-pipeline-contra-preditor-direto.png)

| Modelo | Preditor | B = 1 | B = 32 | B = 1.024 | B = 18.925 |
|---|---|---|---|---|---|
| DecisionTree | Pipeline | fila cresce | 19,5 | 508,2 | 9.335,9 |
| DecisionTree | direto | 0,54 | 15,9 | 508,0 | 9.403,1 |
| LDA | Pipeline | fila cresce | 20,1 | 509,3 | 9.346,7 |
| LDA | direto | 0,57 | 15,8 | 503,8 | 9.314,8 |
| GradientBoosting | Pipeline | fila cresce | 20,6 | 512,8 | 9.389,6 |
| GradientBoosting | direto | fila cresce | 17,2 | 538,8 | 9.988,3 |
| GaussianNB | Pipeline | fila cresce | 21,9 | 511,9 | 9.366,6 |
| GaussianNB | direto | 0,84 | 16,1 | 505,1 | 9.346,7 |
| QDA | Pipeline | fila cresce | 22,0 | 513,2 | 9.380,6 |
| QDA | direto | 0,68 | 16,0 | 505,5 | 9.363,8 |
| SVM | Pipeline | fila cresce | fila cresce | 842,6 | 15.201,9 |
| SVM | direto | fila cresce | fila cresce | — | — |
| RandomForest | Pipeline | fila cresce | fila cresce | 541,5 | 9.533,5 |
| RandomForest | direto | fila cresce | 19,6 | 592,7 | 10.787,8 |

## Capacidade em processo, um pacote por pedido

![Capacidade em processo, um pacote por pedido](figuras/tabela-capacidade-pipeline-contra-preditor-direto.png)

| Modelo | Preditor | Processos | Capacidade (pacotes/s), mediana | Mínima – máxima | 1 ÷ latência média com 1 pacote | Diferença | Capacidade ÷ 2.035 | Direto ÷ Pipeline |
|---|---|---|---|---|---|---|---|---|
| DecisionTree | Pipeline | 3 | 278 | 278 – 278 | 281 | -0,9% | 0,14× | — |
| DecisionTree | direto | 3 | 16.818 | 16.818 – 17.298 | 19.413 | -13,4% | 8,26× | 60,5× |
| LDA | Pipeline | 3 | 239 | 239 – 239 | 242 | -1,2% | 0,12× | — |
| LDA | direto | 3 | 11.666 | 11.666 – 11.666 | 12.643 | -7,7% | 5,73× | 48,8× |
| GradientBoosting | Pipeline | 3 | 234 | 234 – 234 | 235 | -0,3% | 0,11× | — |
| GradientBoosting | direto | 3 | 1.722 | 1.722 – 1.722 | 1.738 | -0,9% | 0,85× | 7,4× |
| GaussianNB | Pipeline | 3 | 169 | 169 – 169 | 170 | -0,5% | 0,08× | — |
| GaussianNB | direto | 3 | 2.857 | 2.857 – 2.857 | 2.945 | -3,0% | 1,40× | 16,9× |
| QDA | Pipeline | 3 | 166 | 166 – 169 | 168 | -1,6% | 0,08× | — |
| QDA | direto | 3 | 5.306 | 5.159 – 5.306 | 5.490 | -3,3% | 2,61× | 32,0× |
| SVM | Pipeline | 3 | 149 | 145 – 149 | 149 | -0,1% | 0,07× | — |
| SVM | direto | 3 | 1.009 | 1.009 – 1.009 | 1.023 | -1,4% | 0,50× | 6,8× |
| RandomForest | Pipeline | 3 | 44 | 43 – 44 | 44 | 1,5% | 0,02× | — |
| RandomForest | direto | 3 | 1.161 | 1.161 – 1.195 | 1.358 | -14,5% | 0,57× | 26,2× |

## Precisão do IC e condições das rodadas do preditor direto (26/11)

![Precisão do IC e condições das rodadas do preditor direto (26/11)](figuras/tabela-precisao-e-condicoes-do-preditor-direto.png)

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
| GradientBoosting | 1 | 6 × 10.000 | ±0,71% | sim | ±0,44% | 62,8 – 72,1 | 0 | 0 |
| GradientBoosting | 32 | 6 × 2.000 | ±6,20% | não | ±1,12% | 54,0 – 71,6 | 0 | 0 |
| GradientBoosting | 1.024 | 6 × 200 | ±1,08% | não | ±0,44% | 67,7 – 71,6 | 0 | 0 |
| GradientBoosting | 18.925 | 6 × 20 | ±0,69% | sim | ±0,35% | 67,2 – 71,6 | 0 | 0 |
| GaussianNB | 1 | 6 × 10.000 | ±2,44% | não | ±0,53% | 62,8 – 70,1 | 0 | 0 |
| GaussianNB | 32 | 6 × 2.000 | ±4,54% | não | ±0,95% | 67,2 – 72,1 | 0 | 0 |
| GaussianNB | 1.024 | 6 × 200 | ±1,97% | não | ±1,48% | 69,1 – 72,1 | 0 | 0 |
| GaussianNB | 18.925 | 6 × 20 | ±2,81% | não | ±0,74% | 57,5 – 72,1 | 0 | 0 |
| QDA | 1 | 6 × 10.000 | ±0,97% | sim | ±0,28% | 62,3 – 69,1 | 0 | 0 |
| QDA | 32 | 6 × 2.000 | ±0,43% | sim | ±0,26% | 59,4 – 72,1 | 0 | 0 |
| QDA | 1.024 | 6 × 200 | ±2,12% | não | ±1,38% | 59,4 – 72,1 | 0 | 0 |
| QDA | 18.925 | 6 × 20 | ±1,53% | não | ±0,28% | 68,2 – 72,1 | 0 | 0 |
| SVM | 1 | 6 × 10.000 | ±1,30% | não | ±0,66% | 65,7 – 75,0 | 0 | 0 |
| SVM | 32 | 6 × 2.000 | ±1,12% | não | ±0,69% | 68,2 – 75,0 | 0 | 0 |
| RandomForest | 1 | 6 × 10.000 | ±0,54% | sim | ±0,82% | 57,5 – 72,5 | 0 | 0 |
| RandomForest | 32 | 6 × 2.000 | ±0,92% | sim | ±0,74% | 67,7 – 72,1 | 0 | 0 |
| RandomForest | 1.024 | 6 × 200 | ±0,32% | sim | ±0,27% | 65,7 – 72,1 | 0 | 0 |
| RandomForest | 18.925 | 6 × 20 | ±0,59% | sim | ±0,57% | 59,4 – 70,6 | 0 | 0 |
