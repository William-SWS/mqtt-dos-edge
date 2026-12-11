# um-quinto-de-nucleo-e-256-mib: contra o sem limite (rasp, 2026-12-03)

Perfil na matriz: `um-quinto-de-nucleo-256-mib`. Processos por condição: 6. Gerado por `../gerar_tabelas_e_figuras.py`.

## Latência por chamada (1 pacote)

| Modelo | p50 sem limite (µs) | p50 no perfil (µs) | média no perfil (µs) | média ÷ sem limite | p95 no perfil (µs) [IC95%] | degradação do p95 [IC95%] |
|---|---|---|---|---|---|---|
| Decision tree | 3.559 | 3.581 | 18.193 | 5,07 | 84.406 [83.145; 85.448] | 22,78 [22,62; 22,90] |
| LDA | 4.119 | 4.174 | 21.131 | 5,08 | 85.680 [85.188; 86.875] | 20,01 [19,85; 20,19] |
| Gradient boosting | 4.246 | 4.293 | 21.768 | 5,09 | 84.917 [84.242; 87.337] | 19,33 [19,25; 19,84] |
| Gaussian naive Bayes | 5.821 | 5.939 | 29.962 | 5,11 | 88.156 [86.308; 89.185] | 14,67 [14,37; 14,80] |
| QDA | 5.898 | 6.010 | 30.309 | 5,10 | 88.072 [86.634; 89.070] | 14,45 [14,30; 14,65] |
| SVM | 6.709 | 6.760 | 33.992 | 5,03 | 88.617 [87.121; 89.428] | 12,86 [12,72; 13,01] |
| Random forest | 22.650 | 103.903 | 116.431 | 5,08 | 185.184 [183.782; 186.000] | 7,74 [7,66; 7,85] |

## Recursos medidos a cada segundo

| Modelo | pico de memória, cgroup (MiB) | PSS máximo (MiB) | pico ÷ teto de RAM | temperatura durante (°C) | frequência durante (MHz) | amostras em throttling | pausas por cota, mediana por célula |
|---|---|---|---|---|---|---|---|
| Decision tree | 111 – 111 | 130 – 130 | 0,43 | 55,0 – 67,2 | 1.800 – 1.800 | 0 | 2.361 |
| LDA | 111 – 111 | 129 – 130 | 0,43 | 53,6 – 66,7 | 1.800 – 1.800 | 0 | 2.666 |
| Gradient boosting | 113 – 113 | 131 – 131 | 0,44 | 56,0 – 67,2 | 1.800 – 1.800 | 0 | 2.741 |
| Gaussian naive Bayes | 111 – 111 | 129 – 129 | 0,43 | 55,5 – 66,7 | 1.800 – 1.800 | 0 | 3.566 |
| QDA | 111 – 111 | 129 – 130 | 0,43 | 55,5 – 66,7 | 1.800 – 1.800 | 0 | 3.601 |
| SVM | 112 – 112 | 130 – 130 | 0,44 | 54,5 – 67,2 | 1.800 – 1.800 | 0 | 3.976 |
| Random forest | 119 – 119 | 138 – 138 | 0,47 | 56,0 – 66,7 | 1.800 – 1.800 | 0 | 12.396 |
