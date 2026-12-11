# 1-nucleo-e-1024-mib: contra o sem limite (rasp, 2026-12-03)

Perfil na matriz: `um-nucleo-1024-mib`. Processos por condição: 6. Gerado por `../gerar_tabelas_e_figuras.py`.

## Latência por chamada (1 pacote)

| Modelo | p50 sem limite (µs) | p50 no perfil (µs) | média no perfil (µs) | média ÷ sem limite | p95 no perfil (µs) [IC95%] | degradação do p95 [IC95%] |
|---|---|---|---|---|---|---|
| Decision tree | 3.559 | 3.553 | 3.584 | 1,00 | 3.696 [3.674; 3.715] | 1,00 [0,99; 1,00] |
| LDA | 4.119 | 4.118 | 4.152 | 1,00 | 4.275 [4.220; 4.312] | 1,00 [0,99; 1,01] |
| Gradient boosting | 4.246 | 4.234 | 4.267 | 1,00 | 4.382 [4.338; 4.413] | 1,00 [0,99; 1,00] |
| Gaussian naive Bayes | 5.821 | 5.859 | 5.906 | 1,01 | 6.052 [6.023; 6.075] | 1,01 [1,00; 1,01] |
| QDA | 5.898 | 5.916 | 5.945 | 1,00 | 6.115 [5.983; 6.176] | 1,00 [0,99; 1,01] |
| SVM | 6.709 | 6.699 | 6.725 | 1,00 | 6.867 [6.755; 6.926] | 1,00 [0,99; 1,00] |
| Random forest | 22.650 | 22.581 | 22.770 | 0,99 | 23.786 [23.587; 23.994] | 0,99 [0,98; 1,01] |

## Recursos medidos a cada segundo

| Modelo | pico de memória, cgroup (MiB) | PSS máximo (MiB) | pico ÷ teto de RAM | temperatura durante (°C) | frequência durante (MHz) | amostras em throttling | pausas por cota, mediana por célula |
|---|---|---|---|---|---|---|---|
| Decision tree | 111 – 111 | 130 – 130 | 0,11 | 59,9 – 69,1 | 1.800 – 1.800 | 0 | 0 |
| LDA | 111 – 111 | 129 – 129 | 0,11 | 57,0 – 69,6 | 1.800 – 1.800 | 0 | 0 |
| Gradient boosting | 112 – 113 | 131 – 131 | 0,11 | 57,0 – 70,1 | 1.800 – 1.800 | 0 | 0 |
| Gaussian naive Bayes | 111 – 111 | 129 – 129 | 0,11 | 64,3 – 70,1 | 1.800 – 1.800 | 0 | 0 |
| QDA | 111 – 111 | 129 – 129 | 0,11 | 57,0 – 69,1 | 1.800 – 1.800 | 0 | 0 |
| SVM | 111 – 112 | 130 – 130 | 0,11 | 58,9 – 70,1 | 1.800 – 1.800 | 0 | 0 |
| Random forest | 119 – 119 | 138 – 138 | 0,12 | 58,4 – 72,5 | 1.800 – 1.800 | 0 | 0 |
