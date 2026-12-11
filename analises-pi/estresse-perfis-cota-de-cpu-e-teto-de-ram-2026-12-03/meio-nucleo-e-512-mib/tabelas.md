# meio-nucleo-e-512-mib: contra o sem limite (rasp, 2026-12-03)

Perfil na matriz: `meio-nucleo-512-mib`. Processos por condição: 6. Gerado por `../gerar_tabelas_e_figuras.py`.

## Latência por chamada (1 pacote)

| Modelo | p50 sem limite (µs) | p50 no perfil (µs) | média no perfil (µs) | média ÷ sem limite | p95 no perfil (µs) [IC95%] | degradação do p95 [IC95%] |
|---|---|---|---|---|---|---|
| Decision tree | 3.559 | 3.568 | 7.188 | 2,00 | 53.484 [52.147; 54.610] | 14,44 [14,06; 14,60] |
| LDA | 4.119 | 4.129 | 8.335 | 2,00 | 54.093 [52.390; 54.843] | 12,63 [12,31; 12,73] |
| Gradient boosting | 4.246 | 4.255 | 8.588 | 2,01 | 53.652 [52.815; 54.816] | 12,21 [12,14; 12,43] |
| Gaussian naive Bayes | 5.821 | 5.882 | 11.888 | 2,03 | 57.042 [55.741; 57.995] | 9,49 [9,39; 9,59] |
| QDA | 5.898 | 5.935 | 11.962 | 2,01 | 56.404 [55.154; 57.471] | 9,26 [9,16; 9,43] |
| SVM | 6.709 | 6.705 | 13.509 | 2,00 | 57.710 [56.475; 59.017] | 8,38 [8,19; 8,44] |
| Random forest | 22.650 | 23.045 | 45.856 | 2,00 | 75.620 [74.060; 76.012] | 3,16 [3,12; 3,20] |

## Recursos medidos a cada segundo

| Modelo | pico de memória, cgroup (MiB) | PSS máximo (MiB) | pico ÷ teto de RAM | temperatura durante (°C) | frequência durante (MHz) | amostras em throttling | pausas por cota, mediana por célula |
|---|---|---|---|---|---|---|---|
| Decision tree | 111 – 111 | 130 – 130 | 0,22 | 56,0 – 68,2 | 1.800 – 1.800 | 0 | 936 |
| LDA | 111 – 111 | 129 – 129 | 0,22 | 58,4 – 67,2 | 1.800 – 1.800 | 0 | 1.046 |
| Gradient boosting | 113 – 113 | 131 – 131 | 0,22 | 55,5 – 67,7 | 1.800 – 1.800 | 0 | 1.080 |
| Gaussian naive Bayes | 111 – 111 | 129 – 129 | 0,22 | 63,8 – 68,7 | 1.800 – 1.800 | 0 | 1.411 |
| QDA | 111 – 111 | 129 – 129 | 0,22 | 55,0 – 67,2 | 1.800 – 1.800 | 0 | 1.416 |
| SVM | 111 – 112 | 130 – 130 | 0,22 | 55,5 – 68,2 | 1.800 – 1.800 | 0 | 1.581 |
| Random forest | 119 – 119 | 138 – 138 | 0,23 | 64,8 – 68,2 | 1.800 – 1.800 | 0 | 4.881 |
