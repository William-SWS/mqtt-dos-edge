# cpu-2-nucleos-100pct-e-mqtt-130-msg-por-s: contra o sem carga (rasp, 2026-12-02)

Nível na matriz: `cpu-100pct-e-mqtt-130-msg-s`. Processos por condição: 6 a 6. Gerado por `../gerar_tabelas_e_figuras.py`.

## Latência por chamada (1 pacote)

| Modelo | p50 sem carga (µs) | p50 com carga (µs) | p95 sem carga (µs) | p95 com carga (µs) [IC95%] | média com carga ÷ sem carga | degradação do p95 [IC95%] |
|---|---|---|---|---|---|---|
| Decision tree | 3.532 | 3.947 | 3.663 | 4.337 [4.321; 4.347] | 1,109 | 1,184 [1,180; 1,188] |
| LDA | 4.110 | 4.592 | 4.256 | 5.054 [5.030; 5.071] | 1,108 | 1,187 [1,181; 1,193] |
| Gradient boosting | 4.225 | 4.683 | 4.355 | 5.114 [5.060; 5.142] | 1,101 | 1,174 [1,164; 1,182] |
| Gaussian naive Bayes | 5.859 | 6.492 | 6.024 | 7.066 [7.031; 7.084] | 1,097 | 1,173 [1,168; 1,176] |
| QDA | 5.916 | 6.589 | 6.085 | 7.209 [7.118; 7.253] | 1,105 | 1,185 [1,175; 1,192] |
| SVM | 6.698 | 7.314 | 6.850 | 7.876 [7.859; 7.890] | 1,083 | 1,150 [1,146; 1,154] |
| Random forest | 22.716 | 24.586 | 23.129 | 27.684 [26.632; 28.304] | 1,092 | 1,197 [1,168; 1,216] |

## Condições das células

| Modelo | temperatura antes (°C) | temperatura depois (°C) | frequência antes e depois (MHz) | espera de resfriamento, mediana (s) | CPU obtida na medição (%) | canário de CPU (× sem carga) | canário de memória (× sem carga) | faltas de página maiores |
|---|---|---|---|---|---|---|---|---|
| Decision tree | 69,1 – 70,6 | 77,4 – 79,4 | 1.800 – 1.800 | 135 | 99,9 – 99,9 | 1,000 | 1,061 | 0 |
| LDA | 68,2 – 70,6 | 77,4 – 80,8 | 1.800 – 1.800 | 83 | 99,9 – 100,0 | 1,003 | 1,065 | 0 |
| Gradient boosting | 68,2 – 70,1 | 76,4 – 79,4 | 1.800 – 1.800 | 90 | 99,9 – 100,0 | 0,981 | 1,066 | 0 |
| Gaussian naive Bayes | 68,7 – 70,1 | 77,4 – 81,3 | 1.800 – 1.800 | 82 | 99,9 – 100,0 | 0,983 | 1,065 | 0 |
| QDA | 68,7 – 70,1 | 77,9 – 81,3 | 1.800 – 1.800 | 123 | 99,9 – 100,0 | 1,035 | 1,062 | 0 |
| SVM | 69,1 – 70,1 | 77,4 – 80,3 | 1.800 – 1.800 | 83 | 99,9 – 100,0 | 1,007 | 1,058 | 0 |
| Random forest | 68,7 – 70,1 | 82,3 – 84,2 | 1.800 – 1.800 | 195 | 100,0 – 100,0 | 1,010 | 1,054 | 0 |
