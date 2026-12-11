# cpu-2-nucleos-100pct-e-mqtt-2000-msg-por-s: contra o sem carga (rasp, 2026-12-02)

Nível na matriz: `cpu-100pct-e-mqtt-2000-msg-s`. Processos por condição: 6 a 6. Gerado por `../gerar_tabelas_e_figuras.py`.

## Latência por chamada (1 pacote)

| Modelo | p50 sem carga (µs) | p50 com carga (µs) | p95 sem carga (µs) | p95 com carga (µs) [IC95%] | média com carga ÷ sem carga | degradação do p95 [IC95%] |
|---|---|---|---|---|---|---|
| Decision tree | 3.532 | 4.269 | 3.663 | 4.683 [4.649; 4.707] | 1,205 | 1,278 [1,272; 1,284] |
| LDA | 4.110 | 4.974 | 4.256 | 5.478 [5.447; 5.501] | 1,209 | 1,287 [1,280; 1,294] |
| Gradient boosting | 4.225 | 5.011 | 4.355 | 5.495 [5.470; 5.513] | 1,186 | 1,262 [1,255; 1,269] |
| Gaussian naive Bayes | 5.859 | 6.994 | 6.024 | 7.637 [7.605; 7.665] | 1,192 | 1,268 [1,264; 1,271] |
| QDA | 5.916 | 7.122 | 6.085 | 7.805 [7.775; 7.825] | 1,204 | 1,283 [1,278; 1,287] |
| SVM | 6.698 | 7.855 | 6.850 | 8.559 [8.494; 8.602] | 1,174 | 1,249 [1,242; 1,255] |
| Random forest | 22.716 | 27.244 | 23.129 | 30.672 [29.984; 31.208] | 1,202 | 1,326 [1,307; 1,341] |

## Condições das células

| Modelo | temperatura antes (°C) | temperatura depois (°C) | frequência antes e depois (MHz) | espera de resfriamento, mediana (s) | CPU obtida na medição (%) | canário de CPU (× sem carga) | canário de memória (× sem carga) | faltas de página maiores |
|---|---|---|---|---|---|---|---|---|
| Decision tree | 67,7 – 69,6 | 74,0 – 78,4 | 1.800 – 1.800 | 90 | 99,9 – 100,0 | 1,004 | 1,157 | 0 |
| LDA | 68,2 – 69,6 | 76,0 – 79,9 | 1.800 – 1.800 | 95 | 99,9 – 99,9 | 1,020 | 1,161 | 0 |
| Gradient boosting | 67,7 – 70,6 | 75,5 – 79,4 | 1.800 – 1.800 | 110 | 99,9 – 100,0 | 0,986 | 1,164 | 0 |
| Gaussian naive Bayes | 69,6 – 70,6 | 77,4 – 79,4 | 1.800 – 1.800 | 118 | 99,9 – 100,0 | 0,987 | 1,162 | 0 |
| QDA | 68,7 – 70,1 | 76,9 – 78,9 | 1.800 – 1.800 | 100 | 100,0 – 100,0 | 1,010 | 1,156 | 0 |
| SVM | 69,6 – 69,6 | 77,9 – 81,3 | 1.800 – 1.800 | 145 | 100,0 – 100,0 | 0,982 | 1,157 | 0 |
| Random forest | 60,9 – 71,1 | 78,9 – 83,8 | 1.800 – 1.800 | 150 | 100,0 – 100,0 | 1,001 | 1,156 | 0 |
