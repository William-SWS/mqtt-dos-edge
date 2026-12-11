# cpu-2-nucleos-100pct: contra o sem carga (rasp, 2026-12-02)

Nível na matriz: `cpu-dois-nucleos-100pct`. Processos por condição: 6 a 6. Gerado por `../gerar_tabelas_e_figuras.py`.

## Latência por chamada (1 pacote)

| Modelo | p50 sem carga (µs) | p50 com carga (µs) | p95 sem carga (µs) | p95 com carga (µs) [IC95%] | média com carga ÷ sem carga | degradação do p95 [IC95%] |
|---|---|---|---|---|---|---|
| Decision tree | 3.532 | 3.745 | 3.663 | 4.273 [4.254; 4.292] | 1,080 | 1,167 [1,162; 1,172] |
| LDA | 4.110 | 4.528 | 4.256 | 4.981 [4.945; 5.001] | 1,085 | 1,170 [1,163; 1,177] |
| Gradient boosting | 4.225 | 4.590 | 4.355 | 5.026 [4.996; 5.047] | 1,076 | 1,154 [1,148; 1,160] |
| Gaussian naive Bayes | 5.859 | 6.356 | 6.024 | 6.979 [6.945; 7.002] | 1,074 | 1,159 [1,154; 1,163] |
| QDA | 5.916 | 6.219 | 6.085 | 7.105 [7.015; 7.161] | 1,074 | 1,168 [1,159; 1,174] |
| SVM | 6.698 | 6.904 | 6.850 | 7.808 [7.763; 7.841] | 1,060 | 1,140 [1,135; 1,145] |
| Random forest | 22.716 | 23.924 | 23.129 | 26.928 [25.552; 27.993] | 1,061 | 1,164 [1,126; 1,211] |

## Condições das células

| Modelo | temperatura antes (°C) | temperatura depois (°C) | frequência antes e depois (MHz) | espera de resfriamento, mediana (s) | CPU obtida na medição (%) | canário de CPU (× sem carga) | canário de memória (× sem carga) | faltas de página maiores |
|---|---|---|---|---|---|---|---|---|
| Decision tree | 68,2 – 70,6 | 76,9 – 79,4 | 1.800 – 1.800 | 188 | 99,9 – 100,0 | 1,007 | 1,042 | 0 |
| LDA | 68,2 – 70,6 | 76,9 – 79,9 | 1.800 – 1.800 | 75 | 99,9 – 100,0 | 1,000 | 1,040 | 0 |
| Gradient boosting | 68,2 – 70,1 | 76,0 – 79,9 | 1.800 – 1.800 | 120 | 99,9 – 100,0 | 0,998 | 1,045 | 0 |
| Gaussian naive Bayes | 68,7 – 70,6 | 78,4 – 82,3 | 1.800 – 1.800 | 93 | 99,9 – 100,0 | 0,983 | 1,043 | 0 |
| QDA | 67,7 – 70,1 | 77,9 – 80,8 | 1.800 – 1.800 | 118 | 99,9 – 100,0 | 0,998 | 1,039 | 0 |
| SVM | 68,7 – 70,1 | 78,9 – 81,3 | 1.800 – 1.800 | 118 | 99,9 – 100,0 | 0,981 | 1,038 | 0 |
| Random forest | 60,9 – 70,6 | 80,3 – 83,8 | 1.800 – 1.800 | 80 | 100,0 – 100,0 | 1,003 | 1,039 | 0 |
