# cpu-2-nucleos-100pct-ram-banda-de-memoria-e-cartao-sd: contra o sem carga (rasp, 2026-12-02)

Nível na matriz: `cpu-ram-banda-de-memoria-e-cartao`. Processos por condição: 6 a 6. Gerado por `../gerar_tabelas_e_figuras.py`.

## Latência por chamada (1 pacote)

| Modelo | p50 sem carga (µs) | p50 com carga (µs) | p95 sem carga (µs) | p95 com carga (µs) [IC95%] | média com carga ÷ sem carga | degradação do p95 [IC95%] |
|---|---|---|---|---|---|---|
| Decision tree | 3.532 | 7.246 | 3.663 | 18.169 [17.342; 19.611] | 2,336 | 4,960 [4,837; 5,156] |
| LDA | 4.110 | 7.995 | 4.256 | 21.636 [21.027; 21.990] | 2,453 | 5,083 [4,982; 5,163] |
| Gradient boosting | 4.225 | 8.056 | 4.355 | 22.001 [20.796; 23.727] | 2,452 | 5,052 [4,896; 5,453] |
| Gaussian naive Bayes | 5.859 | 11.507 | 6.024 | 30.070 [29.450; 30.637] | 2,395 | 4,992 [4,922; 5,086] |
| QDA | 5.916 | 11.713 | 6.085 | 30.651 [28.926; 32.788] | 2,389 | 5,037 [4,925; 5,391] |
| SVM | 6.698 | 13.523 | 6.850 | 33.441 [30.925; 38.256] | 2,315 | 4,882 [4,680; 5,597] |
| Random forest | 22.716 | 47.542 | 23.129 | 154.500 [143.647; 169.422] | 2,780 | 6,680 [6,426; 7,299] |

## Condições das células

| Modelo | temperatura antes (°C) | temperatura depois (°C) | frequência antes e depois (MHz) | espera de resfriamento, mediana (s) | CPU obtida na medição (%) | canário de CPU (× sem carga) | canário de memória (× sem carga) | faltas de página maiores |
|---|---|---|---|---|---|---|---|---|
| Decision tree | 67,7 – 70,1 | 77,9 – 82,8 | 1.800 – 1.800 | 78 | 99,9 – 99,9 | 1,004 | 1,627 | 0 |
| LDA | 67,7 – 69,6 | 78,9 – 83,3 | 1.800 – 1.800 | 210 | 99,9 – 99,9 | 1,007 | 2,228 | 0 |
| Gradient boosting | 68,7 – 70,1 | 80,3 – 82,8 | 1.800 – 1.800 | 155 | 99,8 – 99,9 | 0,989 | 1,673 | 0 |
| Gaussian naive Bayes | 68,2 – 70,1 | 80,3 – 84,7 | 1.800 – 1.800 | 143 | 99,9 – 99,9 | 0,986 | 1,650 | 0 |
| QDA | 68,7 – 69,6 | 81,3 – 83,8 | 1.800 – 1.800 | 133 | 99,9 – 99,9 | 1,016 | 1,714 | 0 |
| SVM | 67,7 – 69,6 | 81,3 – 82,8 | 1.800 – 1.800 | 93 | 99,9 – 99,9 | 0,986 | 1,681 | 0 |
| Random forest | 68,7 – 69,6 | 83,3 – 84,7 | 1.800 – 1.800 | 80 | 99,9 – 99,9 | 1,036 | 1,662 | 0 |
