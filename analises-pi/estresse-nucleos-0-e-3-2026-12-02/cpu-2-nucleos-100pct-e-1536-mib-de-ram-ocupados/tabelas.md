# cpu-2-nucleos-100pct-e-1536-mib-de-ram-ocupados: contra o sem carga (rasp, 2026-12-02)

Nível na matriz: `cpu-100pct-e-1536-mib-ocupados`. Processos por condição: 6 a 6. Gerado por `../gerar_tabelas_e_figuras.py`.

## Latência por chamada (1 pacote)

| Modelo | p50 sem carga (µs) | p50 com carga (µs) | p95 sem carga (µs) | p95 com carga (µs) [IC95%] | média com carga ÷ sem carga | degradação do p95 [IC95%] |
|---|---|---|---|---|---|---|
| Decision tree | 3.532 | 3.906 | 3.663 | 4.277 [4.220; 4.305] | 1,086 | 1,168 [1,160; 1,172] |
| LDA | 4.110 | 4.520 | 4.256 | 4.933 [4.872; 4.965] | 1,080 | 1,159 [1,151; 1,165] |
| Gradient boosting | 4.225 | 4.578 | 4.355 | 5.029 [4.939; 5.066] | 1,075 | 1,155 [1,143; 1,163] |
| Gaussian naive Bayes | 5.859 | 6.364 | 6.024 | 6.919 [6.833; 6.966] | 1,072 | 1,149 [1,144; 1,152] |
| QDA | 5.916 | 6.457 | 6.085 | 7.025 [6.989; 7.046] | 1,077 | 1,154 [1,149; 1,159] |
| SVM | 6.698 | 7.192 | 6.850 | 7.885 [7.705; 7.929] | 1,071 | 1,151 [1,134; 1,159] |
| Random forest | 22.716 | 24.121 | 23.129 | 27.078 [26.037; 27.671] | 1,072 | 1,171 [1,144; 1,189] |

## Condições das células

| Modelo | temperatura antes (°C) | temperatura depois (°C) | frequência antes e depois (MHz) | espera de resfriamento, mediana (s) | CPU obtida na medição (%) | canário de CPU (× sem carga) | canário de memória (× sem carga) | faltas de página maiores |
|---|---|---|---|---|---|---|---|---|
| Decision tree | 68,2 – 69,6 | 76,4 – 79,9 | 1.800 – 1.800 | 198 | 99,9 – 100,0 | 1,022 | 1,041 | 0 |
| LDA | 68,7 – 69,6 | 76,4 – 79,4 | 1.800 – 1.800 | 123 | 99,9 – 100,0 | 1,004 | 1,043 | 0 |
| Gradient boosting | 68,2 – 69,1 | 76,9 – 80,3 | 1.800 – 1.800 | 213 | 99,9 – 100,0 | 0,986 | 1,050 | 0 |
| Gaussian naive Bayes | 68,2 – 70,1 | 77,9 – 82,3 | 1.800 – 1.800 | 83 | 99,9 – 100,0 | 0,983 | 1,042 | 0 |
| QDA | 68,7 – 70,1 | 77,9 – 81,3 | 1.800 – 1.800 | 103 | 99,9 – 100,0 | 0,999 | 1,042 | 0 |
| SVM | 68,7 – 69,6 | 78,9 – 81,8 | 1.800 – 1.800 | 108 | 99,9 – 100,0 | 0,982 | 1,044 | 0 |
| Random forest | 68,2 – 70,6 | 82,3 – 84,2 | 1.800 – 1.800 | 75 | 100,0 – 100,0 | 1,004 | 1,039 | 0 |
