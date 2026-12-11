# cpu-2-nucleos-50pct: contra o sem carga (rasp, 2026-12-02)

Nível na matriz: `cpu-dois-nucleos-50pct`. Processos por condição: 6 a 6. Gerado por `../gerar_tabelas_e_figuras.py`.

## Latência por chamada (1 pacote)

| Modelo | p50 sem carga (µs) | p50 com carga (µs) | p95 sem carga (µs) | p95 com carga (µs) [IC95%] | média com carga ÷ sem carga | degradação do p95 [IC95%] |
|---|---|---|---|---|---|---|
| Decision tree | 3.532 | 3.572 | 3.663 | 4.252 [4.222; 4.271] | 1,041 | 1,161 [1,155; 1,165] |
| LDA | 4.110 | 4.175 | 4.256 | 4.978 [4.926; 5.013] | 1,045 | 1,170 [1,161; 1,178] |
| Gradient boosting | 4.225 | 4.282 | 4.355 | 5.026 [4.964; 5.099] | 1,041 | 1,154 [1,145; 1,164] |
| Gaussian naive Bayes | 5.859 | 5.911 | 6.024 | 6.972 [6.934; 7.004] | 1,037 | 1,157 [1,153; 1,162] |
| QDA | 5.916 | 5.989 | 6.085 | 6.989 [6.812; 7.060] | 1,038 | 1,148 [1,136; 1,155] |
| SVM | 6.698 | 6.775 | 6.850 | 7.799 [7.720; 7.847] | 1,036 | 1,138 [1,130; 1,145] |
| Random forest | 22.716 | 22.831 | 23.129 | 25.335 [24.424; 25.701] | 1,020 | 1,095 [1,065; 1,112] |

## Condições das células

| Modelo | temperatura antes (°C) | temperatura depois (°C) | frequência antes e depois (MHz) | espera de resfriamento, mediana (s) | CPU obtida na medição (%) | canário de CPU (× sem carga) | canário de memória (× sem carga) | faltas de página maiores |
|---|---|---|---|---|---|---|---|---|
| Decision tree | 66,2 – 68,7 | 72,1 – 74,5 | 1.800 – 1.800 | 213 | 99,9 – 99,9 | 1,007 | 1,004 | 0 |
| LDA | 66,7 – 68,7 | 72,1 – 74,0 | 1.800 – 1.800 | 58 | 99,9 – 99,9 | 1,009 | 1,005 | 0 |
| Gradient boosting | 66,7 – 67,7 | 72,1 – 74,0 | 1.800 – 1.800 | 135 | 99,9 – 99,9 | 0,985 | 1,014 | 0 |
| Gaussian naive Bayes | 67,7 – 68,7 | 73,5 – 76,0 | 1.800 – 1.800 | 188 | 99,9 – 99,9 | 0,990 | 1,010 | 0 |
| QDA | 66,7 – 67,7 | 72,5 – 74,0 | 1.800 – 1.800 | 113 | 99,9 – 99,9 | 0,999 | 1,002 | 0 |
| SVM | 67,2 – 68,2 | 72,1 – 75,5 | 1.800 – 1.800 | 93 | 99,9 – 100,0 | 0,978 | 1,006 | 0 |
| Random forest | 67,2 – 69,1 | 75,0 – 80,3 | 1.800 – 1.800 | 125 | 99,9 – 99,9 | 1,003 | 1,003 | 0 |
