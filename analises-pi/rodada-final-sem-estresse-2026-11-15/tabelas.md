# Tabelas da rodada final sem estresse

Geradas por `gerar_tabelas.py` a partir de `dados/`. Latência: p95 em µs, IC95% entre colchetes e
meia-largura em % do p95. Memória: mediana de 6 processos.

## Latência (p95) e memória por modelo

| Modelo | Processos (em processo / HTTP) | p95 em processo | p95 via HTTP em loopback | Acréscimo do serviço HTTP | ΔPSS (MiB) | Pico (MiB) |
|---|---|---|---|---|---|---|
| DecisionTree | 6 / 6 | 3.674 [3.645; 3.695] ±0,69% | 7.163 [7.135; 7.184] ±0,35% | +3.489 µs | 0,95 | 80,67 |
| LDA | 6 / 6 | 4.252 [4.215; 4.281] ±0,77% | 7.753 [7.705; 7.811] ±0,69% | +3.501 µs | -0,05 | 80,32 |
| GradientBoosting | 6 / 6 | 4.371 [4.347; 4.390] ±0,49% | 7.773 [7.754; 7.797] ±0,28% | +3.402 µs | 4,54 | 83,72 |
| GaussianNB | 6 / 6 | 6.021 [5.991; 6.044] ±0,44% | 9.477 [9.426; 9.525] ±0,52% | +3.456 µs | 0,14 | 80,47 |
| QDA | 6 / 6 | 6.087 [6.031; 6.125] ±0,77% | 9.560 [9.529; 9.594] ±0,34% | +3.472 µs | 0,12 | 80,42 |
| SVM | 6 / 6 | 6.855 [6.801; 6.888] ±0,63% | 10.222 [10.215; 10.229] ±0,06% | +3.367 µs | 0,46 | 80,72 |
| RandomForest | 10 / 6 | 23.363 [23.023; 23.453] ±0,92% | 26.749 [26.679; 26.797] ±0,22% | +3.386 µs | 11,12 | 90,23 |

## p50, p99 e média (µs), com a meia-largura do IC95%

| Modelo | Medição | p50 | p99 | Média |
|---|---|---|---|---|
| DecisionTree | em processo | 3.541 ±0,54% | 3.889 ±3,40% | 3.564 ±0,47% |
| LDA | em processo | 4.109 ±0,48% | 4.514 ±2,72% | 4.132 ±0,55% |
| GradientBoosting | em processo | 4.237 ±0,31% | 4.642 ±2,95% | 4.262 ±0,33% |
| GaussianNB | em processo | 5.850 ±0,31% | 6.384 ±2,68% | 5.880 ±0,31% |
| QDA | em processo | 5.908 ±0,52% | 6.543 ±3,05% | 5.938 ±0,49% |
| SVM | em processo | 6.694 ±0,51% | 7.268 ±2,48% | 6.721 ±0,45% |
| RandomForest | em processo | 22.728 ±0,59% | 26.652 ±1,52% | 22.873 ±0,52% |
| DecisionTree | via HTTP | 6.957 ±0,26% | 7.457 ±2,64% | 6.988 ±0,28% |
| LDA | via HTTP | 7.543 ±0,43% | 8.106 ±3,73% | 7.578 ±0,41% |
| GradientBoosting | via HTTP | 7.559 ±0,21% | 8.168 ±3,97% | 7.593 ±0,21% |
| GaussianNB | via HTTP | 9.272 ±0,27% | 10.149 ±4,72% | 9.312 ±0,28% |
| QDA | via HTTP | 9.318 ±0,15% | 10.217 ±4,37% | 9.362 ±0,16% |
| SVM | via HTTP | 10.024 ±0,30% | 10.913 ±4,58% | 10.065 ±0,27% |
| RandomForest | via HTTP | 26.084 ±0,20% | 30.771 ±2,34% | 26.255 ±0,19% |
