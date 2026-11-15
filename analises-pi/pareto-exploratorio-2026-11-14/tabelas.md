# Tabelas do Pareto exploratório (valores de cada figura)


## Latência via HTTP (bateria do SLA de 13/11), 7 modelos

| Modelo | MCC [IC 95%] | p95 (ms) [IC 95%] | ΔPSS (MiB) [mín, máx] | SLA (HTTP) | Fronteira (pontual) | ε (não dominado) | Possível | Certa | Dominado por |
|---|---|---|---|---|---|---|---|---|---|
| DecisionTree | 0,9569 [0,885; 0,972] | 7,11 [7,07; 7,16] | 1,26 [1,25; 1,27] | passa | sim | sim | sim | sim | - |
| LDA | 0,8674 [0,720; 0,903] | 7,71 [7,63; 7,79] | -0,02 [-0,03; -0,01] | passa | sim | sim | sim | sim | - |
| GradientBoosting | 0,9588 [0,891; 0,973] | 7,77 [7,69; 7,84] | 5,17 [5,15; 5,18] | passa | sim | não | sim | não | - |
| GaussianNB | 0,8599 [0,695; 0,899] | 9,53 [9,33; 9,66] | 0,57 [0,56; 0,59] | passa | não | não | sim | não | LDA |
| QDA | 0,8663 [0,719; 0,902] | 9,55 [9,37; 9,69] | 0,85 [0,83; 0,87] | passa | não | não | sim | não | LDA |
| SVM | 0,8688 [0,722; 0,904] | 10,23 [10,12; 10,29] | 0,80 [0,79; 0,80] | falha | sim | não | sim | não | - |
| RandomForest | 0,9586 [0,891; 0,973] | 26,73 [26,49; 26,87] | 11,78 [11,76; 11,80] | falha | não | não | sim | não | GradientBoosting |

## Latência em processo (bateria de 12/11), 7 modelos

| Modelo | MCC [IC 95%] | p95 (ms) [IC 95%] | ΔPSS (MiB) [mín, máx] | SLA (HTTP) | Fronteira (pontual) | ε (não dominado) | Possível | Certa | Dominado por |
|---|---|---|---|---|---|---|---|---|---|
| DecisionTree | 0,9569 [0,885; 0,972] | 3,64 [3,60; 3,69] | 1,26 [1,25; 1,27] | passa | sim | sim | sim | sim | - |
| LDA | 0,8674 [0,720; 0,903] | 4,22 [4,20; 4,26] | -0,02 [-0,03; -0,01] | passa | sim | sim | sim | sim | - |
| GradientBoosting | 0,9588 [0,891; 0,973] | 4,34 [4,32; 4,36] | 5,17 [5,15; 5,18] | passa | sim | não | sim | não | - |
| GaussianNB | 0,8599 [0,695; 0,899] | 5,93 [5,91; 5,95] | 0,57 [0,56; 0,59] | passa | não | não | sim | não | LDA |
| QDA | 0,8663 [0,719; 0,902] | 6,03 [6,01; 6,04] | 0,85 [0,83; 0,87] | passa | não | não | sim | não | LDA |
| SVM | 0,8688 [0,722; 0,904] | 6,83 [6,80; 6,85] | 0,80 [0,79; 0,80] | falha | sim | não | sim | não | - |
| RandomForest | 0,9586 [0,891; 0,973] | 22,94 [22,80; 23,04] | 11,78 [11,76; 11,80] | falha | não | não | sim | não | GradientBoosting |
