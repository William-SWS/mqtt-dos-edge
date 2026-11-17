# Pareto final: tabelas

Teste: n efetivo de Kish = 6.62 fluxos. MCC da regra "é MQTT" no teste = 0.8592.
P(fronteira): 1000 réplicas conjuntas, semente 42.

## Latência em processo

| Modelo | MCC [IC95%] | p95 µs [IC95%] | ΔPSS MiB | Fronteira | P(fronteira) | ε-dominado por | Empata com | Contribuição ao hipervolume |
|---|---|---|---|---|---|---|---|---|
| DecisionTree | 0.9569 [0.8853; 0.9718] | 3673.8 [3644.8; 3695.5] | 0.95 | sim | 1.000 | — | — | 0.024780 |
| LDA | 0.8674 [0.7204; 0.9026] | 4252.1 [4215.3; 4280.9] | -0.05 | sim | 1.000 | DecisionTree | — | 0.000028 |
| GradientBoosting | 0.9588 [0.8907; 0.9730] | 4371.2 [4346.9; 4389.6] | 4.54 | sim | 0.979 | DecisionTree | — | 0.011072 |
| GaussianNB | 0.8599 [0.6954; 0.8986] | 6021.3 [5991.4; 6044.0] | 0.14 | não | 0.086 | DecisionTree, LDA, QDA | — | 0.000000 |
| QDA | 0.8663 [0.7185; 0.9018] | 6087.2 [6031.3; 6124.8] | 0.12 | não | 0.002 | DecisionTree, LDA | — | 0.000000 |
| SVM | 0.8688 [0.7222; 0.9036] | 6854.9 [6801.0; 6887.8] | 0.46 | sim | 0.847 | DecisionTree, LDA, QDA | — | 0.000008 |
| RandomForest | 0.9586 [0.8906; 0.9730] | 23363.1 [23023.1; 23453.0] | 11.12 | não | 0.317 | DecisionTree, GradientBoosting | — | 0.000000 |

## Latência via HTTP em loopback

| Modelo | MCC [IC95%] | p95 µs [IC95%] | ΔPSS MiB | Fronteira | P(fronteira) | ε-dominado por | Empata com | Contribuição ao hipervolume |
|---|---|---|---|---|---|---|---|---|
| DecisionTree | 0.9569 [0.8853; 0.9718] | 7162.6 [7134.7; 7184.2] | 0.95 | sim | 1.000 | — | — | 0.019612 |
| LDA | 0.8674 [0.7204; 0.9026] | 7753.1 [7705.0; 7811.4] | -0.05 | sim | 1.000 | DecisionTree | — | 0.000024 |
| GradientBoosting | 0.9588 [0.8907; 0.9730] | 7773.4 [7753.9; 7797.0] | 4.54 | sim | 0.979 | DecisionTree | — | 0.009662 |
| GaussianNB | 0.8599 [0.6954; 0.8986] | 9477.2 [9425.5; 9524.9] | 0.14 | não | 0.086 | DecisionTree, LDA, QDA | — | 0.000000 |
| QDA | 0.8663 [0.7185; 0.9018] | 9559.6 [9529.2; 9594.0] | 0.12 | não | 0.002 | DecisionTree, LDA | — | 0.000000 |
| SVM | 0.8688 [0.7222; 0.9036] | 10221.7 [10215.4; 10228.6] | 0.46 | sim | 0.847 | DecisionTree, LDA, QDA | — | 0.000007 |
| RandomForest | 0.9586 [0.8906; 0.9730] | 26749.0 [26678.7; 26796.6] | 11.12 | não | 0.317 | DecisionTree, GradientBoosting | — | 0.000000 |

## Hipervolume

| Latência | Hipervolume | Referência de latência (µs) |
|---|---|---|
| em processo | 0.594651 | 23363.1 |
| via HTTP em loopback | 0.516707 | 26749.0 |

Referência de memória: ΔPSS = 414.95 MiB.
