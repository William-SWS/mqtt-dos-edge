# Hiperparâmetros dos modelos levados ao rasp

Run `paper_protocol`. Optuna com TPE (semente 42), 30 tentativas por configuração, objetivo = MCC médio em 5 dobras da parte de ajuste, sem partir fluxos. Subamostra de treino: {'SVM': 15000}. Depois do estudo, o Pipeline é reajustado na parte de ajuste inteira com os melhores valores.

## Os 7 modelos LowVariance (11 campos)

### LDA

MCC médio da CV no Optuna: 0.8654; MCC na validação: 0.8661. Escala: sim; calibração: não.

| Hiperparâmetro | Espaço de busca | Valor escolhido |
|---|---|---|
| solver | {svd, lsqr} | svd |
| shrinkage | {auto, None} (só com solver = lsqr) | — (não sorteado) |

### QDA

MCC médio da CV no Optuna: 0.8664; MCC na validação: 0.8649. Escala: sim; calibração: sim.

| Hiperparâmetro | Espaço de busca | Valor escolhido |
|---|---|---|
| reg_param | float [0.01; 0.95] | 0.01179 |

### GaussianNB

MCC médio da CV no Optuna: 0.8603; MCC na validação: 0.8609. Escala: não; calibração: sim.

| Hiperparâmetro | Espaço de busca | Valor escolhido |
|---|---|---|
| var_smoothing | float [1e-12; 1e-07] (log) | 6.889e-09 |

### DecisionTree

MCC médio da CV no Optuna: 0.9507; MCC na validação: 0.9400. Escala: não; calibração: não.

| Hiperparâmetro | Espaço de busca | Valor escolhido |
|---|---|---|
| max_depth | int [2; 20] | 9 |
| min_samples_split | int [2; 15] | 9 |
| min_samples_leaf | int [1; 8] | 8 |

### RandomForest

MCC médio da CV no Optuna: 0.9541; MCC na validação: 0.9442. Escala: não; calibração: não.

| Hiperparâmetro | Espaço de busca | Valor escolhido |
|---|---|---|
| n_estimators | int [30; 120] | 94 |
| max_depth | int [3; 20] | 13 |
| min_samples_split | int [2; 15] | 12 |
| min_samples_leaf | int [1; 8] | 1 |

### GradientBoosting

MCC médio da CV no Optuna: 0.9533; MCC na validação: 0.9442. Escala: não; calibração: não.

| Hiperparâmetro | Espaço de busca | Valor escolhido |
|---|---|---|
| n_estimators | int [30; 120] | 66 |
| max_depth | int [2; 8] | 8 |
| learning_rate | float [0.01; 0.3] (log) | 0.0443 |
| min_samples_split | int [2; 15] | 15 |

### SVM

MCC médio da CV no Optuna: 0.8684; MCC na validação: 0.8684. Escala: sim; calibração: sim.

| Hiperparâmetro | Espaço de busca | Valor escolhido |
|---|---|---|
| C | float [0.1; 100] (log) | 1.329 |
| gamma | {scale, auto} | scale |

## Resumo em uma tabela

| Modelo | Hiperparâmetros escolhidos | MCC val. |
|---|---|---|
| LDA | solver = svd | 0.8661 |
| QDA | reg_param = 0.01179 | 0.8649 |
| GaussianNB | var_smoothing = 6.889e-09 | 0.8609 |
| DecisionTree | max_depth = 9; min_samples_split = 9; min_samples_leaf = 8 | 0.9400 |
| RandomForest | n_estimators = 94; max_depth = 13; min_samples_split = 12; min_samples_leaf = 1 | 0.9442 |
| GradientBoosting | n_estimators = 66; max_depth = 8; learning_rate = 0.0443; min_samples_split = 15 | 0.9442 |
| SVM | C = 1.329; gamma = scale | 0.8684 |

## Configurações de orçamento (MutualInformation com k reduzido)

Não passaram por um Optuna próprio: usam os hiperparâmetros do mesmo modelo com o seletor finalista (LowVariance) e só trocam os campos de entrada.

| Configuração | Campos | Hiperparâmetros | MCC val. |
|---|---|---|---|
| MutualInformation-k5__GradientBoosting | 5 | n_estimators = 66; max_depth = 8; learning_rate = 0.0443; min_samples_split = 15 | 0.9442 |
| MutualInformation-k5__RandomForest | 5 | n_estimators = 94; max_depth = 13; min_samples_split = 12; min_samples_leaf = 1 | 0.9443 |
| MutualInformation-k8__GradientBoosting | 8 | n_estimators = 66; max_depth = 8; learning_rate = 0.0443; min_samples_split = 15 | 0.9442 |
| MutualInformation-k8__RandomForest | 8 | n_estimators = 94; max_depth = 13; min_samples_split = 12; min_samples_leaf = 1 | 0.9439 |
