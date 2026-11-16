# Tabelas da validação do método de medição (2026-11-15)

Gerado por `gerar_figuras.py` a partir de `dados/`. Tempos em µs, salvo onde estiver dito.

## 1. Decisões (uma linha por experimento e modelo)

| Experimento | Modelo / caso | O que se mediu | Valor | Limite | Veredito | Efeito no protocolo |
|---|---|---|---|---|---|---|
| Mesmo processo × processo novo | LowVariance-DecisionTree | (mediana p95 mesmo - novo) / novo | +0.21% | \|d\| <= 5% | não detectado | sem mudança: o protocolo já usa processo novo |
| Mesmo processo × processo novo | LowVariance-RandomForest | (mediana p95 mesmo - novo) / novo | +0.05% | \|d\| <= 5% | não detectado | sem mudança: o protocolo já usa processo novo |
| Custo do medidor de memória | árvore, B = 1 | Δp95 pareado (com - sem amostrador), mediana [IC95%] | +43.47 µs [+17.09; +56.93] | <= 73.19 µs (máx(2%, 5 µs)) | fundir | L e R podem ser fundidas |
| Pico amostrado × contador | RandomForest, B = 1 | maior lacuna (contador - amostrado) / contador | 0.28% (o pico subiu 0.25 MiB na rajada) | <= 5% | amostra_vale | o máximo amostrado pode entrar nas tabelas |
| Zerar o contador de pico | worker no escopo | 5 conferências do reset com 100 MiB | todas passam | todas | passa | o reset pelo mesmo descritor funciona |
| SVM com 1 × 4 threads | SVM, B = 1 | (mediana p50 com 4 - com 1 thread) / com 1 | +0.47% | \|d\| <= 5% | não muda | SVM fora do subexperimento de threads |
| SVM com 1 × 4 threads | SVM, B = 1024 | (mediana p50 com 4 - com 1 thread) / com 1 | +1.08% | \|d\| <= 5% | não muda | SVM fora do subexperimento de threads |
| Repetições para o intervalo de confiança | LowVariance-DecisionTree | meia-largura do IC95% do p95 (R = 10, bloco 29) | 0.60% | <= 1.00% | R mínimo 5, bloco 29 | usar R >= 5 e bloco 29 |
| Repetições para o intervalo de confiança | LowVariance-RandomForest | meia-largura do IC95% do p95 (R = 10, bloco 10) | 0.36% | <= 1.00% | R mínimo 3, bloco 10 | usar R >= 3 e bloco 10 |

## 2. Mesmo processo × processo novo: p95 por unidade (µs)

| Modelo | Grupo | n | Mediana | Mínimo | Máximo |
|---|---|---|---|---|---|
| LowVariance-DecisionTree | mesmo processo | 10 | 3679,9 | 3670,5 | 3695,3 |
| LowVariance-DecisionTree | processo novo | 10 | 3672,1 | 3633,7 | 3695,4 |
| LowVariance-RandomForest | mesmo processo | 10 | 23087,0 | 22676,3 | 23474,9 |
| LowVariance-RandomForest | processo novo | 10 | 23074,5 | 22736,6 | 23283,2 |

## 3. Custo do medidor de memória: p95 por bloco (µs)

| Bloco | p95 sem medidor | p95 com medidor | Diferença |
|---|---|---|---|
| bloco01 | 3675,4 | 3658,3 | -17,2 |
| bloco02 | 3676,8 | 3718,8 | +42,0 |
| bloco03 | 3694,9 | 3701,5 | +6,6 |
| bloco04 | 3630,6 | 3687,5 | +56,9 |
| bloco05 | 3675,1 | 3738,5 | +63,4 |
| bloco06 | 3640,8 | 3657,9 | +17,1 |
| bloco07 | 3644,2 | 3719,9 | +75,7 |
| bloco08 | 3661,3 | 3678,8 | +17,5 |
| bloco09 | 3643,7 | 3690,9 | +47,2 |
| bloco10 | 3657,7 | 3702,7 | +44,9 |

## 4. Pico de memória: amostrado × contador (MiB)

| Processo | Primeira amostra | Máximo amostrado | Pico do contador | Diferença | Amostras |
|---|---|---|---|---|---|
| processo 1 | 90,188 | 90,438 | 90,438 | 0,00% | 228 |
| processo 2 | 90,234 | 90,234 | 90,484 | 0,28% | 228 |
| processo 3 | 90,277 | 90,277 | 90,277 | 0,00% | 229 |

## 5. Zerar o contador de pico (MiB)

| Leitura | Valor |
|---|---|
| 1. memória antes de alocar (referência) | 76,9 |
| 2. pico depois de alocar 100 MiB | 177,2 |
| 3. memória atual depois de liberar e zerar | 77,3 |
| 4. pico logo depois de zerar | 77,3 |
| 5. pico depois de alocar mais 30 MiB | 106,9 |
| 6. pico lido por um descritor novo (não zerado) | 177,2 |

## 6. SVM com 1 × 4 threads (ms)

| Linhas por chamada | Threads | n | Mediana do p50 | Mediana do p95 |
|---|---|---|---|---|
| 1 | 1 | 5 | 6,695 | 6,864 |
| 1 | 4 | 5 | 6,727 | 6,897 |
| 1024 | 1 | 5 | 320,325 | 322,684 |
| 1024 | 4 | 5 | 323,779 | 326,381 |

## 7. Repetições necessárias para o intervalo de confiança

Meia-largura do IC 95% do p95, em % do p95. Limite: 1,0%. A decisão usa a **média**.

| Modelo | Processos (R) | Subconjuntos | Meia-largura média | Meia-largura do pior |
|---|---|---|---|---|
| LowVariance-DecisionTree | 3 | 100 | 2,061% | 3,200% |
| LowVariance-DecisionTree | 4 | 100 | 1,256% | 1,788% |
| LowVariance-DecisionTree | 5 | 100 | 0,998% | 1,320% |
| LowVariance-DecisionTree | 6 | 100 | 0,874% | 1,060% |
| LowVariance-DecisionTree | 8 | 45 | 0,698% | 0,777% |
| LowVariance-DecisionTree | 10 | 1 | 0,600% | 0,600% |
| LowVariance-RandomForest | 3 | 100 | 0,989% | 1,769% |
| LowVariance-RandomForest | 4 | 100 | 0,674% | 0,966% |
| LowVariance-RandomForest | 5 | 100 | 0,530% | 0,711% |
| LowVariance-RandomForest | 6 | 100 | 0,450% | 0,559% |
| LowVariance-RandomForest | 8 | 45 | 0,393% | 0,447% |
| LowVariance-RandomForest | 10 | 1 | 0,377% | 0,377% |

## 8. p95 por processo (ms, em processo)

| Modelo | n | Mediana | Mínimo | Máximo |
|---|---|---|---|---|
| LowVariance-DecisionTree | 10 | 3,65 | 3,59 | 3,67 |
| LowVariance-RandomForest | 10 | 23,01 | 22,89 | 23,17 |

## 9. Condições da bateria

| Experimento | Células válidas | Temperatura mín. (°C) | Temperatura máx. (°C) | Minutos somados |
|---|---|---|---|---|
| Mesmo processo × processo novo | 24 | 70,6 | 72,5 | 20,0 |
| Custo do medidor de memória sobre a latência | 20 | 71,1 | 72,5 | 13,4 |
| Pico de memória: máximo amostrado × contador do sistema | 3 | 71,6 | 72,5 | 11,8 |
| Zerar o contador de pico de memória | 1 | 54,0 | 55,0 | 0,1 |
| SVM com 1 × 4 threads | 20 | 72,5 | 77,4 | 14,9 |
| Repetições necessárias para o intervalo de confiança | 20 | 56,0 | 72,1 | 45,9 |
