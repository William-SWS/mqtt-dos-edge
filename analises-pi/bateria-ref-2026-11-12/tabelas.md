# Valores das figuras

Tempos em ms, memória em MiB. IC de 95%: no p95, a união do IC bootstrap e do IC-t das repetições; no p99, o IC bootstrap em blocos.


## Latência por chamada, B = 1 (figura 1)

| Configuração | p50 | p95 [IC] | p99 [IC] | Repetições |
|---|---|---|---|---|
| Árvore (início) | 3,48 | 3,61 [3,57; 3,66] | 3,81 [3,70; 4,36] | 3 × 2000 |
| Árvore (fim) | 3,53 | 3,67 [3,62; 3,71] | 3,85 [3,74; 4,30] | 3 × 2000 |
| LDA | 4,06 | 4,22 [4,19; 4,26] | 4,78 [4,36; 5,44] | 5 × 2000 |
| GradientBoosting, k = 5 | 4,17 | 4,30 [4,29; 4,32] | 4,52 [4,41; 5,15] | 5 × 2000 |
| GradientBoosting | 4,20 | 4,34 [4,31; 4,37] | 4,63 [4,46; 5,20] | 5 × 2000 |
| GradientBoosting, k = 8 | 4,20 | 4,34 [4,27; 4,41] | 4,82 [4,46; 5,47] | 5 × 2000 |
| GaussianNB | 5,76 | 5,93 [5,90; 5,96] | 6,28 [6,10; 6,72] | 5 × 2000 |
| QDA | 5,86 | 6,03 [6,01; 6,05] | 6,37 [6,20; 6,97] | 5 × 2000 |
| SVM | 6,66 | 6,83 [6,79; 6,87] | 7,28 [6,99; 8,28] | 5 × 2000 |
| RandomForest | 22,45 | 22,94 [22,78; 23,11] | 26,45 [24,97; 27,97] | 5 × 2000 |
| RandomForest, k = 5 | 22,45 | 23,16 [22,71; 23,61] | 26,30 [24,84; 27,73] | 5 × 2000 |
| RandomForest, k = 8 | 22,72 | 23,30 [23,01; 23,60] | 26,91 [25,18; 28,11] | 5 × 2000 |

## Latência por chamada, B = 1024 (figura 1)

| Configuração | p50 | p95 [IC] | p99 [IC] | Repetições |
|---|---|---|---|---|
| Árvore (início) | 4,78 | 4,94 [4,90; 4,97] | 5,23 [5,06; 5,95] | 3 × 2000 |
| Árvore (fim) | 4,86 | 5,03 [4,98; 5,09] | 5,32 [5,17; 6,12] | 3 × 2000 |
| LDA | 5,75 | 5,94 [5,90; 5,98] | 6,20 [6,07; 6,55] | 5 × 2000 |
| GradientBoosting, k = 5 | 7,65 | 8,68 [8,63; 8,74] | 8,96 [8,93; 9,01] | 5 × 2000 |
| GradientBoosting | 8,29 | 9,34 [9,28; 9,40] | 9,62 [9,58; 9,69] | 5 × 2000 |
| GradientBoosting, k = 8 | 7,97 | 9,01 [8,95; 9,05] | 9,29 [9,25; 9,33] | 5 × 2000 |
| GaussianNB | 8,39 | 8,56 [8,53; 8,60] | 9,35 [8,79; 10,18] | 5 × 2000 |
| QDA | 9,63 | 9,85 [9,83; 9,86] | 10,33 [10,04; 11,38] | 5 × 2000 |
| SVM | 321,06 | 326,39 [323,03; 327,84] | 327,17 [324,50; 329,43] | 10 × 1000 |
| RandomForest | 33,79 | 37,75 [37,35; 38,15] | 40,73 [39,65; 41,85] | 5 × 2000 |
| RandomForest, k = 5 | 32,68 | 36,89 [36,44; 37,34] | 39,15 [38,36; 40,44] | 5 × 2000 |
| RandomForest, k = 8 | 33,30 | 37,33 [37,09; 37,56] | 39,71 [38,72; 40,91] | 5 × 2000 |

## Custo fixo e por registro (figura 2)

| Modelo | Custo fixo (ms) | Custo por registro (µs) | Registros/s em B = 1024 |
|---|---|---|---|
| Árvore | 3,5 | 1,3 | 214334 |
| LDA | 4,1 | 1,7 | 178053 |
| GradientBoosting | 4,2 | 4,0 | 123501 |
| GaussianNB | 5,8 | 2,6 | 122079 |
| QDA | 5,9 | 3,7 | 106349 |
| SVM | 6,4 | 307,3 | 3189 |
| RandomForest | 22,4 | 11,1 | 30303 |

## Memória (figura 3)

| Configuração | ΔPSS | PSS | Pico (maxrss) |
|---|---|---|---|
| Árvore (início) | 1,26 | 97,5 | 121,1 |
| Árvore (fim) | 1,26 | 97,5 | 121,2 |
| LDA | -0,02 | 96,2 | 119,8 |
| GaussianNB | 0,57 | 96,8 | 120,3 |
| QDA | 0,85 | 97,1 | 120,6 |
| SVM, B = 1 | 0,80 | 97,1 | 120,5 |
| SVM, B = 1024 (a) | 0,89 | 97,1 | 120,5 |
| SVM, B = 1024 (b) | 0,89 | 97,1 | 120,5 |
| GradientBoosting | 5,17 | 101,4 | 125,0 |
| GradientBoosting, k = 5 | 5,21 | 100,6 | 124,1 |
| GradientBoosting, k = 8 | 5,15 | 101,0 | 124,6 |
| RandomForest | 11,78 | 108,1 | 131,6 |
| RandomForest, k = 5 | 12,48 | 107,9 | 131,3 |
| RandomForest, k = 8 | 11,86 | 107,7 | 131,2 |

## Execuções e temperatura (figura 4)

| Execução | Início | Fim | Duração (min) | Temperatura (°C) | throttled |
|---|---|---|---|---|---|
| LowVariance__GaussianNB | 19:01:00 | 19:04:12 | 3,2 | 55,0 → 59,9 | 0x0 |
| LowVariance__GradientBoosting | 19:08:38 | 19:11:31 | 2,9 | 56,4 → 60,8 | 0x0 |
| LowVariance__LDA | 18:58:06 | 19:00:30 | 2,4 | 53,0 → 57,9 | 0x0 |
| LowVariance__QDA | 19:04:42 | 19:08:08 | 3,4 | 56,4 → 60,8 | 0x0 |
| LowVariance__RandomForest | 19:18:34 | 19:29:25 | 10,8 | 57,9 → 63,7 | 0x0 |
| LowVariance__SVM_B1 | 19:52:21 | 19:54:02 | 1,7 | 64,7 → 66,7 | 0x0 |
| LowVariance__SVM_B1024_a | 19:54:32 | 20:22:18 | 27,8 | 63,7 → 74,0 | 0x0 |
| LowVariance__SVM_B1024_b | 20:27:48 | 20:55:35 | 27,8 | 63,7 → 75,4 | 0x0 |
| MutualInformation-k5__GradientBoosting | 19:12:01 | 19:14:45 | 2,7 | 56,0 → 60,8 | 0x0 |
| MutualInformation-k5__RandomForest | 19:29:55 | 19:40:33 | 10,6 | 60,8 → 66,2 | 0x0 |
| MutualInformation-k8__GradientBoosting | 19:15:15 | 19:18:04 | 2,8 | 57,4 → 60,3 | 0x0 |
| MutualInformation-k8__RandomForest | 19:41:03 | 19:51:51 | 10,8 | 61,8 → 67,2 | 0x0 |
| controle_fim | 20:56:05 | 20:57:30 | 1,4 | 71,5 → 72,0 | 0x0 |
| controle_inicio | 18:56:11 | 18:57:35 | 1,4 | 51,1 → 55,0 | 0x0 |

## Autocorrelação, n efetivo e razão dos ICs (figuras 5 e 7)

| Configuração | ρ (B = 1) | n efetivo (B = 1) | ρ (B = 1024) | IC-t ÷ bootstrap, p95 (B = 1 / B = 1024) |
|---|---|---|---|---|
| Árvore (início) | 0,61 | 491 | 0,51 | 2,1 / 2,1 |
| Árvore (fim) | 0,62 | 468 | 0,55 | 2,1 / 2,1 |
| LDA | 0,63 | 450 | 0,51 | 1,3 / 1,6 |
| GradientBoosting, k = 5 | 0,60 | 492 | 0,03 | 0,9 / 1,0 |
| GradientBoosting | 0,60 | 503 | 0,03 | 1,3 / 0,9 |
| GradientBoosting, k = 8 | 0,60 | 498 | 0,05 | 1,9 / 0,7 |
| GaussianNB | 0,56 | 572 | 0,53 | 1,6 / 1,6 |
| QDA | 0,54 | 591 | 0,45 | 1,3 / 0,9 |
| SVM | 0,54 | 601 | 0,24 | 1,4 / 0,8 |
| RandomForest | 0,41 | 847 | 0,11 | 1,4 / 1,3 |
| RandomForest, k = 5 | 0,37 | 911 | 0,11 | 1,6 / 1,3 |
| RandomForest, k = 8 | 0,45 | 753 | 0,11 | 1,6 / 1,0 |
