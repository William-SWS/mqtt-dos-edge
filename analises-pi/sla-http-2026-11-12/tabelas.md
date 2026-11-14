# Valores das figuras

Tempos em ms. IC de 95%: no p95, a união do IC bootstrap em blocos e do IC-t das repetições; no p99, o IC bootstrap. 5 repetições × 2.000 chamadas por modelo e endpoint. Latência **em loopback**, B = 1.

## Veredito do SLA, `/predict` (figura 1)

| Modelo | p50 | p95 [IC] | p99 [IC] | Distância do p95 ao limite | Veredito pela regra | Leitura |
|---|---|---|---|---|---|---|
| DecisionTree | 6,92 | 7,11 [7,07; 7,16] | 7,38 [7,28; 8,51] | -28,9% | passa | firme |
| LDA | 7,50 | 7,71 [7,63; 7,79] | 8,09 [7,88; 9,26] | -22,9% | passa | firme |
| GradientBoosting | 7,56 | 7,77 [7,69; 7,84] | 8,14 [7,95; 9,15] | -22,3% | passa | firme |
| GaussianNB | 9,30 | 9,53 [9,33; 9,66] | 10,16 [9,74; 11,49] | -4,7% | passa | no limite |
| QDA | 9,32 | 9,55 [9,37; 9,69] | 10,25 [9,84; 11,53] | -4,5% | passa | no limite |
| SVM | 10,03 | 10,23 [10,12; 10,29] | 11,03 [10,52; 12,28] | 2,3% | falha | no limite |
| RandomForest | 26,06 | 26,73 [26,49; 26,87] | 31,20 [29,21; 32,29] | 167,3% | falha | firme |

A coluna "Leitura" é interpretação, não regra pré-registrada: "firme" = o p95 está a 10% ou mais do limite; qualquer corte entre 5% e 22% separa os mesmos grupos.

## `/predict-json` (figura 1b)

| Modelo | p95 [IC] | JSON − binário, p50 |
|---|---|---|
| DecisionTree | 7,46 [7,42; 7,50] | 0,36 |
| LDA | 8,03 [7,93; 8,11] | 0,34 |
| GradientBoosting | 8,11 [8,00; 8,19] | 0,36 |
| GaussianNB | 9,87 [9,70; 9,98] | 0,34 |
| QDA | 9,91 [9,72; 10,02] | 0,35 |
| SVM | 10,60 [10,37; 10,76] | 0,34 |
| RandomForest | 27,16 [26,95; 27,26] | 0,44 |

## Decomposição do p50 (figura 2)

| Modelo | `/ping` | Modelo em processo (bateria de 12/11) | Resto | `/predict` |
|---|---|---|---|---|
| DecisionTree | 2,55 | 3,48 | 0,89 | 6,92 |
| LDA | 2,56 | 4,06 | 0,88 | 7,50 |
| GradientBoosting | 2,56 | 4,20 | 0,80 | 7,56 |
| GaussianNB | 2,55 | 5,76 | 0,99 | 9,30 |
| QDA | 2,54 | 5,86 | 0,92 | 9,32 |
| SVM | 2,55 | 6,66 | 0,82 | 10,03 |
| RandomForest | 2,56 | 22,45 | 1,06 | 26,06 |

O p50 em processo vem de outra bateria (outro dia, núcleos não fixados).

## p95 do `/predict` por rodada e temperatura (figura 3)

| Modelo | Rodada 1 | 2 | 3 | 4 | 5 | Variação 1 → 5 |
|---|---|---|---|---|---|---|
| DecisionTree | 7,06 | 7,14 | 7,11 | 7,14 | 7,13 | 1,0% |
| LDA | 7,60 | 7,71 | 7,75 | 7,76 | 7,71 | 1,5% |
| GradientBoosting | 7,68 | 7,82 | 7,74 | 7,82 | 7,79 | 1,4% |
| GaussianNB | 9,27 | 9,51 | 9,59 | 9,61 | 9,51 | 2,6% |
| QDA | 9,32 | 9,52 | 9,53 | 9,63 | 9,63 | 3,3% |
| SVM | 10,10 | 10,20 | 10,29 | 10,22 | 10,21 | 1,1% |
| RandomForest | 26,50 | 26,85 | 26,57 | 26,65 | 26,83 | 1,3% |

Mediana da temperatura antes de cada execução, por rodada (°C): 57,4; 61,8; 63,3; 64,7; 65,2.

## Canários (p50, ms)

| Canário | Antes (mediana das 35 execuções) | Depois | Maior razão depois/antes |
|---|---|---|---|
| cpu | 31,00 | 30,99 | 1,062 |
| mem | 91,13 | 91,36 | 1,035 |

## Hora e temperatura de cada execução (figuras 4 e 5)

Temperatura lida pelo `vcgencmd` antes de subir o servidor e depois de derrubá-lo (como na bateria de 12/11); `throttled` nas duas leituras.

| Rodada | Modelo | Início | °C | Fim | °C | Subida | `throttled` |
|---|---|---|---|---|---|---|---|
| 1 | DecisionTree | 18:28:45 | 52,1 | 18:29:53 | 56,0 | 3,9 | 0x0 → 0x0 |
| 1 | LDA | 18:30:13 | 55,0 | 18:31:24 | 57,4 | 2,4 | 0x0 → 0x0 |
| 1 | GaussianNB | 18:31:44 | 55,5 | 18:33:01 | 60,3 | 4,8 | 0x0 → 0x0 |
| 1 | QDA | 18:33:21 | 57,4 | 18:34:39 | 60,8 | 3,4 | 0x0 → 0x0 |
| 1 | GradientBoosting | 18:34:59 | 57,9 | 18:36:10 | 61,8 | 3,9 | 0x0 → 0x0 |
| 1 | SVM | 18:36:30 | 58,4 | 18:37:57 | 61,3 | 2,9 | 0x0 → 0x0 |
| 1 | RandomForest | 18:38:17 | 58,9 | 18:40:52 | 63,3 | 4,4 | 0x0 → 0x0 |
| 2 | RandomForest | 18:41:12 | 60,8 | 18:43:47 | 63,3 | 2,5 | 0x0 → 0x0 |
| 2 | SVM | 18:44:07 | 60,8 | 18:45:36 | 64,7 | 3,9 | 0x0 → 0x0 |
| 2 | GradientBoosting | 18:45:56 | 61,8 | 18:47:08 | 64,2 | 2,4 | 0x0 → 0x0 |
| 2 | QDA | 18:47:28 | 61,3 | 18:48:48 | 65,2 | 3,9 | 0x0 → 0x0 |
| 2 | GaussianNB | 18:49:08 | 61,8 | 18:50:27 | 66,2 | 4,4 | 0x0 → 0x0 |
| 2 | LDA | 18:50:47 | 62,3 | 18:51:58 | 65,2 | 2,9 | 0x0 → 0x0 |
| 2 | DecisionTree | 18:52:18 | 64,2 | 18:53:27 | 65,7 | 1,5 | 0x0 → 0x0 |
| 3 | DecisionTree | 18:53:47 | 62,8 | 18:54:56 | 65,2 | 2,4 | 0x0 → 0x0 |
| 3 | LDA | 18:55:16 | 63,3 | 18:56:28 | 66,7 | 3,4 | 0x0 → 0x0 |
| 3 | GaussianNB | 18:56:48 | 63,7 | 18:58:08 | 65,2 | 1,5 | 0x0 → 0x0 |
| 3 | QDA | 18:58:28 | 62,8 | 18:59:47 | 66,2 | 3,4 | 0x0 → 0x0 |
| 3 | GradientBoosting | 19:00:07 | 64,2 | 19:01:19 | 66,2 | 2,0 | 0x0 → 0x0 |
| 3 | SVM | 19:01:39 | 62,8 | 19:03:08 | 66,2 | 3,4 | 0x0 → 0x0 |
| 3 | RandomForest | 19:03:28 | 64,2 | 19:06:03 | 67,2 | 3,0 | 0x0 → 0x0 |
| 4 | RandomForest | 19:06:23 | 65,2 | 19:08:57 | 67,2 | 2,0 | 0x0 → 0x0 |
| 4 | SVM | 19:09:17 | 64,7 | 19:10:46 | 67,6 | 2,9 | 0x0 → 0x0 |
| 4 | GradientBoosting | 19:11:06 | 64,7 | 19:12:18 | 68,1 | 3,4 | 0x0 → 0x0 |
| 4 | QDA | 19:12:38 | 64,7 | 19:13:58 | 67,2 | 2,5 | 0x0 → 0x0 |
| 4 | GaussianNB | 19:14:18 | 65,2 | 19:15:38 | 67,6 | 2,4 | 0x0 → 0x0 |
| 4 | LDA | 19:15:58 | 64,7 | 19:17:10 | 67,6 | 2,9 | 0x0 → 0x0 |
| 4 | DecisionTree | 19:17:30 | 65,2 | 19:18:39 | 67,2 | 2,0 | 0x0 → 0x0 |
| 5 | DecisionTree | 19:18:59 | 64,7 | 19:20:08 | 67,6 | 2,9 | 0x0 → 0x0 |
| 5 | LDA | 19:20:28 | 65,7 | 19:21:40 | 67,6 | 1,9 | 0x0 → 0x0 |
| 5 | GaussianNB | 19:22:00 | 65,2 | 19:23:19 | 68,6 | 3,4 | 0x0 → 0x0 |
| 5 | QDA | 19:23:39 | 64,7 | 19:24:59 | 67,2 | 2,5 | 0x0 → 0x0 |
| 5 | GradientBoosting | 19:25:19 | 65,7 | 19:26:32 | 68,1 | 2,4 | 0x0 → 0x0 |
| 5 | SVM | 19:26:52 | 65,7 | 19:28:20 | 68,1 | 2,4 | 0x0 → 0x0 |
| 5 | RandomForest | 19:28:40 | 64,7 | 19:31:16 | 68,1 | 3,4 | 0x0 → 0x0 |
