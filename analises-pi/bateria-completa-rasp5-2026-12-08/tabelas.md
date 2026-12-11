# Bateria completa de inferência no rasp 5 e comparação com o rasp 4

Gerado por `gerar_tabelas_e_figuras.py`. Cada tabela também está em `figuras/tabela-<nome>.png` (en).

## As duas baterias lado a lado

| Item | rasp 4 | rasp 5 |
|---|---|---|
| células (níveis + perfis) | 294 + 168 | 1344 + 672 |
| pacotes por chamada | 1 | 1, 32, 1.024, 18.925 |
| medidor por segundo | só nos perfis | em todas as células |
| duração (h) | 22,0 + 10,9 | 13,1 (etapas alternadas) |
| espera de resfriamento nos níveis (min) | 716 | 21 |
| temperatura no fim das células (°C) | 55,0 – 84,7 | 45,8 – 65,0 |
| células acima de 80 °C no fim | 86 | 0 |
| células com limite térmico ativo no fim | 43 | 0 |

## Latência por chamada, 1 pacote, sem carga e sem limite

| Modelo | média rasp 4 (µs) | média rasp 5 (µs) | p95 rasp 4 (µs) | p95 rasp 5 (µs) | meia-largura do IC do p95 rasp 5 | rasp 5 mais rápido (média) | rasp 5 mais rápido (p95) |
|---|---|---|---|---|---|---|---|
| Decision tree | 3.591 | 435 | 3.705 | 447 | 0,7% | 8,3× | 8,3× |
| LDA | 4.160 | 585 | 4.283 | 599 | 0,7% | 7,1× | 7,1× |
| Gradient boosting | 4.280 | 586 | 4.392 | 605 | 0,5% | 7,3× | 7,3× |
| Gaussian naive Bayes | 5.868 | 1.025 | 6.010 | 1.045 | 0,8% | 5,7× | 5,7× |
| QDA | 5.943 | 1.049 | 6.094 | 1.071 | 1,0% | 5,7× | 5,7× |
| SVM | 6.754 | 1.276 | 6.889 | 1.320 | 2,2% | 5,3× | 5,2× |
| Random forest | 22.920 | 5.765 | 23.923 | 6.000 | 1,4% | 4,0× | 4,0× |

## Níveis de carga nos núcleos 0 e 3, 1 pacote

| Nível | degradação do p95, rasp 4 | degradação do p95, rasp 5 | canário de memória, rasp 4 | canário de memória, rasp 5 | temperatura no fim, rasp 4 (°C) | temperatura no fim, rasp 5 (°C) | células > 80 °C, rasp 4 | células > 80 °C, rasp 5 |
|---|---|---|---|---|---|---|---|---|
| sem carga | 1,00× | 1,00× | 1,00 | 1,00 | 66,2 – 71,6 | 52,4 – 56,8 | 0/42 | 0/42 |
| CPU 2 núcleos a 50% | 1,10 – 1,17× | 1,01 – 1,02× | 1,00 | 1,00 | 72,1 – 80,3 | 54,5 – 60,0 | 1/42 | 0/42 |
| CPU 2 núcleos a 100% | 1,14 – 1,17× | 1,02 – 1,03× | 1,04 | 1,02 | 76,0 – 83,8 | 55,6 – 63,4 | 13/42 | 0/42 |
| CPU 100% + MQTT 130 msg/s | 1,15 – 1,20× | 1,02 – 1,04× | 1,06 | 1,04 | 76,4 – 84,2 | 56,2 – 62,2 | 12/42 | 0/42 |
| CPU 100% + MQTT 2.000 msg/s | 1,25 – 1,33× | 1,04 – 1,08× | 1,16 | 1,06 | 74,0 – 83,8 | 57,3 – 63,4 | 8/42 | 0/42 |
| CPU 100% + 1.536 MiB ocupados | 1,15 – 1,17× | 1,01 – 1,03× | 1,04 | 1,02 | 76,4 – 84,2 | 56,2 – 63,9 | 15/42 | 0/42 |
| CPU 100% + 6.144 MiB ocupados | — | 1,01 – 1,03× | — | 1,02 | — | 56,8 – 62,2 | — | 0/42 |
| CPU 100% + banda de memória e cartão SD | 4,88 – 6,68× | 2,18 – 3,80× | 1,67 | 1,66 | 77,9 – 84,7 | 57,9 – 63,9 | 37/42 | 0/42 |

## Perfis de dispositivo (cota de CPU e teto de RAM), 1 pacote

| Perfil | média ÷ sem limite, rasp 4 | média ÷ sem limite, rasp 5 | degradação do p95, rasp 4 | degradação do p95, rasp 5 | p95 da árvore, rasp 4 (ms) | p95 da árvore, rasp 5 (ms) | p99 da árvore, rasp 4 (ms) | p99 da árvore, rasp 5 (ms) | pico de memória do cgroup, rasp 4 (MiB) | pico de memória do cgroup, rasp 5 (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| sem limite | 1,00× | 1,00× | 1,0× | 1,0× | 3,70 | 0,45 | 4,76 | 0,47 | 111 – 119 | 142 – 150 |
| 1 núcleo e 1.024 MiB | 0,99 – 1,01× | 1,00 – 1,01× | 1,0× | 1,0× | 3,70 | 0,45 | 4,77 | 0,47 | 111 – 119 | 142 – 150 |
| meio núcleo e 512 MiB | 2,00 – 2,03× | 2,01 – 2,04× | 3,2 – 14,4× | 1,0 – 9,3× | 53,48 | 0,45 | 55,92 | 0,68 | 111 – 119 | 142 – 150 |
| um quinto de núcleo e 256 MiB | 5,03 – 5,11× | 5,08 – 5,16× | 7,7 – 22,8× | 1,1 – 74,6× | 84,41 | 0,48 | 86,65 | 80,71 | 111 – 119 | 142 – 150 |

## Tempo por chamada e por pacote em cada lote, sem carga

| Modelo | pacotes por chamada | média por chamada, rasp 4 (ms) | média por chamada, rasp 5 (ms) | por pacote, rasp 5 (µs) | rasp 5 mais rápido |
|---|---|---|---|---|---|
| Decision tree | 1 | 3,59 | 0,43 | 434,53 | 8,3× |
| Decision tree | 32 | 3,64 | 0,45 | 14,15 | 8,0× |
| Decision tree | 1.024 | 4,84 | 0,75 | 0,73 | 6,5× |
| Decision tree | 18.925 | 34,64 | 8,76 | 0,46 | 4,0× |
| LDA | 1 | 4,16 | 0,59 | 585,48 | 7,1× |
| LDA | 32 | 4,24 | 0,61 | 19,09 | 6,9× |
| LDA | 1.024 | 5,85 | 0,98 | 0,95 | 6,0× |
| LDA | 18.925 | 44,72 | 11,12 | 0,59 | 4,0× |
| Gradient boosting | 1 | 4,28 | 0,59 | 585,53 | 7,3× |
| Gradient boosting | 32 | 4,64 | 0,68 | 21,21 | 6,8× |
| Gradient boosting | 1.024 | 8,26 | 2,45 | 2,39 | 3,4× |
| Gradient boosting | 18.925 | 89,45 | 35,06 | 1,85 | 2,6× |
| Gaussian naive Bayes | 1 | 5,87 | 1,03 | 1.025,41 | 5,7× |
| Gaussian naive Bayes | 32 | 6,04 | 1,08 | 33,63 | 5,6× |
| Gaussian naive Bayes | 1.024 | 8,55 | 1,77 | 1,73 | 4,8× |
| Gaussian naive Bayes | 18.925 | 65,33 | 18,23 | 0,96 | 3,6× |
| QDA | 1 | 5,94 | 1,05 | 1.048,74 | 5,7× |
| QDA | 32 | 6,14 | 1,10 | 34,46 | 5,6× |
| QDA | 1.024 | 9,82 | 1,93 | 1,88 | 5,1× |
| QDA | 18.925 | 79,86 | 22,01 | 1,16 | 3,6× |
| SVM | 1 | 6,75 | 1,28 | 1.275,59 | 5,3× |
| SVM | 32 | 16,46 | 5,68 | 177,62 | 2,9× |
| SVM | 1.024 | 323,94 | 143,31 | 139,95 | 2,3× |
| SVM | 18.925 | 5.848,33 | 2.634,52 | 139,21 | 2,2× |
| Random forest | 1 | 22,92 | 5,77 | 5.765,23 | 4,0× |
| Random forest | 32 | 23,71 | 6,30 | 196,88 | 3,8× |
| Random forest | 1.024 | 33,66 | 11,28 | 11,01 | 3,0× |
| Random forest | 18.925 | 232,84 | 84,15 | 4,45 | 2,8× |

## Rasp 5: degradação do p95 por lote em cada condição (faixa entre os 7 modelos)

| Condição | lote 1 | lote 32 | lote 1.024 | lote 18.925 |
|---|---|---|---|---|
| CPU 2 núcleos a 50% | 1,01 – 1,02× | 1,01 – 1,03× | 1,00 – 1,04× | 0,99 – 1,07× |
| CPU 2 núcleos a 100% | 1,02 – 1,03× | 1,01 – 1,04× | 1,00 – 1,08× | 1,00 – 1,06× |
| CPU 100% + MQTT 130 msg/s | 1,02 – 1,04× | 1,02 – 1,05× | 1,01 – 1,06× | 1,00 – 1,05× |
| CPU 100% + MQTT 2.000 msg/s | 1,04 – 1,08× | 1,03 – 1,09× | 1,00 – 1,13× | 0,98 – 1,06× |
| CPU 100% + 1.536 MiB ocupados | 1,01 – 1,03× | 1,01 – 1,03× | 1,00 – 1,04× | 0,99 – 1,02× |
| CPU 100% + 6.144 MiB ocupados | 1,01 – 1,03× | 1,01 – 1,04× | 1,00 – 1,07× | 0,98 – 1,04× |
| CPU 100% + banda de memória e cartão SD | 2,18 – 3,80× | 1,61 – 3,75× | 1,09 – 3,71× | 1,07 – 2,45× |
| 1 núcleo e 1.024 MiB | 1,00 – 1,01× | 0,99 – 1,00× | 0,96 – 1,02× | 0,99 – 1,00× |
| meio núcleo e 512 MiB | 1,02 – 9,33× | 1,01 – 9,50× | 1,06 – 4,36× | 2,01 – 6,58× |
| um quinto de núcleo e 256 MiB | 1,06 – 74,58× | 1,08 – 71,94× | 1,40 – 44,80× | 5,02 – 9,89× |

## Rasp 5: recursos medidos a cada segundo, 1 pacote

| Condição | temperatura máx. (°C) | ventoinha máx. (rpm) | potência média (W) | relógio mín. (MHz) | ocupação núcleos 0/2/3 (%) | pressão de CPU (%) | pressão de E/S (%) | rede local lo (kB/s) | RAM livre mín. (MiB) | pico residente do worker (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|
| sem carga | 60,0 | 5.305 | 2,86 | 2.400 | 0/100/0 | 0,1 | 0,0 | 0,0 | 7.106 | 201 |
| CPU 2 núcleos a 50% | 61,7 | 5.287 | 3,53 | 2.400 | 50/100/50 | 0,2 | 0,0 | 0,0 | 7.097 | 201 |
| CPU 2 núcleos a 100% | 64,5 | 5.293 | 4,31 | 2.400 | 100/100/100 | 0,1 | 0,0 | 0,0 | 7.081 | 201 |
| CPU 100% + MQTT 130 msg/s | 65,0 | 5.289 | 4,30 | 2.400 | 100/100/100 | 1,2 | 0,0 | 24,4 | 7.084 | 201 |
| CPU 100% + MQTT 2.000 msg/s | 64,5 | 5.298 | 4,33 | 2.400 | 100/100/100 | 7,7 | 0,0 | 358,6 | 7.094 | 201 |
| CPU 100% + 1.536 MiB ocupados | 65,0 | 5.287 | 4,33 | 2.400 | 100/100/100 | 0,1 | 0,0 | 0,0 | 5.518 | 201 |
| CPU 100% + 6.144 MiB ocupados | 65,0 | 5.293 | 4,33 | 2.400 | 100/100/100 | 0,1 | 0,0 | 0,0 | 876 | 201 |
| CPU 100% + banda de memória e cartão SD | 66,1 | 5.338 | 4,69 | 2.400 | 100/100/100 | 33,8 | 24,9 | 0,0 | 5.182 | 201 |
| 1 núcleo e 1.024 MiB | 59,0 | 2.887 | 2,84 | 2.400 | 0/100/0 | 0,1 | 0,0 | 0,0 | 7.176 | 201 |
| meio núcleo e 512 MiB | 57,3 | 5.089 | 2,07 | 2.400 | 0/51/0 | 50,3 | 0,0 | 0,0 | 7.164 | 201 |
| um quinto de núcleo e 256 MiB | 56,8 | 2.881 | 1,82 | 2.400 | 0/21/0 | 79,8 | 0,0 | 0,0 | 7.175 | 201 |

## Rasp 5: conferências da bateria

| Conferência | Resultado |
|---|---|
| células medidas e válidas | 2016/2016 |
| células com throttling durante a medição | 0 |
| custo do medidor no p95 da árvore | 0,17 µs [-0,74; 4,02] |
| verificação de manipulação | passou |
| canário de memória no pior nível | 1,67× |
| deriva por grau de temperatura inicial (canário de CPU) | 0,037% |
| condições com meia-largura do p95 ≤ 2%, lote 1 | 71/84 |
| condições com meia-largura do p95 ≤ 5%, todos os lotes | 288/336 |
| espera de resfriamento total | 21 min |
