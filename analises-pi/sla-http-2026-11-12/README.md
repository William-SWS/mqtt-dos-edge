# SLA via HTTP no Raspberry Pi: 13/11/2026

Latência de uma requisição de predição (B = 1) por HTTP, **em loopback** (cliente e servidor no mesmo Pi), de 7 modelos
(seletor LowVariance), na condição de referência: **desktop desligado e governor `performance` (1,8 GHz)**. É a
medição do limite do projeto (**p95 ≤ 10 ms**), que a bateria de 12/11 só pôde medir em processo. **Exploratória**:
nenhum número daqui é resultado final.

As figuras não têm título e o texto dentro delas está em inglês. **Os valores exatos estão escritos nas próprias
figuras** (decisão 177): colunas de números ao lado dos gráficos, tabelas sob eles e rótulos nos pontos; as barras de IC
continuam desenhadas. Os mesmos valores estão em [tabelas.md](tabelas.md). O roteiro, os comandos e as execuções estão na entrada 9 de
[../bateria-ref-2026-11-12/SCRIPTS_PI.md](../bateria-ref-2026-11-12/SCRIPTS_PI.md).

## Como ler

- **Método.** 5 rodadas; em cada uma, os 7 modelos (rodadas pares em ordem inversa). Cada execução sobe um servidor
  novo (1 thread, núcleo 2) e um cliente (núcleo 3) que faz 200 chamadas de aquecimento e 2.000 cronometradas, uma de
  cada vez, em `/ping`, `/predict` (corpo binário) e `/predict-json`, mais 100 chamadas em cada canário antes e depois.
- **`/ping`** é uma chamada HTTP sem modelo: o **piso do HTTP** (servidor, leitura do corpo e cliente).
- **IC de 95%.** O mesmo da bateria de 12/11: bootstrap de dois níveis com blocos circulares (2000 reamostragens,
  semente 42); no **p95**, a união com o IC-t das repetições; no **p99**, o IC bootstrap.
- **Veredito do SLA** (regra fixada antes dos dados): **passa** se o limite superior do IC do p95 do `/predict` for
  ≤ 10 ms; **falha** se o inferior for > 10 ms; **inconclusivo** nos demais casos.
- **Leitura "firme" ou "no limite"** (interpretação, não regra): "firme" quando o p95 está a 10% ou mais do limite.
  Qualquer corte entre 5% e 22% separa os mesmos grupos. Firmes: DecisionTree, LDA, GradientBoosting (passam) e
  RandomForest (falha). No limite: GaussianNB, QDA (passam por 4,5%) e SVM (falha por 2,3%).
- **Decomposição.** p50 do `/predict` = piso do HTTP + modelo em processo + resto. O modelo em processo vem da bateria
  de 12/11 (outro dia, núcleos não fixados); o "resto" (0,8 a 1,1 ms, quase constante) não foi investigado.

## Legendas

**Figura 1. Tempo por requisição `/predict` (p50, p95 e p99) e zoom do p95 de `/predict` e `/predict-json`.**
(a) Os 7 modelos, em ordem do p95; eixo x logarítmico; barras: IC de 95% do p95 e do p99. (b) Os 6 modelos abaixo de
15 ms, eixo linear. A linha tracejada marca 10 ms. Passam no p95 DecisionTree (7,11 ms), LDA (7,71), GradientBoosting
(7,77), GaussianNB (9,53) e QDA (9,55); falham SVM (10,23) e RandomForest (26,7). O p99 de GaussianNB, QDA e SVM passa
de 10 ms (10,2 a 11,0), mas o limite é no p95. O corpo JSON custa 0,34 a 0,44 ms a mais que o binário.

**Figura 2. De onde vem o p50 do `/predict`.** Piso do HTTP (`/ping`, ≈ 2,55 ms em todos), modelo em processo (bateria
de 12/11) e o resto (0,8 a 1,1 ms). O piso do HTTP consome ≈ 25% do orçamento de 10 ms antes de o modelo rodar.

**Figura 3. Deriva entre rodadas.** (a) Variação do p95 do `/predict` em relação à rodada 1, por modelo: +0,3% a +3,6%,
maior no GaussianNB e no QDA. (b) Temperatura no início de cada execução (pontos) e mediana por rodada (traço): de 57,4 °C
na rodada 1 a 65,2 °C na 5. A rodada 1 foi a mais fria; as rodadas pares têm ordem inversa. Diferenças de ≈ 3% não são
interpretáveis.

## Captions (English)

Models use the LowVariance selector; B = 1 record per request; latency is measured over HTTP on the loopback interface
(client and server on the same Raspberry Pi 4). Percentiles describe the distribution of request durations; error
bars are exploratory 95% confidence intervals (two-level block bootstrap; for p95, the union with the t-interval
across repetitions). The dashed line marks the 10 ms limit.

**Figure 1. Time per `/predict` request (p50, p95, p99), and zoom on the p95 of `/predict` and `/predict-json`.**
(a) All 7 models ordered by p95, log-scaled x axis. (b) The 6 models below 15 ms, linear axis. DecisionTree (7.11 ms),
LDA (7.71), GradientBoosting (7.77), GaussianNB (9.53) and QDA (9.55) pass at p95; SVM (10.23) and RandomForest (26.7)
do not. The p99 of GaussianNB, QDA and SVM exceeds 10 ms (10.2 to 11.0), but the limit applies to p95. A JSON body costs
0.34 to 0.44 ms more than the binary one.

**Figure 2. Where the median `/predict` time goes.** HTTP floor (`/ping`, ≈ 2.55 ms for all models), model in process
(from the earlier 12 Nov run, different day, cores not pinned) and the remainder (0.8 to 1.1 ms). The HTTP floor uses
≈ 25% of the 10 ms budget before any model runs.

**Figure 3. Drift across rounds.** (a) Change in the p95 of `/predict` relative to round 1, by model: +0.3% to +3.6%,
largest for GaussianNB and QDA. (b) Temperature at the start of each run (dots) and per-round median (bar): from 57.4 °C in round
1 to 65.2 °C in round 5. Round 1 was the coldest; even rounds run in reverse order. Differences of ≈ 3% are not
interpretable.

**Figura 4. Temperatura de cada execução ao longo da bateria.** Cada traço é uma execução, do início (hora e temperatura
antes de subir o servidor) ao marcador (depois de derrubá-lo); a cor e a forma indicam o modelo; a linha tracejada é o
limite térmico de 80 °C. Foram 35 execuções em 63 min, de 52,1 °C (primeira) a 68,6 °C (maior leitura final), com
`throttled = 0x0` nas 70 leituras. A subida dentro de uma execução teve mediana de 2,9 °C (de 1,5 a 4,8 °C).

**Figura 5. Hora e temperatura exatas de cada execução** (complementar à figura 4, que rotula só a temperatura final de cada execução).
Uma célula por modelo e rodada: temperatura no início → no fim e hora de início–fim; a cor é a temperatura no início
(escala de 50 a 75 °C, a mesma faixa da bateria de 12/11). As rodadas 2 e 4 rodam os modelos em ordem inversa. Os valores
estão na tabela abaixo.

## Captions (English), figures 4 and 5

**Figure 4. Temperature of each run along the battery.** Each line is one run, from its start (time and temperature
before the server starts) to the marker (after the server is stopped); colour and shape indicate the model; the dashed
line is the 80 °C thermal limit. 35 runs in 63 min, from 52.1 °C (first) to 68.6 °C (highest final reading), with
`throttled = 0x0` in all 70 readings. The rise within a run had a median of 2.9 °C (1.5 to 4.8 °C).

**Figure 5. Exact time and temperature of each run** (supplementary to Figure 4, with value labels on purpose). One cell
per model and round: temperature at start → at end, and start–end time; colour is the temperature at the start
(scale 50 to 75 °C, the same range as the 12 Nov battery). Rounds 2 and 4 run the models in reverse order.

### Hora e temperatura de cada execução

A temperatura é lida pelo `vcgencmd` só antes de subir o servidor e depois de derrubá-lo, como na bateria de 12/11.

| Rodada | Modelo | Início | °C | Fim | °C | Subida |
|---|---|---|---|---|---|---|
| 1 | DecisionTree | 18:28:45 | 52,1 | 18:29:53 | 56,0 | 3,9 |
| 1 | LDA | 18:30:13 | 55,0 | 18:31:24 | 57,4 | 2,4 |
| 1 | GaussianNB | 18:31:44 | 55,5 | 18:33:01 | 60,3 | 4,8 |
| 1 | QDA | 18:33:21 | 57,4 | 18:34:39 | 60,8 | 3,4 |
| 1 | GradientBoosting | 18:34:59 | 57,9 | 18:36:10 | 61,8 | 3,9 |
| 1 | SVM | 18:36:30 | 58,4 | 18:37:57 | 61,3 | 2,9 |
| 1 | RandomForest | 18:38:17 | 58,9 | 18:40:52 | 63,3 | 4,4 |
| 2 | RandomForest | 18:41:12 | 60,8 | 18:43:47 | 63,3 | 2,5 |
| 2 | SVM | 18:44:07 | 60,8 | 18:45:36 | 64,7 | 3,9 |
| 2 | GradientBoosting | 18:45:56 | 61,8 | 18:47:08 | 64,2 | 2,4 |
| 2 | QDA | 18:47:28 | 61,3 | 18:48:48 | 65,2 | 3,9 |
| 2 | GaussianNB | 18:49:08 | 61,8 | 18:50:27 | 66,2 | 4,4 |
| 2 | LDA | 18:50:47 | 62,3 | 18:51:58 | 65,2 | 2,9 |
| 2 | DecisionTree | 18:52:18 | 64,2 | 18:53:27 | 65,7 | 1,5 |
| 3 | DecisionTree | 18:53:47 | 62,8 | 18:54:56 | 65,2 | 2,4 |
| 3 | LDA | 18:55:16 | 63,3 | 18:56:28 | 66,7 | 3,4 |
| 3 | GaussianNB | 18:56:48 | 63,7 | 18:58:08 | 65,2 | 1,5 |
| 3 | QDA | 18:58:28 | 62,8 | 18:59:47 | 66,2 | 3,4 |
| 3 | GradientBoosting | 19:00:07 | 64,2 | 19:01:19 | 66,2 | 2,0 |
| 3 | SVM | 19:01:39 | 62,8 | 19:03:08 | 66,2 | 3,4 |
| 3 | RandomForest | 19:03:28 | 64,2 | 19:06:03 | 67,2 | 3,0 |
| 4 | RandomForest | 19:06:23 | 65,2 | 19:08:57 | 67,2 | 2,0 |
| 4 | SVM | 19:09:17 | 64,7 | 19:10:46 | 67,6 | 2,9 |
| 4 | GradientBoosting | 19:11:06 | 64,7 | 19:12:18 | 68,1 | 3,4 |
| 4 | QDA | 19:12:38 | 64,7 | 19:13:58 | 67,2 | 2,5 |
| 4 | GaussianNB | 19:14:18 | 65,2 | 19:15:38 | 67,6 | 2,4 |
| 4 | LDA | 19:15:58 | 64,7 | 19:17:10 | 67,6 | 2,9 |
| 4 | DecisionTree | 19:17:30 | 65,2 | 19:18:39 | 67,2 | 2,0 |
| 5 | DecisionTree | 19:18:59 | 64,7 | 19:20:08 | 67,6 | 2,9 |
| 5 | LDA | 19:20:28 | 65,7 | 19:21:40 | 67,6 | 1,9 |
| 5 | GaussianNB | 19:22:00 | 65,2 | 19:23:19 | 68,6 | 3,4 |
| 5 | QDA | 19:23:39 | 64,7 | 19:24:59 | 67,2 | 2,5 |
| 5 | GradientBoosting | 19:25:19 | 65,7 | 19:26:32 | 68,1 | 2,4 |
| 5 | SVM | 19:26:52 | 65,7 | 19:28:20 | 68,1 | 2,4 |
| 5 | RandomForest | 19:28:40 | 64,7 | 19:31:16 | 68,1 | 3,4 |

## Limites

- Exploratório, de **um Pi**, um boot e um ambiente (pseudorreplicação): os intervalos cobrem a variação entre
  processos e entre chamadas, não entre máquinas nem temperaturas ambiente.
- Ordem das execuções só parcialmente balanceada (rodadas pares invertidas) e temperatura crescente (57,4 → 65,2 °C, mediana por rodada).
- Só 7 dos 11 modelos da bateria de 12/11 (sem MutualInformation k=5 e k=8). Sem B = 1024 e sem memória.
- **Loopback:** não cobre rede, Wi-Fi nem cliente remoto. Um cliente, sem concorrência nem fila. Os corpos são montados
  antes de cronometrar. O núcleo fixo (servidor no 2, cliente no 3) difere da bateria de 12/11.
- Sem eixo de qualidade (MCC, F1): nada aqui ordena modelos nem forma fronteira de Pareto.

## Arquivos

- `figuras/fig1-sla` a `fig5-temperatura-valores`, em `.png` (300 dpi); o script também grava `.pdf`, que **não é versionado**.
- `tabelas.md`: os valores numéricos das figuras (gerado pelo script).
- `dados/sla_*.csv`: os 5 CSVs agregados (sem durações por chamada).
- `gerar_dados.py`: calcula os CSVs e os ICs a partir dos dados brutos de `outputs/paper_protocol/device/sla_http/`
  (não versionados).
- `gerar_figuras.py`: gera as figuras e o `tabelas.md` a partir de `dados/`:

```bash
uv run python analises-pi/sla-http-2026-11-12/gerar_figuras.py
```

- `cliente_http.py` e `sla_http.sh`: o cliente de carga e o laço que rodam no Pi.
