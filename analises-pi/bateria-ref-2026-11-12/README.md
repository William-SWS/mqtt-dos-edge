# Bateria de medições no Raspberry Pi: 12/11/2026

Latência de inferência e memória de 11 configurações (modelo × seletor de variáveis) num Raspberry Pi 4 sem
ventoinha, na condição de referência: **desktop desligado e governor `performance` (1,8 GHz)**. As medições são
**exploratórias**: nenhum número daqui é resultado final.

As figuras não têm título e o **texto dentro delas está em inglês** (eixos, legendas curtas e nomes das configurações, com
ponto decimal). **Os valores exatos estão escritos nas próprias figuras** (decisão 177): colunas de números ao lado de
cada gráfico, tabelas sob os gráficos e rótulos nos pontos; as barras de IC continuam desenhadas. As legendas completas
estão abaixo, em português e em inglês, e os mesmos valores estão em [tabelas.md](tabelas.md), em português.

## Como ler

- **Método.** Cada repetição é um processo novo (1 thread). Por tamanho de lote B (1 e 1024): 200 chamadas de
  aquecimento e 2.000 chamadas cronometradas ao `predict`, em sequência. 5 repetições por configuração (3 nos controles
  da árvore). O SVM em B = 1024 foi medido à parte: 10 repetições de 1.000 chamadas, em duas metades de 5 com 5 minutos
  de descanso.
- **O que é.** Latência **em processo** (sem rede, HTTP nem JSON) e memória do processo. O limite do projeto
  (p95 ≤ 10 ms) vale via HTTP, que ainda não foi medido; a linha de 10 ms nas figuras só mostra quem já o ultrapassa em
  processo.
- **Configurações.** "k = 5" e "k = 8" são os modelos com o seletor MutualInformation (5 e 8 variáveis); as demais usam
  o seletor LowVariance. Nas figuras, "Tree (start)" e "Tree (end)" (árvore, início e fim) são a mesma árvore medida no
  começo e no fim da bateria (controle de deriva).
- **p50, p95, p99.** Percentis das durações das chamadas: "95% das chamadas levaram até X". Descrevem a distribuição.
- **Intervalo de confiança (IC) de 95%, exploratório.** Bootstrap de dois níveis: reamostra as repetições e, dentro
  delas, blocos circulares de chamadas consecutivas (para respeitar a autocorrelação), com 2.000 reamostragens e semente
  42. No **p95**, a barra é a união desse intervalo com o IC-t das repetições (média ± t·dp/√R), porque com 5 repetições o
  bootstrap fica estreito demais (figura 7). No **p99**, é o IC bootstrap. Em muitos casos as barras do p95 ficam
  escondidas atrás do marcador, de tão estreitas.
- **ΔPSS.** Memória que o modelo acrescenta ao processo: PSS (memória rateada) menos o PSS de um "modelo nulo" (mesmo
  processo sem o modelo). **PSS** é a memória rateada do processo; **pico** (maxrss) é a memória residente máxima.
- **Custo fixo e por registro.** Ajuste t(B) = a + b·B com as medianas de B = 1 e B = 1024: `a` é o custo de qualquer
  chamada, `b` o de cada registro adicional.
- **Autocorrelação de lag 1.** Correlação entre a duração de uma chamada e a da seguinte; alta quer dizer que as
  chamadas lentas vêm em grupos. O n efetivo de uma repetição é n·(1−ρ)/(1+ρ).

## Legendas

**Figura 1. Latência por chamada (p50, p95 e p99) de cada configuração, em ordem do p95 em B = 1.**
(a) B = 1. (b) B = 1024. Eixo x em escala logarítmica. A linha tracejada marca 10 ms. Barras: IC de 95% do p95 e do
p99. Só a RandomForest passa de 10 ms em B = 1 (22,9 a 23,3 ms); as demais ficam entre 3,6 e 6,8 ms. Em B = 1024 a
latência vai de 4,9 ms (árvore) a 37,7 ms (RandomForest) e 326 ms (SVM).

**Figura 2. Custo de cada modelo.**
(a) Custo fixo por chamada, em ms. (b) Custo por registro adicional, em µs (escala logarítmica). Em B = 1 domina o custo
fixo (3,5 a 6,4 ms), exceto na RandomForest (22,4 ms); só o SVM paga caro por registro (307 µs, contra 1,3 µs da árvore;
cerca de 3,2 mil contra 214 mil registros por segundo em lote de 1024).

**Figura 3. Memória.**
(a) ΔPSS por configuração, em MiB; a faixa cinza é a variação do PSS do modelo nulo entre execuções (≈ 0,9 MiB), e
diferenças dentro dela não se distinguem de zero. (b) PSS (círculo) e pico de memória (quadrado); a linha tracejada é o
PSS do modelo nulo (≈ 96 MiB). Só GradientBoosting (≈ 5 MiB) e RandomForest (≈ 12 MiB) acrescentam memória relevante; o
pico fica ≈ 24 MiB acima do PSS em todas, e a RAM do Pi é de 3.795 MiB. O desvio entre repetições é ≤ 0,02 MiB. O ΔPSS
de LDA (−0,02 MiB) é ruído.

**Figura 4. Temperatura.**
(a) Temperatura do processador antes e depois de cada execução, em função da hora, por grupo de modelos; a linha
tracejada é o limite térmico de 80 °C (nenhuma execução chegou lá: `throttled = 0x0` em todas). (b) Variação da latência
da árvore entre o início (51 °C) e o fim (72 °C) da bateria: de +1,4% a +2,0%. A ordem das execuções coincide com a
temperatura, então diferenças menores que ≈ 3% entre modelos não são interpretáveis.

**Figura 5. Autocorrelação de lag 1** das durações das chamadas, por configuração e lote. Em B = 1 fica entre 0,4 e 0,63
(n efetivo de 450 a 910 em 2.000 chamadas); em B = 1024, GradientBoosting e RandomForest caem para 0,03 a 0,11, porque
chamadas longas diluem a interferência.

**Figura 6. SVM em B = 1024, repetição a repetição** (p50, p95 e p99). As repetições 1 a 5 são a metade a e as 6 a 10 a
metade b, separadas por 5 minutos de descanso (linha tracejada). Mesma mediana nas duas metades (321,0 ms) apesar de
74 e 75 °C; a 1ª repetição da metade b foi 1,6% mais lenta. O eixo y não começa em zero.

**Figura 7. Qualidade do IC.** Razão entre a meia-largura do IC-t das repetições e a do IC bootstrap, por configuração e
lote. Acima de 1, o bootstrap é mais estreito que o IC-t. No p95 a razão chega a 2,1 (3 repetições) e fica entre 1,3 e
1,9 com 5 repetições, o que mostra que o bootstrap subestima a incerteza com poucos processos; no p99 ocorre o contrário
(o bootstrap é mais largo, por causa da cauda agrupada).

## Captions (English)

Configurations: "k = 5" and "k = 8" use the MutualInformation selector (5 and 8 features); all others use LowVariance.
"Tree (start)" and "Tree (end)" are the same decision tree measured at the beginning and at the end of the run
(drift control). B is the batch size (records per call). Percentiles (p50, p95, p99) describe the distribution of call
durations. Error bars are exploratory 95% confidence intervals: a two-level bootstrap (resampling repetitions, then
circular blocks of consecutive calls) for p99, and, for p95, the union of that interval and the t-interval across
repetitions.

**Figure 1. Per-call inference latency (p50, p95 and p99) of each configuration, ordered by p95 at B = 1.**
(a) B = 1. (b) B = 1024. Log-scaled x axis. The dashed line marks 10 ms. Only RandomForest exceeds 10 ms at B = 1
(22.9 to 23.3 ms); all others are between 3.6 and 6.8 ms. At B = 1024, latency ranges from 4.9 ms (tree) to 37.7 ms
(RandomForest) and 326 ms (SVM). In-process latency (no network, HTTP or JSON).

**Figure 2. Cost of each model.**
(a) Fixed cost per call (ms). (b) Cost per additional record (µs, log scale). At B = 1 the fixed cost dominates
(3.5 to 6.4 ms), except for RandomForest (22.4 ms); only the SVM pays a high per-record cost (307 µs versus 1.3 µs for
the tree; about 3.2 thousand versus 214 thousand records per second at B = 1024). Model t(B) = a + b·B fitted to the
medians at B = 1 and B = 1024.

**Figure 3. Memory.**
(a) ΔPSS (memory added by the model relative to a null model) in MiB; the grey band is the variation of the null
model's PSS across runs (≈ 0.9 MiB), and differences within it are indistinguishable from zero. (b) PSS (circle) and
peak resident memory (square); the dashed line is the null model's PSS (≈ 96 MiB). Only GradientBoosting (≈ 5 MiB) and
RandomForest (≈ 12 MiB) add relevant memory; the peak is ≈ 24 MiB above the PSS in all cases, and the Pi has
3,795 MiB of RAM. Standard deviation across repetitions ≤ 0.02 MiB. The ΔPSS of LDA (−0.02 MiB) is noise.

**Figure 4. Temperature.**
(a) Processor temperature before and after each run, by time of day and model group; the dashed line is the 80 °C
thermal limit (no run reached it: `throttled = 0x0` in all runs). (b) Change in the tree's latency between the start
(51 °C) and the end (72 °C) of the run: +1.4% to +2.0%. Run order coincides with temperature, so differences smaller
than ≈ 3% between models are not interpretable.

**Figure 5. Lag-1 autocorrelation of call durations**, by configuration and batch size. At B = 1 it ranges from 0.4 to
0.63 (effective n of 450 to 910 out of 2,000 calls); at B = 1024 it falls to 0.03–0.11 for GradientBoosting and
RandomForest, because long calls dilute the interference.

**Figure 6. SVM at B = 1024, repetition by repetition** (p50, p95 and p99). Repetitions 1–5 are half a and 6–10 are
half b, separated by a 5-minute rest (dashed line). Both halves have the same median (321.0 ms) despite reaching 74
and 75 °C; the first repetition of half b was 1.6% slower. The y axis does not start at zero.

**Figure 7. Confidence-interval quality.** Ratio between the half-width of the t-interval across repetitions and that
of the bootstrap interval, by configuration and batch size. Values above 1 mean the bootstrap interval is narrower
than the t-interval. For p95 the ratio reaches 2.1 (3 repetitions) and lies between 1.3 and 1.9 with 5 repetitions, so
the bootstrap underestimates the uncertainty with few processes; for p99 the opposite holds (the bootstrap is wider,
because slow calls cluster).

## Figura complementar 8: hora e temperatura exatas de cada execução

A **figura 8** (`figuras/fig8-temperatura-valores.png`) mostra, para cada execução
e em ordem cronológica, a hora e a temperatura do **início** (círculo vazio) e do **fim** (marcador cheio). É uma figura
complementar, que reúne todas as horas e temperaturas exatas (a figura 4 traz os rótulos de temperatura dos pontos e a
variação da árvore). Os valores estão na tabela abaixo. A
temperatura é lida pelo `vcgencmd` só antes e depois de cada execução, nunca durante.

**Figure 8. Exact start and end time and temperature of each run**, in chronological order. Open circle: start of the
run; filled marker: end. Supplementary to Figure 4, with value labels on purpose. Temperature is read only before and
after each run.

| Execução | Início | Temperatura no início (°C) | Fim | Temperatura no fim (°C) | Subida (°C) | Duração (min) | `throttled` |
|---|---|---|---|---|---|---|---|
| Árvore (início) | 18:56:11 | 51,1 | 18:57:35 | 55,0 | 3,9 | 1,4 | 0x0 → 0x0 |
| LDA | 18:58:06 | 53,0 | 19:00:30 | 57,9 | 4,9 | 2,4 | 0x0 → 0x0 |
| GaussianNB | 19:01:00 | 55,0 | 19:04:12 | 59,9 | 4,9 | 3,2 | 0x0 → 0x0 |
| QDA | 19:04:42 | 56,4 | 19:08:08 | 60,8 | 4,4 | 3,4 | 0x0 → 0x0 |
| GradientBoosting | 19:08:38 | 56,4 | 19:11:31 | 60,8 | 4,4 | 2,9 | 0x0 → 0x0 |
| GradientBoosting, k = 5 | 19:12:01 | 56,0 | 19:14:45 | 60,8 | 4,8 | 2,7 | 0x0 → 0x0 |
| GradientBoosting, k = 8 | 19:15:15 | 57,4 | 19:18:04 | 60,3 | 2,9 | 2,8 | 0x0 → 0x0 |
| RandomForest | 19:18:34 | 57,9 | 19:29:25 | 63,7 | 5,8 | 10,8 | 0x0 → 0x0 |
| RandomForest, k = 5 | 19:29:55 | 60,8 | 19:40:33 | 66,2 | 5,4 | 10,6 | 0x0 → 0x0 |
| RandomForest, k = 8 | 19:41:03 | 61,8 | 19:51:51 | 67,2 | 5,4 | 10,8 | 0x0 → 0x0 |
| SVM, B = 1 | 19:52:21 | 64,7 | 19:54:02 | 66,7 | 2,0 | 1,7 | 0x0 → 0x0 |
| SVM, B = 1024 (a) | 19:54:32 | 63,7 | 20:22:18 | 74,0 | 10,3 | 27,8 | 0x0 → 0x0 |
| SVM, B = 1024 (b) | 20:27:48 | 63,7 | 20:55:35 | 75,4 | 11,7 | 27,8 | 0x0 → 0x0 |
| Árvore (fim) | 20:56:05 | 71,5 | 20:57:30 | 72,0 | 0,5 | 1,4 | 0x0 → 0x0 |

Maior subida numa execução: SVM com B = 1024 (+10,3 e +11,7 °C); nenhuma execução chegou a 80 °C.

## Limites

- Exploratório, de **um Pi**, um boot e um ambiente (pseudorreplicação): os intervalos cobrem a variação entre
  processos e entre chamadas, não entre máquinas ou temperaturas ambiente.
- A ordem das execuções não foi sorteada e a temperatura cresceu ao longo da bateria.
- Poucas repetições (5; 3 nos controles; 10 só no SVM em B = 1024). O B = 1024 do SVM tem 1.000 chamadas por repetição.
- Sem eixo de qualidade (MCC, F1): nada aqui ordena modelos nem forma fronteira de Pareto.
- Latência em processo: não cobre rede, HTTP, JSON nem extração de variáveis.

## Arquivos

- `figuras/fig1-latencia` a `fig7-qualidade-ic` e a complementar `fig8-temperatura-valores`, em `.png` (300 dpi, fundo branco). O script também grava `.pdf` (vetorial, fontes embutidas), mas os PDFs **não são versionados** (`*.pdf` está no `.gitignore`): rode o script para tê-los.
  Larguras de 160 a 310 mm, para caber as colunas de números (as figuras deixaram de seguir a largura de periódico). Texto em inglês; fonte Arial (ou Liberation Sans /
  DejaVu Sans, se faltar). Paleta Okabe-Ito, com forma de marcador própria em cada série. O periódico ainda não foi
  escolhido: largura, fonte e formato devem ser conferidos nas instruções dele antes do envio.
- `tabelas.md`: os valores numéricos de todas as figuras.
- `dados/ref_*.csv`: os 4 CSVs agregados (sem durações por chamada).
- `gerar_dados.py`: calcula os 4 CSVs agregados e os ICs a partir dos dados brutos de `outputs/paper_protocol/device/` (não versionados); reproduz `dados/` byte a byte (semente 42).
- `gerar_figuras.py`: gera as figuras e o `tabelas.md` a partir de `dados/`:

```bash
uv run python analises-pi/bateria-ref-2026-11-12/gerar_figuras.py
```

Os dados brutos (a duração de cada chamada) ficam fora do repositório, em `outputs/` (não versionado).
