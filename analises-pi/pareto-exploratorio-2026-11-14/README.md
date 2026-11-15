# Pareto exploratório: MCC × p95 × ΔPSS (7 modelos)

Fronteira de Pareto de **três eixos** (qualidade, latência e memória) com as medições que já existem, no formato dos
gráficos antigos do `legacy/paretto/` (pontos com barras de IC, fronteira em laranja, dominados em azul) e com os
**valores numéricos escritos em toda figura** (tabela sob os gráficos ou coluna de números ao lado). É um
**rascunho exploratório**: o Pareto final, com probabilidade de pertencer à fronteira e hipervolume, é o ticket 21.

## Os três eixos

| Eixo | Direção | Fonte | Incerteza mostrada |
|---|---|---|---|
| Qualidade: MCC no conjunto de teste | maximizar | `outputs/paper_protocol/test.csv` (cópia dos números em `dados/`) | IC 95% por bootstrap de fluxos inteiros |
| Latência: p95 com B = 1 | minimizar | **HTTP** (`/predict` em loopback, bateria do SLA de 13/11) ou **em processo** (bateria de 12/11) | IC exploratório da D164 (no p95, a união do bootstrap com o IC-t) |
| Memória: ΔPSS contra o modelo nulo | minimizar | bateria de 12/11 | mínimo e máximo entre as repetições (n = 5; a árvore, 6) |

- **Duas versões da latência:** `http` é a que a bateria de uma hora mediu (7 modelos); `inproc` é o eixo do
  protocolo (D91) e serve de conferência. **A fronteira sai igual nas duas.** O HTTP soma cerca de 2,55 ms em todos os
  modelos, o que desloca os pontos mas não muda a ordem.
- **Só os 7 modelos LowVariance.** As variantes MI-k5 e MI-k8 (GradientBoosting e RandomForest) não entram: elas só têm
  MCC na validação, sem MCC no teste e sem IC por fluxo.
- **O RandomForest entra**, mesmo falhando o SLA (p95 de 26,73 ms via HTTP).

## Como a fronteira é lida

Todas usam os três eixos juntos. Os valores estão em `tabelas.md`.

- **Pontual (losango laranja):** dominância estrita nas estimativas pontuais. A domina B se A não é pior em nenhum eixo
  e é melhor em algum. É a regra do ticket 21 para cada reamostragem.
- **ε (coluna `Eps`):** só vale como "empate prático" da D73/D91. Margens: MCC ± 0,005; latência máx(5%, 5 µs); ΔPSS
  máx(5%, 64 KiB). Diferença menor que a margem conta como empate.
- **Possível (`Poss`) e Certa (`Cert`):** dominância de intervalos. *Possível*: nem o pior caso de nenhum modelo domina o
  melhor caso dele. *Certa*: nem o melhor caso de nenhum modelo domina o pior caso dele. Não são probabilidades.

**Resultado (igual nas duas versões de latência):**

| Modelo | Pontual | ε | Possível | Certa | Dominado por |
|---|---|---|---|---|---|
| DecisionTree | sim | sim | sim | sim | |
| LDA | sim | sim | sim | sim | |
| GradientBoosting | sim | não | sim | não | |
| SVM | sim | não | sim | não | |
| GaussianNB | não | não | sim | não | LDA |
| QDA | não | não | sim | não | LDA |
| RandomForest | não | não | sim | não | GradientBoosting |

- **DecisionTree e LDA** são a fronteira em todas as leituras: a árvore tem a menor latência e o MCC alto, e o LDA tem
  a menor memória (ΔPSS ≈ 0).
- **GradientBoosting e SVM** estão na fronteira só nas estimativas pontuais. O GradientBoosting tem MCC 0,0019 acima da
  árvore (dentro do IC e da margem de 0,005) e gasta 5,17 MiB contra 1,26 MiB, então a árvore o ε-domina. O SVM tem MCC
  0,0014 acima do LDA, também dentro da margem, e **falha o SLA** (10,23 ms).
- **GaussianNB e QDA** são dominados pelo LDA: o LDA é melhor em latência e memória, e o MCC deles é igual ou menor.
- **RandomForest** é dominado pelo GradientBoosting em MCC (0,9586 contra 0,9588), latência e memória.
- **Todos são "possíveis"**, porque os IC do MCC são muito largos (de 0,72 a 0,90 nos modelos fracos): com n efetivo de
  Kish de 6,6 fluxos no teste, o MCC não separa os modelos de mesma família.

## Figuras (PNG, 300 dpi, texto em inglês, sem título interno)

Largura de 280 a 285 mm. Os PDFs não são versionados. Os valores exatos estão em cada figura e em `tabelas.md`.

### `figuras/fig1-pareto-http.png` e `figuras/fig1-pareto-inproc.png`

**Legenda (pt):** Fronteira de Pareto exploratória de 7 modelos nos três eixos, em três projeções: (a) MCC × p95, (b)
MCC × ΔPSS e (c) ΔPSS × p95; a fronteira (losango laranja) é a dos três eixos juntos, por isso a mesma nas três
projeções. Círculos azuis são dominados. As barras cinza são o IC de 95% (MCC e p95) e o mínimo e o máximo entre
repetições (ΔPSS). A linha tracejada marca 10 ms (SLA, só na versão HTTP). Cada ponto traz o nome e os dois valores do
painel; a tabela sob os gráficos traz MCC, p95 e ΔPSS com os intervalos, o veredito do SLA via HTTP e se o modelo está
na fronteira. Eixo de latência em escala logarítmica.

**Caption (en):** Exploratory Pareto frontier of 7 models on three axes, shown as three projections: (a) MCC × p95, (b)
MCC × ΔPSS and (c) ΔPSS × p95. The frontier (orange diamonds) is computed on the three axes together, so it is the same
in all projections; blue circles are dominated. Grey bars are the 95% CI (MCC, p95) and the min to max across
repetitions (ΔPSS). The dashed line marks 10 ms (SLA, HTTP version only). Each point is labelled with its name and the
two values of the panel; the table under the plots gives MCC, p95 and ΔPSS with their intervals, the HTTP SLA verdict
and frontier membership. Log scale on the latency axis.

### As três vistas da figura 1, uma por imagem

Mesmos pontos e mesma fronteira da figura 1, com cada gráfico sozinho e maior. Embaixo de cada um, a tabela com os
dois eixos do gráfico, o **terceiro eixo** (marcado com `*`, não plotado, para explicar por que um ponto que parece
dominado na vista pode estar na fronteira) e se o modelo está na fronteira dos três eixos.

| Arquivo | O que mostra | Melhor |
|---|---|---|
| `figuras/fig1a-mcc-por-latencia-http.png` (e `-inproc`) | **MCC × latência** (terceiro eixo: ΔPSS) | para cima e para a esquerda |
| `figuras/fig1b-mcc-por-memoria.png` | **MCC × memória** (terceiro eixo: p95 HTTP) | para cima e para a esquerda |
| `figuras/fig1c-memoria-por-latencia-http.png` (e `-inproc`) | **memória × latência** (terceiro eixo: MCC) | para baixo e para a esquerda |

O gráfico MCC × memória não usa a latência, então é **o mesmo nas duas versões** e sai uma vez só (a coluna do
terceiro eixo traz o p95 HTTP).

**Legenda (pt):** um dos três cortes da fronteira de Pareto exploratória dos 7 modelos. Losango laranja: na fronteira
dos três eixos (estimativas pontuais); círculo azul: dominado. As barras cinza são o IC de 95% (MCC e p95) e o mínimo e
o máximo entre repetições (ΔPSS). Cada ponto traz o nome e os dois valores do gráfico. A tabela sob o gráfico traz os
números exatos com os intervalos, o terceiro eixo e a situação do modelo. A linha tracejada marca 10 ms (SLA, só nas
versões HTTP).

**Caption (en):** One of the three views of the exploratory Pareto frontier of the 7 models. Orange diamond: on the
three-axis frontier (point estimates); blue circle: dominated. Grey bars are the 95% CI (MCC, p95) and the min to max
across repetitions (ΔPSS). Each point is labelled with its name and the two plotted values. The table under the plot
gives the exact numbers with their intervals, the third (unplotted) axis and the model's status. The dashed line marks
10 ms (SLA, HTTP versions only).

### `figuras/fig2-intervalos-http.png` e `figuras/fig2-intervalos-inproc.png`

**Legenda (pt):** Cada eixo com o seu intervalo, nas colunas (a) MCC, (b) p95 e (c) ΔPSS, e as quatro leituras da
fronteira à direita (`Point`, `Eps`, `Poss`, `Cert`; definições acima), junto dos números exatos. Losango laranja: na
fronteira em qualquer caso (`Cert` = sim). Losango vazio: na fronteira só nas estimativas pontuais. Círculo azul:
dominado.

**Caption (en):** Each axis with its own interval, in columns (a) MCC, (b) p95 and (c) ΔPSS, with the four readings of
the frontier on the right (`Point`, `Eps`, `Poss`, `Cert`; defined above) next to the exact numbers. Orange diamond: on
the frontier in every case (`Cert` = yes). Hollow diamond: on the frontier at the point estimates only. Blue circle:
dominated.

## Limites (a página e qualquer texto que cite estas figuras devem mostrá-los)

- **Exploratório.** Não é o Pareto do artigo: não há P(fronteira) por reamostragem conjunta, hipervolume nem tabela
  de empates por reamostragem. É o ticket 21, depois da validação (19) e da carga (20).
- **Três fontes de dias diferentes.** MCC do run `paper_protocol` (teste), latência HTTP de 13/11 e ΔPSS e latência em
  processo de 12/11. As condições (boot, núcleos fixados, temperatura) não são as mesmas.
- **MCC no teste.** O protocolo escolhe na validação e o teste só confirma; aqui o teste entra como eixo de
  qualidade, como a spec do ticket 21 prevê. O n efetivo de Kish do teste é 6,6 fluxos: os IC são largos, e as
  diferenças entre DecisionTree, GradientBoosting e RandomForest (até 0,0019) estão dentro deles.
- **ΔPSS.** O −0,02 MiB do LDA é ruído (a variação do modelo nulo é maior que isso); leia como zero. O SVM usa o
  processo só de B = 1; os outros foram medidos num processo que também rodou B = 1024. A árvore tem duas medições de
  controle (3 repetições cada) e usa a faixa das duas.
- **Latência em processo da árvore:** média de duas medições de controle (início e fim da bateria), com a união dos IC.
- **"Possível" e "Certa"** tratam cada intervalo como um bloco. Não são probabilidades, e a incerteza de cada eixo
  não é independente nem tem a mesma largura.
- **Fronteira sem linha.** Os gráficos antigos ligavam os pontos da fronteira. Em três eixos a fronteira não é uma
  curva em nenhuma das projeções, então a linha foi omitida para não sugerir uma ordem que não existe.
- **Um rasp**, sem ventoinha, e a pseudorreplicação das repetições (mesmo boot e ambiente), como nas duas baterias.

## Arquivos

- `gerar_dados.py`: junta o MCC do teste (`outputs/paper_protocol/test.csv`, **não versionado**), a latência e o ΔPSS
  das duas baterias e calcula as quatro leituras da fronteira (com um autoteste da dominância). Grava `dados/`.
- `gerar_figuras.py`: as figuras (4 combinadas e 5 individuais) e o `tabelas.md`, só a partir de `dados/`.
- `dados/pareto_http.csv` e `dados/pareto_inproc.csv`: uma linha por modelo, com os números de cada eixo, os
  intervalos e as marcas da fronteira. Não há duração de chamada individual.
- `tabelas.md`: os mesmos números das figuras, em pt-BR.

```bash
uv run python analises-pi/pareto-exploratorio-2026-11-14/gerar_dados.py     # precisa de outputs/paper_protocol/test.csv
uv run python analises-pi/pareto-exploratorio-2026-11-14/gerar_figuras.py
```
