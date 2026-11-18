# Pareto final: MCC × p95 × ΔPSS (7 modelos LowVariance)

Fronteira de Pareto de **três eixos** com os números da rodada final sem estresse
(`../rodada-final-sem-estresse-2026-11-15/`) e o MCC do conjunto de teste. Substitui o rascunho de
`../pareto-exploratorio-2026-11-14/`, feito antes desses números. Definições na decisão 190.

## Os três eixos

| Eixo | Direção | Fonte | Incerteza |
|---|---|---|---|
| Qualidade: MCC no teste | maximizar | `outputs/paper_protocol/test.csv` e as predições de cada configuração | IC95% por bootstrap de fluxos inteiros (n efetivo de Kish = 6,62 fluxos) |
| Latência: p95 com 1 linha por chamada | minimizar | rodada final, **em processo** ou **via HTTP em loopback** (uma figura e uma tabela para cada) | IC95% do ticket 24 (bootstrap de dois níveis unido ao IC-t) |
| Memória: ΔPSS contra o modelo nulo | minimizar | rodada final, parte de memória | sorteio dos processos do modelo e do nulo |

## Como a fronteira é lida

- **Fronteira (pontual):** dominância estrita nas estimativas. A domina B se não é pior em nenhum eixo e é melhor em
  algum.
- **P(fronteira):** fração de 1.000 réplicas conjuntas (semente 42) em que o modelo fica na fronteira. Em cada réplica,
  o MCC dos 7 modelos é recalculado sobre os **mesmos fluxos inteiros** sorteados do teste, o p95 pelo bootstrap de
  dois níveis (processos e blocos de 29 chamadas) e o ΔPSS pela mediana dos processos sorteados menos a do nulo.
  P ≥ 0,5 = robustamente não dominado.
- **ε-dominado por:** empate prático com as margens pré-registradas: MCC ±0,005; latência máx(5%, 5 µs); memória
  máx(5%, 1 MiB). Diferença menor que a margem conta como empate. O rascunho usava 64 KiB na memória; aqui é 1 MiB.
- **Hipervolume:** volume dominado no cubo [0, 1]³, com cada eixo entre o ideal (MCC 1; 0 µs; 0 MiB) e a referência:
  o MCC da regra "é MQTT" no teste (0,8592), o pior p95 medido naquela versão da latência e 512 MiB menos o PSS
  mediano do modelo nulo (414,95 MiB de ΔPSS). A contribuição de um modelo é o volume que se perde sem ele.

## Resultados

Valores exatos em `tabelas.md` e em `dados/`.

| Modelo | Fronteira | P(fronteira) | ε-dominado por |
|---|---|---|---|
| DecisionTree | sim | 1,000 | — |
| LDA | sim | 1,000 | DecisionTree |
| GradientBoosting | sim | 0,979 | DecisionTree |
| SVM | sim | 0,847 | DecisionTree, LDA, QDA |
| RandomForest | não | 0,317 | DecisionTree, GradientBoosting |
| GaussianNB | não | 0,086 | DecisionTree, LDA, QDA |
| QDA | não | 0,002 | DecisionTree, LDA |

A tabela é a mesma nas duas versões da latência: o HTTP soma de 3,37 a 3,50 ms a todos e não muda a ordem.
Hipervolume: 0,5947 (em processo) e 0,5167 (via HTTP em loopback).

1. **Robustamente não dominados (P ≥ 0,5):** DecisionTree, LDA, GradientBoosting e SVM.
2. **Pela ε, só a árvore fica de pé.** Ela empata com o GradientBoosting em MCC (0,0019 de diferença) e é mais rápida
   e mais leve; empata com o LDA em memória (a diferença de 1,00 MiB fica dentro da margem de 1 MiB) e é melhor em MCC
   e latência. Com a margem de 64 KiB do rascunho, o LDA ficava fora do alcance da árvore.
3. **A RandomForest tem P = 0,317:** ela é mais lenta e mais pesada que a árvore e o GradientBoosting, então só fica
   na fronteira nas réplicas em que o MCC dela passa o dos dois (as diferenças pontuais são de +0,0017 e −0,0002).
4. **O hipervolume vem quase todo da árvore e do GradientBoosting** (contribuições de 0,0248 e 0,0111 em processo). O
   eixo de memória quase não pesa: a referência de 415 MiB deixa todos os ΔPSS (até 11 MiB) perto de 0.

## Limitações

- O IC do MCC é largo (meia-largura de 0,04 a 0,10) porque o teste tem só 6,6 fluxos efetivos; a P(fronteira) carrega
  essa incerteza.
- Só o regime isolado; degradação e capacidade são do ticket 20. A comparação com o experimento t16 da v1 não foi feita.
- O ponto ideal do hipervolume e a referência de memória (D73(d)) são escolhas; o valor absoluto do hipervolume só
  compara as versões entre si.

## Figuras (PNG, 200 dpi, texto em inglês, Okabe-Ito)

### `figuras/mcc-por-latencia-em-processo.png` e `figuras/mcc-por-latencia-http-loopback.png`

Cada gráfico tem rótulos em caixa com seta (nome, p95, MCC e P(fronteira)) e não leva mais a tabela dentro da imagem.

**Legenda (pt):** MCC no teste × p95 da latência (em processo ou via HTTP em loopback, 1 linha por chamada; escala
logarítmica) dos 7 modelos com seletor LowVariance. Losangos laranja estão na fronteira de Pareto dos três eixos
(MCC, p95 e ΔPSS); círculos azuis são dominados. O tamanho do marcador é o ΔPSS. As barras cinza são os IC95% (MCC por
bootstrap de fluxos inteiros; p95 por bootstrap de dois níveis). Cada ponto traz a probabilidade de pertencer à
fronteira em 1.000 réplicas. A linha tracejada é o MCC da regra "é MQTT". Os valores exatos estão na imagem da tabela correspondente (abaixo).

**Caption (en):** Test-set MCC versus p95 latency (in-process or HTTP over loopback, one row per call; log scale) for
the 7 models with the LowVariance selector. Orange diamonds are on the three-axis Pareto frontier (MCC, p95, ΔPSS);
blue circles are dominated. Marker size is ΔPSS. Grey bars are 95% CIs (MCC by whole-flow bootstrap; p95 by two-level
bootstrap). Each point shows its probability of being on the frontier over 1,000 replicates. The dashed line is the MCC
of the "is MQTT" rule. The exact values are in the matching table image.

### `figuras/tabela-de-valores-do-grafico-mcc-por-latencia-em-processo.png` e `figuras/tabela-de-valores-do-grafico-mcc-por-latencia-http-loopback.png`

A tabela de cada gráfico, em imagem própria: MCC e p95 com IC95%, ΔPSS, fronteira, P(fronteira) e por quem o modelo é
ε-dominado. As linhas da fronteira ficam em laranja claro. O nome repete o do gráfico (`mcc-por-latencia-...`).

## Arquivos

| Item | O que é |
|---|---|
| `gerar_pareto.py` | lê o run, os dados brutos da rodada e `../rodada-final-sem-estresse-2026-11-15/dados/`; confere o IC do MCC contra o `test.csv` e o p95 contra a rodada; grava tudo desta pasta |
| `dados/pareto_em_processo.csv`, `dados/pareto_http_loopback.csv` | uma linha por modelo: eixos com IC, fronteira, P(fronteira), ε, empates e contribuição ao hipervolume |
| `dados/hipervolume.csv` | hipervolume, ideal e referência de cada versão |
| `tabelas.md` | as tabelas em pt-BR |

Reprodução, no PC (precisa de `data/raw/` e de `outputs/paper_protocol/`; ~30 s):

```bash
uv run python analises-pi/pareto-final-2026-11-16/gerar_pareto.py
```

O código da fronteira está em `src/mqtt_dos/pareto.py` (testes em `tests/test_pareto.py`).
