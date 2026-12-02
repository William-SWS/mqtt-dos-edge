# Preditor direto contra o Pipeline, sem estresse (rasp, 2026-11-26)

Os 7 modelos chamados **sem o scikit-learn na chamada** (decisões 194 e 195): o preditor direto lê os parâmetros do
Pipeline treinado e prediz em numpy e Python puro. Antes de medir, cada processo confere que as predições são idênticas
às do Pipeline nas 18.925 linhas do teste (e, desde a decisão 195, também em 100 linhas chamadas uma a uma); se divergir,
o processo recusa subir. Pensado **depois** dos dados de 24/11: é análise adicional, fora do protocolo pré-registrado.
Tabelas em `tabelas.md` (e em PNG em `figuras/`); dados em `dados/`; brutos em `outputs/paper_protocol/device/`
(`preditor_direto_sem_estresse/`, `preditor_direto_cinco_modelos_sem_estresse/` e
`preditor_direto_svm_lotes_pequenos_sem_estresse/`, não versionados).

```bash
for d in preditor_direto_sem_estresse preditor_direto_cinco_modelos_sem_estresse preditor_direto_svm_lotes_pequenos_sem_estresse; do
  uv run --package edge-bench python -m edge_bench.matrix analyze --out outputs/paper_protocol/device/$d
done
uv run python analises-pi/preditor-direto-sem-estresse-2026-11-26/gerar_tabelas_e_figuras.py
```

## O que foi medido

| Rodada (26/11) | Horário | Células | Válidas | O que mede |
|---|---|---|---|---|
| árvore e LDA, lotes de 1, 32, 1.024 e 18.925 | 00:31 – 00:40 | 48 | 48 | latência de uma chamada com B pacotes |
| árvore e LDA, capacidade | 00:40 – 00:55 | 6 | 6 | maior taxa de chegada (1 pacote por pedido) com fila estável |
| GaussianNB, QDA, GB e RF, lotes de 1, 32, 1.024 e 18.925 | 21:26 – 21:56 | 96 | 96 | latência de uma chamada |
| SVM, lotes de 1 e 32 | 22:02 – 22:17 | 12 | 12 | idem; com o preditor direto o SVM fica lento em lotes grandes, então 1.024 e 18.925 ficaram de fora |
| GaussianNB, QDA, GB, RF e SVM, capacidade | 22:19 – 22:56 | 15 | 15 | capacidade, `--rate-max 200000` |

Mesmo protocolo das rodadas anteriores: processo novo, núcleo 2, 1 thread, ordem sorteada, condição de referência.
Nenhuma célula descartada, nenhuma recusa de paridade, `throttled` 0x0 em todas, nenhuma falta de página maior;
temperatura antes das células de 54 a 75 °C. **Comparação:** os números do Pipeline vêm de outras sessões (B = 1 de
15/11; os outros lotes e a capacidade de 24/11 e do complemento de 26/11, ver
`../lotes-e-capacidade-sem-estresse-2026-11-24/`). Entre sessões o p95 já variou até 1,8%, muito menos que as diferenças
aqui.

Definições de vazão, tempo até o alarme no pior caso e capacidade como em
`../lotes-e-capacidade-sem-estresse-2026-11-24/README.md` (decisão 193). 2.035 pacotes/s é o p99 da taxa por segundo na
captura inteira (decisões 92 e 103), não a taxa de um ataque nem um limite de serviço.

## Resultados

1. **Com 1 pacote por chamada, 4 dos 7 modelos passam a sustentar o p99 da taxa por segundo na captura.** Capacidade com
   o preditor direto: árvore 16.818 pacotes/s (8,3× de 2.035), LDA 11.666 (5,7×), QDA 5.306 (2,6×) e GaussianNB 2.857
   (1,4×). GB (1.722; 0,85×), RF (1.161; 0,57×) e SVM (1.009; 0,50×) ficam abaixo. Com o Pipeline, nenhum passa
   (44 a 278 pacotes/s). Tempo até o alarme no pior caso, com 1 pacote: 0,54 ms (árvore), 0,57 ms (LDA), 0,68 ms (QDA)
   e 0,84 ms (GaussianNB).
2. **O ganho com 1 pacote vai de 7× a 69×,** e é maior onde o custo do Pipeline era quase todo fixo: árvore 69×, LDA 52×,
   QDA 33×, RF 31×, GaussianNB 17×, GB 7,4× e SVM 6,9× (latência média, Pipeline ÷ direto). No SVM (2.254 vetores de
   suporte) e no GB (66 árvores), o cálculo do modelo pesa mesmo sem o scikit-learn.
3. **O Pipeline esconde as diferenças de custo entre os modelos.** Com 1 pacote, pelo Pipeline, 6 modelos ficam entre
   3,6 e 6,7 ms (o RF, 23 ms): o custo fixo da chamada domina. Pelo preditor direto, vão de 51,5 µs (árvore) a 977 µs
   (SVM), 19× de diferença. A ordem muda: pelo Pipeline, árvore < LDA < GB < GaussianNB < QDA < SVM < RF; pelo
   direto, árvore < LDA < QDA < GaussianNB < GB < RF < SVM. A árvore é a mais barata nos dois.
4. **O ganho some, ou se inverte, nos lotes grandes, nos modelos percorridos em Python.** Árvore, GB e RF percorrem as
   árvores em Python e o SVM soma o kernel por blocos; o scikit-learn faz isso em código compilado. Razão Pipeline ÷
   direto com 1.024 e 18.925: árvore 1,21× e 0,34×; GB 0,25× e 0,13×; RF 0,40× e 0,16×; SVM já 0,43× com 32. LDA,
   GaussianNB e QDA, todos em numpy, ganham em todos os lotes (de 1,26× a 52×). O preditor direto serve para operar
   pacote a pacote; para lotes grandes, o Pipeline continua melhor nesses quatro modelos.
5. **A capacidade fica de 0,9% a 14,5% abaixo de 1 ÷ latência média** (no Pipeline, até 1,6%). O laço que gera as
   chegadas roda no mesmo processo e custa alguns µs por pedido, o que pesa quando a predição é rápida (árvore −13,4%,
   LDA −7,7%). No RF (−14,5%), com predição de ~0,7 ms, a causa não foi investigada. A capacidade medida é uma
   estimativa conservadora do preditor sozinho.

## Limitações

- Mesmo regime das rodadas anteriores: um núcleo, sem carga concorrente, chegadas espaçadas por igual, features já
  extraídas (a extração não foi medida, ticket 22), sem HTTP.
- **Meia-largura do p95 acima de 1%** em 15 das 26 condições do preditor direto (até ±19,5% no LDA com 1.024). Com
  1 pacote, só três passam de 1%: GaussianNB ±2,44%, SVM ±1,30% e LDA ±1,16%. A média fica dentro de ±2,5% em todas.
  A capacidade tem 3 processos por modelo: mediana e amplitude, sem IC.
- O SVM direto só foi medido com 1 e 32 pacotes por chamada.
- O Pipeline continua sendo o artefato treinado e verificado por hash; o preditor direto é derivado dele e só vale
  enquanto a conferência de paridade passar. No SVM, as predições são idênticas, mas o escore difere em até 5 × 10⁻¹³
  (a libsvm soma em outra ordem).
- Nenhum Pareto foi refeito com o preditor direto.
