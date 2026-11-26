# Preditor direto contra o Pipeline, sem estresse (rasp, 2026-11-26)

A árvore de decisão e o LDA chamados **sem o scikit-learn na chamada** (decisão 194): o preditor direto lê os parâmetros
do Pipeline treinado e prediz em numpy e Python puro. Antes de medir, cada processo confere que as predições são
idênticas às do Pipeline nas 18.925 linhas do teste; se divergir, o processo recusa subir. Pensado **depois** dos dados
de 24/11: é análise adicional, fora do protocolo pré-registrado. Tabelas em `tabelas.md` (e em PNG em `figuras/`);
dados em `dados/`; brutos em `outputs/paper_protocol/device/preditor_direto_sem_estresse/` (não versionado).

```bash
uv run --package edge-bench python -m edge_bench.matrix analyze --out outputs/paper_protocol/device/preditor_direto_sem_estresse
uv run python analises-pi/preditor-direto-sem-estresse-2026-11-26/gerar_tabelas_e_figuras.py
```

## O que foi medido

| Parte | Horário | Células | Válidas | O que mede |
|---|---|---|---|---|
| `lotes-sem-carga --predictor direto` | 00:31 – 00:40 | 48 (árvore e LDA × B ∈ {1; 32; 1.024; 18.925} × 6 processos) | 48 | latência de uma chamada com B pacotes |
| `capacidade-em-processo --predictor direto` | 00:40 – 00:55 | 6 (árvore e LDA × 3 processos), `--rate-max 200000` | 6 | maior taxa de chegada (1 pacote por pedido) com fila estável |

Mesmo protocolo das rodadas anteriores (processo novo, núcleo 2, 1 thread, ordem sorteada, condição de referência).
Nenhuma célula descartada, `throttled` 0x0 em todas, nenhuma falta de página maior, temperatura de 56 a 69 °C.
**Comparação:** os números do Pipeline vêm de outras sessões (B = 1 de 15/11; os outros lotes e a capacidade de 24/11);
entre sessões o p95 já variou até 1,8%, muito menos que as diferenças aqui.

Definições de vazão, tempo até o alarme no pior caso e capacidade como em
`../lotes-e-capacidade-sem-estresse-2026-11-24/README.md` (decisão 193). 2.035 pacotes/s é o p99 da taxa por segundo na
captura inteira (decisões 92 e 103), não a taxa de um ataque nem um limite de serviço.

## Resultados

1. **Com 1 pacote por chamada, o preditor direto sustenta o p99 da taxa por segundo na captura.** Capacidade medida:
   árvore 16.818 pacotes/s (de 16.818 a 17.298 nos 3 processos), LDA 11.666 — 8,3× e 5,7× de 2.035. O Pipeline, nas
   mesmas condições, sustenta 278 e 239. Tempo até o alarme no pior caso com 1 pacote: 0,54 ms (árvore) e 0,57 ms (LDA).
2. **A chamada fica 69× (árvore) e 52× (LDA) mais barata com 1 pacote:** 51,5 µs contra 3.564 µs, e 79,1 µs contra
   4.132 µs (média). Confirma, por medida, que o custo do Pipeline com 1 pacote era quase todo fixo por chamada.
3. **Na árvore, o ganho some nos lotes grandes.** O preditor direto percorre a árvore linha a linha em Python
   (~4 a 5 µs por linha); o scikit-learn percorre em código compilado (~1,8 µs por linha com 18.925). Razão Pipeline ÷ direto: 69× com
   1 pacote, 25× com 32, 1,2× com 1.024 e **0,33×** com 18.925 (o direto fica 3× mais lento). O LDA direto, todo em
   numpy, é mais rápido em todos os lotes (52× a 3×).
4. **A capacidade fica abaixo de 1 ÷ latência média** em 13% (árvore) e 8% (LDA), contra 1% no Pipeline. O laço que
   gera as chegadas roda no mesmo processo e custa alguns µs por pedido, o que pesa quando a predição custa ~50 µs: a
   capacidade medida é uma estimativa conservadora do preditor sozinho.

## Limitações

- Só árvore de decisão e LDA; para GB e RF seria preciso percorrer dezenas de árvores.
- Mesmo regime das rodadas anteriores: um núcleo, sem carga concorrente, chegadas espaçadas por igual, features já
  extraídas (a extração não foi medida), sem HTTP.
- **Meia-largura do p95 acima de 1%** em 5 das 8 condições (até ±19,5% no LDA com 1.024, em que há 200 chamadas por
  processo). Com 1 pacote: árvore ±0,38%, LDA ±1,16%. A média fica dentro de ±2,5% em todas. Capacidade só com 3
  processos (mediana e amplitude, sem IC).
- O Pipeline continua sendo o artefato treinado e verificado por hash; o preditor direto é derivado dele e só vale
  enquanto a conferência de paridade passar.
