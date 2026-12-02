# Varredura de lote e capacidade em processo, sem estresse (rasp, 2026-11-24)

Duas partes da matriz do ticket 20 (decisões 191 e 192), rodadas no rasp na condição de referência (governor
`performance`, desktop desligado, IRQs de rede no núcleo 0, medição no núcleo 2, 1 thread, processo novo por célula,
ordem sorteada com semente 42). Sem estressor. Tabelas em `tabelas.md` (e em PNG em `figuras/`); dados agregados em
`dados/`; brutos em `outputs/paper_protocol/device/lotes_e_capacidade_sem_estresse/` (não versionado).

```bash
uv run --package edge-bench python -m edge_bench.matrix analyze --out outputs/paper_protocol/device/lotes_e_capacidade_sem_estresse
uv run python analises-pi/lotes-e-capacidade-sem-estresse-2026-11-24/gerar_tabelas_e_figuras.py
```

## O que foi medido

| Parte | Horário | Células | Válidas | O que mede |
|---|---|---|---|---|
| `lotes-sem-carga` | 21:47 – 22:50 | 126 (7 modelos × B ∈ {32; 1.024; 18.925} × 6 processos) | 126 | latência de uma chamada com B pacotes |
| `capacidade-em-processo` | 22:50 – 23:08 | 9 (árvore, GB e LDA × 3 processos) | 9 | maior taxa de chegada (1 pacote por pedido) com fila estável |
| complemento (decisão 196): `capacidade-em-processo` | 26/11, 22:59 – 23:23 | 12 (GaussianNB, QDA, SVM e RF × 3 processos) | 12 | idem, para os outros 4 modelos |
| complemento (decisão 196): `lotes-sem-carga` | 26/11, 23:25 – 27/11, 00:37 | 216 (processos 07 a 30 das 9 condições acima de 1%) | 216 | idem, para fechar a precisão do p95 |

Nenhuma célula descartada, nenhum throttling, nenhuma falta de página maior. Temperatura antes das células: 57 a 77 °C
em 24/11 e 69 a 79 °C no complemento de 26/11 (a rodada final ficou entre 61 e 72 °C). Nas 9 condições do complemento,
R = 30: os processos 01 a 06 são de 24/11 e os 07 a 30 de outra sessão, em 26/11; a ordem sorteada de 24/11 está em
`ordem_2026-11-24.json`. B = 1 vem da rodada final de 15/11 (`../rodada-final-sem-estresse-2026-11-15/`),
outra sessão: entre sessões o p95 já variou de 0,4% a 1,8%.

## Definições (decisão 193)

- **Vazão** = B ÷ latência **média** por chamada, em pacotes/s. Usa a média porque uma fila com chegadas fixas só fica
  estável se o tempo **médio** de serviço couber no intervalo entre chegadas. IC = B ÷ os extremos do IC da média.
- **2.035 pacotes/s** = o p99 da taxa por segundo na captura inteira (660 janelas de 1 s com tráfego; média ~100/s, pico 4.970/s) (decisão 92); faixa de 1.611 a 2.761 em
  cinza nas figuras. Não é a taxa de um ataque nem um limite de serviço. As chegadas da capacidade são simuladas (espaçadas por igual, sobre as features já extraídas), sem rede, broker nem HTTP.
- **Tempo até o alarme no pior caso** = B ÷ 2.035 (encher a janela, quando o primeiro pacote do ataque abre a janela) +
  p95 da chamada. Só existe onde a vazão passa de 2.035; abaixo disso a fila cresce sem limite ("fila cresce").
- **Menor lote que sustenta 2.035 pacotes/s** (estimado, não medido): reta da latência média entre os dois lotes medidos que
  cercam a travessia de 2.035 (custo fixo por chamada + custo por pacote a mais), resolvida para B ÷ latência = 2.035 e
  arredondada para cima. Nesse lote o núcleo fica ~100% ocupado: qualquer folga pede um lote maior.
- **Capacidade** (decisão 191): a maior taxa da varredura com fila estável e todas as menores também estáveis; resolução
  de ~2% pela bisseção.

## Resultados

1. **Um pacote por chamada não sustenta o p99 da taxa por segundo na captura, em nenhum dos 7 modelos.** Capacidade
   medida: árvore 278, LDA 239, GB 234, GaussianNB 169, QDA 166, SVM 149 e random forest 44 pacotes/s, de 0,022 a
   0,137 de 2.035 (de 7 a 46 vezes abaixo, e abaixo também do piso da faixa, 1.611). A previsão feita antes dos dados,
   para árvore, LDA e GB, era de ~240 a 290.
2. **A capacidade bate com 1 ÷ latência média** de B = 1, medida em outra sessão e por outro método: diferença de
   −1,6% a +1,5% nos 7 modelos. Na maioria, os 3 processos deram a mesma capacidade: a variação entre eles ficou abaixo
   da resolução da bisseção (~2%), não é zero.
3. **O custo de uma chamada é quase todo fixo.** Na árvore, 32 pacotes custam 2% a mais que 1 (3.642 contra 3.564 µs):
   a vazão sobe de 281 para 8.787 pacotes/s. O mesmo vale para LDA, GB, GaussianNB e QDA (custo por pacote a mais de
   2,5 a 12 µs contra 3.500 a 6.000 µs fixos).
4. **Menor janela estimada:** 8 a 13 pacotes nos cinco modelos baratos (alarme em 7,5 a 12,4 ms no pior caso), 37 no
   SVM e 49 no random forest. Com B = 32, medido: alarme em 19,5 a 22,0 ms nos cinco; SVM (1.944 pacotes/s) e random
   forest (1.349) ficam abaixo de 2.035, com o IC inteiro abaixo.
5. **O SVM não escala com o lote.** O custo por pacote a mais (~310 µs) domina: a vazão para em ~3.200 pacotes/s
   (1,6× 2.035) com qualquer lote, e o custo relativo à árvore vai de 1,89× (B = 1) a 67× (1.024) e 169× (18.925).
   O random forest fica em 6,4× a 6,9× em todos os lotes.
6. **Ordem por custo:** a árvore é a mais barata em todos os lotes; LDA em segundo em todos. GB passa de 1,20× a 2,58×.

## Limitações e pendências

- **Meia-largura do p95.** Com R = 6, 9 das 21 condições passavam de 1% (até ±4,6%). Com R = 30 nessas 9
  (decisão 196), **5 ficaram dentro de 1%** (árvore, LDA e QDA com 1.024; QDA com 32 e 18.925) e **4 continuam acima**:
  árvore com 18.925 (±3,02%), LDA com 18.925 (±2,28%), GaussianNB com 18.925 (±1,67%) e SVM com 1.024 (±5,55%, que
  **piorou** em relação aos ±3,45% com R = 6). Com 20 chamadas por processo (B = 18.925), o p95 é quase a 2ª maior
  duração e o bloco de 29 chamadas é maior que a série. No SVM com 1.024, a piora indica que os processos de 26/11 e
  os de 24/11 diferem (variação entre sessões, que a reamostragem de processos passa a capturar). A média fica dentro
  de ±0,9% nas 21 condições; as conclusões acima usam a média (vazão) ou ficam longe da fronteira (tempo até o
  alarme).
- Um núcleo, sem carga concorrente, chegadas fixas (rajadas reais são piores), sem HTTP, sem o custo de extrair as
  features (ticket 22). A capacidade dos 4 modelos do complemento é de outra sessão (26/11).
- O menor lote é interpolado, não medido; com B = 1 de outra sessão nos cinco modelos baratos.
- Tempo até o veredito com pacotes chegando a 2.035/s; não mede a qualidade do alarme por janela nem por
  fluxo (análise no PC, post hoc).
