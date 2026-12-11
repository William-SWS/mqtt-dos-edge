# Estresse com carga concorrente nos núcleos 0 e 3 (rasp, 2026-12-02)

Os 7 modelos (seletor LowVariance, Pipeline do scikit-learn, 1 pacote por chamada, latência em processo) medidos no
núcleo 2 enquanto outros programas rodam nos núcleos 0 e 3; o núcleo 1 fica livre. Cada nível é comparado com o
**sem carga** da mesma sessão. 6 processos novos por condição, 10.000 chamadas por processo, ordem sorteada, espera de
resfriamento antes de cada célula (decisões 198 a 201). **Análise adicional, leitura post hoc**: o teste de
manipulação foi relatado e não usado como trava (decisão 201), e a entrada do estresse no artigo ainda não foi
decidida (decisão 197). Sessão de 02/12, das 00:05 às 22:07, 294 células, nenhuma descartada.

- Resumo de todos os níveis: `tabelas.md` e `figuras/tabela-resumo-dos-niveis.png`;
  `figuras/degradacao-do-p95-por-nivel.png` (degradação do p95 com IC95%, modelo a modelo).
- Detalhe por modelo: uma subpasta por nível, com `tabelas.md` e `figuras/` (tabelas em PNG, temperatura no começo
  e no fim de cada célula ao longo da sessão, degradação do p95 por modelo).
- Figuras no estilo da bateria de referência (`../estresse-nucleos-0-e-3-2026-12-02/gerar_figuras_no_estilo_da_bateria_de_referencia.py`, gera as duas baterias):
  em cada subpasta, `latencia-p50-p95-p99-com-ic.png` (referência × condição), `temperatura-no-inicio-e-no-fim-de-cada-celula.png`
  e `p95-por-rodada-e-temperatura-no-inicio.png`; na raiz, `figuras/autocorrelacao-lag-1.png`. Sem a figura de custo fixo e por
  registro (a + b·B): o estresse só mediu 1 pacote por chamada.
- Dados: `dados/` (por condição, por processo, por célula e deriva térmica). Brutos em
  `outputs/paper_protocol/device/matriz_de_estresse_com_resfriamento/` (não versionado).

```bash
uv run --package edge-bench python -m edge_bench.matrix analyze --out outputs/paper_protocol/device/matriz_de_estresse_com_resfriamento
uv run python analises-pi/estresse-nucleos-0-e-3-2026-12-02/gerar_tabelas_e_figuras.py
```

## Níveis (o nome da subpasta diz o que foi estressado)

| Subpasta | Nos núcleos 0 e 3 |
|---|---|
| `cpu-2-nucleos-50pct` | `stress-ng` em 2 núcleos a 50% |
| `cpu-2-nucleos-100pct` | `stress-ng` em 2 núcleos a 100% |
| `cpu-2-nucleos-100pct-e-mqtt-130-msg-por-s` | o anterior + broker mosquitto local recebendo 130 publicações/s (64 bytes, QoS 0) |
| `cpu-2-nucleos-100pct-e-mqtt-2000-msg-por-s` | idem com 2.000 publicações/s |
| `cpu-2-nucleos-100pct-e-1536-mib-de-ram-ocupados` | CPU a 100% + 1.536 MiB de RAM alocados e parados |
| `cpu-2-nucleos-100pct-ram-banda-de-memoria-e-cartao-sd` | o anterior + leitura e escrita contínuas na memória (`--stream`) e no cartão SD (`--hdd`) |

## Resultados

- **CPU nos outros núcleos custa pouco:** média +2% a +9%, p95 +10% a +17%. O canário de CPU fica em ~1,00 em todos os
  níveis, ou seja, o núcleo 2 não perde CPU.
- **RAM ocupada e parada não custa nada** além da CPU a 100%.
- **MQTT a 2.000 msg/s:** média +17% a +21%, p95 +25% a +33%; o canário de memória sobe a 1,16.
- **Pior caso (banda de memória e cartão):** média 2,3× a 2,8×, p95 4,9× a 5,1× (random forest 6,7×, p95 de 154,5 ms;
  árvore 18,2 ms); canário de memória 1,6× a 2,2×.
- O que degrada a latência é a **disputa pelo subsistema de memória** (cache e barramento), que acompanha o canário
  de memória, e não a falta de CPU.
- A árvore é a mais barata em todos os níveis; o random forest é o mais sensível no pior caso.
- Nenhuma falta de página maior; CPU obtida pelo processo medido de 99,8% a 100%.

## Limitações

- **Sem medidor por segundo** nesta bateria (ele só foi ligado nos perfis, decisão 202): temperatura, frequência e
  `get_throttled` foram lidos só **no começo e no fim** de cada célula, e a memória por processo não foi medida.
- A frequência lida (`scaling_cur_freq`) ficou em 1.800 MHz no começo e no fim de todas as células, mas esse valor é o
  que o kernel pede; a redução feita pelo firmware não aparece nele.
- **Limite térmico:** no fim das células, a temperatura foi de 72,1 a 84,7 °C. Passou de 80 °C em 86 das 252 células com
  carga (37 de 42 no pior caso), e o firmware relatou o **limite térmico ativo** (bit 3 do `get_throttled`) no fim de
  43 delas (22 no pior caso), sempre acima de 80,8 °C. Isso aparece em todos os níveis a partir de CPU a 100%. Não
  dá para afirmar que esses níveis rodaram sem redução de frequência; a degradação deles pode incluir um efeito térmico.
  Os bits "já ocorreu" (16 a 19) estavam presos desde antes da sessão e não informam nada.
- Interferência de núcleos vizinhos num mesmo rasp: não mede a carga de rede que chega de fora nem outros aparelhos.
