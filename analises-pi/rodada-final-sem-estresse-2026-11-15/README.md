# Rodada final sem estresse no rasp (2026-11-15 e 16)

Esta pasta guarda os números de **latência e memória** de cada modelo no rasp (Raspberry Pi 4), medidos com o método
validado em `../validacao-do-metodo-de-medicao-2026-11-15/`, **só no regime isolado**: sem estresse, sem MQTT e sem rede
real. São os números que vão para o Pareto (qualidade × latência × memória) do ticket 21. Até lá, são exploratórios.

## O que foi medido

| Medição | Pergunta | Como |
|---|---|---|
| **Latência em processo** | quanto tempo o modelo leva para classificar um pacote? | o programa chama o modelo direto (`predict` de 1 linha), sem servidor; núcleo 2; **sem** o medidor de memória ao lado |
| **Latência via HTTP em loopback** | quanto tempo leva um pedido à API de inferência, do envio até a resposta? | um cliente no próprio rasp (núcleo 3) manda `POST /predict` binário de 1 linha ao servidor (núcleo 2), um pedido por vez numa conexão persistente; um servidor novo por processo; as predições recebidas são conferidas contra as do treino. "Loopback" é o endereço local: o pedido não sai da máquina, então a latência da rede real fica fora |
| **Memória** | quanta memória o modelo acrescenta ao processo? | PSS, USS e o pico do contador do kernel (`memory.peak`, zerado depois do aquecimento) de cada modelo e do **modelo nulo** (o mesmo imputador e um classificador que responde sempre a mesma classe); o medidor de memória amostra ao lado só como conferência |

**Modelos:** as 7 configurações com seletor LowVariance (DecisionTree, LDA, GradientBoosting, GaussianNB, QDA, SVM,
RandomForest), do bundle conferido por hash (`outputs/paper_protocol/pi/bundle/configs/`).

## Condições

- Condição de referência (`platform_setup.sh apply`): desktop desligado, governor `performance`, interrupções de rede
  no núcleo 0. Kernel 6.18.60.
- Cada medição é um **processo novo**, num escopo do systemd, preso a um núcleo, com **1 thread**. Ordem das células
  sorteada (semente 42; `ordem.json` em cada parte).
- **Latência:** 200 chamadas de aquecimento e **10.000 medidas** por processo, **6 processos** por modelo. A
  RandomForest em processo tem **10 processos** (decisão 189, explicada abaixo).
- **Memória:** 200 de aquecimento e 2.000 chamadas por processo, 6 processos por modelo e 6 do modelo nulo.
- **Quando:** de 2026-11-15 às 23:04 a 2026-11-16 às 01:42 (as três partes), mais a coleta extra da RandomForest em
  2026-11-16. **136 células válidas, nenhuma descartada, `throttled` sempre `0x0`.** Temperatura de 55,5 a 73,5 °C nas
  latências (antes e depois de cada processo) e de 71,1 a 74,0 °C na memória (registrada; não invalida, decisão 184;
  detalhes em "Condições: temperatura e pico de memória").

## Como ler os números

- **p95:** o tempo em que 95% dos pacotes ficam abaixo. É o número principal: mostra os pacotes lentos sem se deixar
  levar por um caso raro. p50 é a mediana (o pacote típico); p99, o 1% mais lento.
- **IC95% (intervalo de confiança):** a faixa onde o p95 verdadeiro provavelmente está. **Meia-largura:** metade da
  faixa, em % do p95 (±0,5% = o número está certo com folga de meio por cento). O limite fixado antes de medir foi
  **1,0%** (decisões 182 e 184).
- **Como o IC foi calculado:** bootstrap em dois níveis. O computador refaz a medição milhares de vezes "no papel",
  sorteando de novo os processos e, dentro de cada um, **blocos de 29 chamadas seguidas** (chamadas vizinhas se
  parecem; sortear chamadas soltas faria o IC parecer mais estreito do que é). No p95, o intervalo final é a **união**
  desse bootstrap com o IC-t dos p95 de cada processo, que pesa a diferença entre processos.
- **ΔPSS:** PSS do modelo menos a mediana do PSS do modelo nulo. Tira do número o Python, o numpy e o scikit-learn, que
  todos carregam igual, e sobra o que o modelo acrescenta. **Pico:** o maior uso de memória do processo inteiro
  durante as predições.

## Resultados

Figura: `figuras/1-tabela-de-resultados.png`. Tabelas completas (com p50, p99 e média): `tabelas.md`.

| Modelo | p95 em processo (µs) | p95 via HTTP em loopback (µs) | Acréscimo do serviço HTTP | ΔPSS (MiB) | Pico (MiB) |
|---|---|---|---|---|---|
| DecisionTree | 3.674 [3.645; 3.695] ±0,69% | 7.163 [7.135; 7.184] ±0,35% | +3.489 µs | 0,95 | 80,67 |
| LDA | 4.252 [4.215; 4.281] ±0,77% | 7.753 [7.705; 7.811] ±0,69% | +3.501 µs | −0,05 | 80,32 |
| GradientBoosting | 4.371 [4.347; 4.390] ±0,49% | 7.773 [7.754; 7.797] ±0,28% | +3.402 µs | 4,54 | 83,72 |
| GaussianNB | 6.021 [5.991; 6.044] ±0,44% | 9.477 [9.426; 9.525] ±0,52% | +3.456 µs | 0,14 | 80,47 |
| QDA | 6.087 [6.031; 6.125] ±0,77% | 9.560 [9.529; 9.594] ±0,34% | +3.472 µs | 0,12 | 80,42 |
| SVM | 6.855 [6.801; 6.888] ±0,63% | 10.222 [10.215; 10.229] ±0,06% | +3.367 µs | 0,46 | 80,72 |
| RandomForest | 23.363 [23.023; 23.453] ±0,92% (R = 10) | 26.749 [26.679; 26.797] ±0,22% | +3.386 µs | 11,12 | 90,23 |

### O que os números dizem

1. **Todas as 14 meias-larguras do p95 cabem em 1,0%** (de 0,06% a 0,92%). A precisão pedida foi alcançada nos dois
   jeitos de medir.
2. **O serviço HTTP acrescenta um custo quase fixo de 3,37 a 3,50 ms por pedido**, igual para todos os modelos: é o
   trabalho da API (receber, montar a matriz, responder), não do modelo. Por isso a ordem dos modelos é a mesma nas
   duas medições.
3. **Ordem em processo:** árvore < LDA < GradientBoosting < GaussianNB ≈ QDA < SVM ≪ RandomForest (6,4 vezes a árvore).
   Os vizinhos mais próximos, LDA e GradientBoosting (2,8% de diferença), têm ICs que **não se tocam** em processo. Via
   HTTP eles quase empatam (7.753 contra 7.773 µs) e os ICs se sobrepõem: o custo fixo do serviço dilui a diferença.
   GaussianNB e QDA (1,1% de diferença em processo) também têm ICs que se sobrepõem.
4. **Memória estável e baixa:** a diferença entre processos do mesmo modelo é de 0,02 a 0,06 MiB, então a memória não
   precisa de IC. RandomForest (11,1 MiB) e GradientBoosting (4,5 MiB) são os únicos que acrescentam mais de 1 MiB.
   LDA, QDA e GaussianNB ficam no nível do modelo nulo: o −0,05 MiB do LDA é ruído do tamanho da variação entre
   processos, não "menos que nada".
5. **O medidor confere com o contador do kernel:** a maior lacuna entre o pico do contador e o máximo amostrado foi
   0,31%.
6. **O ±0,06% do SVM via HTTP foi conferido e é real:** os p95 dos 6 processos ficaram entre 10.217,5 e 10.228,1 µs
   (11 µs de diferença) e a distribuição não tem degraus.

### A RandomForest em processo (decisão 189)

Com 6 processos, a meia-largura dela deu **1,14%**, acima do limite: um processo saiu uns 2% mais lento (p95 de
23.510 µs contra 22.975 a 23.206 nos outros). A regra fixada antes mandava uma decisão nova; a autora escolheu medir
mais 4 processos (R = 10) só dela. Um dos novos (processo 08, 23.548 µs) também ficou acima do grupo: a RandomForest tem
de vez em quando um processo ~2% mais lento, o que é variação natural entre processos. Com 10, a meia-largura foi
**0,92%**. **A decisão de coletar mais veio depois de ver o dado** (como a regra previa); o artigo diz que só ela tem
R = 10.

## Condições: temperatura e pico de memória

Figura: `figuras/2-temperatura-e-pico-de-memoria.png`. Tabela por parte e modelo: `condicoes.md`.

**O que foi medido.** Nas latências, só a temperatura **antes e depois** de cada processo: elas rodaram sem o medidor
ao lado (decisão 188), então não há amostras durante as chamadas nem pico de memória. Na memória, além do antes e
depois, o medidor amostrou a temperatura **a cada segundo durante as chamadas** (6 a 46 amostras por processo), e o
pico vem do contador do kernel.

1. **A placa ficou quente e estável:** de 71,1 a 74,0 °C em toda a parte de memória e de 70,6 a 73,5 °C no HTTP.
   `throttled` ficou `0x0` em todos os processos: a frequência nunca caiu.
2. **A latência em processo teve os inícios mais frios:** 55,5 °C no processo 07 da RandomForest (o primeiro da
   coleta extra de 2026-11-16, com a placa ainda fria) e 59,9 °C no processo 03 do QDA. Sem a coleta extra, o mínimo
   é 59,9 °C.
3. **A subida durante um processo é pequena:** mediana de −1,0 a +1,5 °C por modelo e parte; a maior foi +6,3 °C,
   justamente no processo 07 da RandomForest (236 s de duração, partindo frio). Subidas negativas mostram que o sensor
   anda em passos de ~0,5 °C e que a placa oscila sozinha.
4. **A temperatura não mede o custo do modelo:** ela depende da ordem sorteada e da duração do processo, por isso não
   entra no Pareto.
5. **Pico de memória do processo (mediana de 6):** de 80,32 MiB (LDA) a 90,23 MiB (RandomForest); o modelo nulo tem
   80,45 MiB. O Δpico contra o nulo vai de −0,13 MiB (LDA) a +9,78 MiB (RandomForest), com +3,27 MiB no
   GradientBoosting; os outros ficam abaixo de 0,3 MiB. A diferença entre processos do mesmo modelo é de 0,09 a 0,20
   MiB.

**Legenda (pt):** (a) Temperatura da placa do rasp em cada parte da rodada, do mínimo ao máximo entre todos os
processos de cada modelo: antes e depois de cada processo nas latências; antes, depois e durante as chamadas
(amostrada a cada segundo) na memória. (b) Pico de memória do processo pelo contador do kernel, zerado depois do
aquecimento: mediana de 6 processos (barra), mínimo e máximo (traço) e o Δ contra a mediana do modelo nulo.

**Caption (en):** (a) Raspberry Pi board temperature in each part of the run, min to max over all processes of each
model: before and after each process for the latency parts; before, after and during the calls (sampled every second)
for the memory part. (b) Peak memory of the process from the kernel counter, reset after warm-up: median of 6
processes (bar), min and max (tick) and Δ against the median of the null model.

## Limitações

- **Só o regime isolado.** Sob estresse (CPU, memória e rede disputadas; ticket 20) a latência e a variação entre
  processos tendem a crescer; nada aqui vale para lá.
- **Um rasp, uma noite, placa quente** (55,5 a 74,0 °C), sem ventoinha.
- **Só 1 linha por chamada** e só os 7 modelos LowVariance; os 4 com seletor MutualInformation ficaram fora.
- **O bloco de 29 foi calibrado em processo**, na árvore; no HTTP ele foi reusado sem calibração própria.
- **A latência via HTTP é em loopback:** não inclui a rede real do gateway. O cliente roda no próprio rasp (núcleo 3),
  e o custo dele está dentro do número.
- **p99 é bem menos preciso que o p95** (meia-largura de 1,5% a 4,7%; ver `tabelas.md`). O critério de precisão foi
  fixado só para o p95.

## Arquivos

| Item | O que é |
|---|---|
| `figuras/1-tabela-de-resultados.png` | a tabela de resultados (texto em inglês, 300 dpi, paleta Okabe-Ito) |
| `tabelas.md` | as mesmas informações em pt-BR, mais p50, p99 e média |
| `dados/resultados_por_modelo.csv` | uma linha por modelo, juntando as três medições |
| `dados/<medição>_por_configuracao.csv` | estimativas, IC95% e meias-larguras (latência) ou medianas e amplitudes (memória) |
| `dados/<medição>_por_processo.csv` | uma linha por processo: percentis, temperatura, `throttled`, segundos; ou PSS, pico e lacuna |
| `gerar_tabelas.py` | lê a análise da pasta bruta e grava `dados/`, `tabelas.md` e a figura |
| `figuras/2-temperatura-e-pico-de-memoria.png` | temperatura por parte e modelo e pico de memória (texto em inglês, 300 dpi, Okabe-Ito) |
| `condicoes.md` | temperatura antes, depois e durante (memória) e pico, por parte e modelo, em pt-BR |
| `dados/condicoes_por_processo.csv`, `dados/condicoes_por_modelo.csv` | as mesmas condições, por processo e resumidas |
| `gerar_condicoes.py` | lê os dados brutos e `dados/memoria_por_processo.csv` e grava as condições e a figura 2 |
| `outputs/paper_protocol/device/rodada_final_sem_estresse/` | **dados brutos** (git-ignorado): por célula `.cell.json`, `.result.json`, `.log` e, nas latências, `.npy` com as 10.000 durações em ns; na memória, `.resources.ndjson`; mais `ordem.json`, `plataforma.json`, `host.txt` e `resumo.json` |

Reprodução, no PC:

```bash
uv run --package edge-bench python -m edge_bench.isolated_round analyze --out outputs/paper_protocol/device/rodada_final_sem_estresse
uv run python analises-pi/rodada-final-sem-estresse-2026-11-15/gerar_tabelas.py
```

Os comandos que rodaram no rasp estão na entrada 12 de `../bateria-ref-2026-11-12/SCRIPTS_PI.md`.

## RandomForest: 6 contra 10 processos (decisão 189)

`comparar_randomforest_seis_e_dez_processos.py` refaz o IC do p95 em processo da RandomForest com os 6 processos do plano
e com os 10 usados na rodada, pelo mesmo bootstrap. R = 6: 23.307,6 µs [22.912,7; 23.442,1], ±1,14%. R = 10:
23.363,1 µs [23.023,1; 23.453,0], ±0,92% (reproduz a decisão 189). Os 4 processos extras moveram o p95 em +0,24%,
dentro dos dois IC. Tabela em `randomforest_seis_contra_dez_processos.md` e em
`figuras/tabela-randomforest-seis-contra-dez-processos.png`; dados em `dados/randomforest_seis_contra_dez_processos.csv`.
