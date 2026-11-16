# Validação do método de medição no rasp (2026-11-15)

Esta pasta guarda os resultados da bateria que **testa a régua, não os modelos**. Antes de medir latência e memória de
todos os modelos sob estresse, ela confere se o jeito de medir é confiável: se o processo ser novo ou reaproveitado
muda o número, se o medidor de memória atrapalha a latência, se o pico de memória lido é o pico real, se dá para zerar
o contador de pico, se o número de threads do SVM importa e quantas repetições são necessárias para o intervalo de
confiança ficar estreito. Nenhum número daqui é o resultado de latência ou memória do artigo.

## Como ler os nomes

Cada experimento tem **um nome só**, por extenso, no código, nos arquivos brutos, nos subcomandos e aqui. Os nomes
antigos (V1 a V5, `v5__B1024__T4__r1`) aparecem só na última coluna, para quem ler as decisões 182 a 184 ou o
`SCRIPTS_PI.md` de antes do renomeio.

| Nome (e prefixo dos arquivos brutos) | O que é | Subcomando | Nome antigo |
|---|---|---|---|
| **Mesmo processo × processo novo** (`mesmo_vs_novo_processo__`) | a latência muda se as medições repetidas rodam no mesmo processo ou em processos novos? | `mesmo-vs-novo-processo` | V1, `v1__` |
| **Custo do medidor de memória** (`custo_do_medidor__`) | ligar o medidor de memória (amostrador) altera a latência medida? | `custo-do-medidor` | V2, `v2__` |
| **Pico amostrado × contador do sistema** (`pico_amostrado_vs_contador__`) | o máximo de memória visto pelo amostrador é o pico real registrado pelo sistema? | `pico-amostrado-vs-contador` | V3, `v3__` |
| **Zerar o contador de pico** (`zerar_contador_de_pico`) | dá para zerar o contador de pico de memória entre medições? | `zerar-contador-de-pico` | V4, `v4` |
| **SVM com 1 × 4 threads** (`svm_1_vs_4_threads__`) | o SVM muda de latência com 4 threads em vez de 1? | `svm-1-vs-4-threads` | V5, `v5__` |
| **Repetições necessárias para o IC** (`repeticoes_para_ic__`) | quantos processos são precisos para o intervalo de confiança do p95 ficar estreito? | `repeticoes-para-ic` | calibração, `cal__`, `calibrate` |

Nos arquivos brutos, o rótulo de cada célula diz o que ela é: `svm_1_vs_4_threads__lote1024__threads4__rep1` é o SVM
com 1.024 linhas por chamada, 4 threads, repetição 1 (cada repetição é um processo novo); `custo_do_medidor__bloco03__com_medidor`
é o bloco 3 com o medidor ligado; `repeticoes_para_ic__LowVariance-DecisionTree__processo05` é o 5º processo da árvore.
"IC" é intervalo de confiança.

## Condições comuns a todos os experimentos

- **Máquina:** o rasp (Raspberry Pi 4), kernel 6.18.60+rpt-rpi-v8, na condição de referência: desktop (lightdm)
  desligado, governor `performance` nos quatro núcleos, interrupções de rede no núcleo 0.
- **Cada célula é um processo novo,** dentro de um escopo do systemd com contabilidade de memória, preso a um núcleo
  (`taskset`): o programa que mede no **núcleo 2**, o medidor de memória no **núcleo 1**, **1 thread**. A exceção é o
  SVM com 1 × 4 threads, que usa os núcleos 0 a 3.
- **Os modelos medidos** são a árvore (`LowVariance__DecisionTree`), a RandomForest (`LowVariance__RandomForest`) e o
  SVM (`LowVariance__SVM`), do bundle `outputs/paper_protocol/pi/configs`.
- **Ordem sorteada** com semente 42 (`ordem.json` na pasta bruta). Uma célula é descartada se o `throttled` mudar ou
  tiver algum dos 4 bits baixos ligados.
- **Resultado do dia:** 88 células válidas, **nenhuma descartada**, `throttled` sempre `0x0`. A soma dos tempos das
  células é de 106,1 minutos.
- **Temperatura:** de 54,0 a 77,4 °C. Os experimentos principais rodaram com a placa a 70–77 °C. A regra antiga
  (temperatura inicial ≥ 55 °C invalida a célula) foi relaxada para esta bateria, por decisão da autora. O limite de
  *throttling* é 80 °C e não foi atingido.
- **Medidor de memória (amostrador):** lê o consumo do escopo a cada **1 segundo** (intervalo padrão).

## Os experimentos, um a um

### 1. Mesmo processo × processo novo

- **Pergunta:** repetir a medição dentro de um processo que já está aquecido dá o mesmo p95 que usar um processo novo
  a cada vez? Se desse diferente, o protocolo teria de exigir processo novo.
- **Como:** para cada modelo (árvore e RandomForest), 2 rodadas. Em cada rodada, 1 processo "mesmo" com 5 laços de
  2.000 chamadas (cada laço dá um p95) e 5 processos "novo" com 1 laço de 2.000 chamadas cada. 200 chamadas de
  aquecimento, 1 linha por chamada, ordem sorteada. Compara a mediana dos p95 de 10 unidades contra 10 unidades.
- **Resultado** (`figuras/1-mesmo-processo-vs-processo-novo.png`): diferença de **+0,21%** na árvore (3.679,9 contra
  3.672,1 µs) e **+0,05%** na RandomForest (23.087,0 contra 23.074,5 µs). Limite de ±5%. A diferença não foi detectada,
  e o protocolo já usa processo novo, então nada muda.
- **Limitações:**
  - **O teste é fraco no grupo "mesmo processo".** As 10 unidades dele vêm de só **2 processos** (5 laços cada), e os
    laços de um mesmo processo ficam muito juntos. Na RandomForest, o processo da rodada 1 deu 22,68 a 22,77 ms nos 5
    laços e o da rodada 2 deu 23,40 a 23,47 ms, uma diferença de cerca de 3,3% entre processos. Isso mostra que a
    variação **entre processos** é a que importa, e é ela que a calibração (experimento 6) mede.
  - "Não detectado" não é "equivalente provado": não há intervalo de confiança da diferença, só a comparação das medianas.
  - Só 2 modelos e só 1 linha por chamada.

### 2. Custo do medidor de memória sobre a latência

- **Pergunta:** o medidor que lê a memória a cada 1 s, rodando ao lado, atrasa as predições? Se atrasasse, a medição
  de latência e a de memória teriam de ser feitas em baterias separadas.
- **Como:** árvore, 1 linha por chamada, 10.000 chamadas por processo. 10 blocos; cada bloco tem 2 processos (com e sem o
  medidor), em ordem sorteada dentro do bloco. Mede a diferença pareada do p95 (com − sem). O limite é o maior entre
  2% do p95 e 5 µs, que aqui dá 73,19 µs. O veredito "fundir" exige que o limite superior do IC 95% da diferença
  (bootstrap da mediana das 10 diferenças) fique abaixo desse limite.
- **Resultado** (`figuras/2-custo-do-medidor-de-memoria.png`): o p95 sobe **+43,47 µs** (IC 95%: +17,09 a +56,93), cerca
  de 1,2% do p95 sem medidor (3.659,5 µs). Está dentro do limite, então: **fundir** (latência e memória na mesma
  bateria). O efeito existe (o IC fica acima de zero), mas é pequeno.
- **Limitações:**
  - **A cauda sobe mais:** o p99 sobe **+848,3 µs** com o medidor (o p50 sobe +13,3 µs). O critério olha só o p95. Se o
    artigo reportar p99, vale registrar isso.
  - Só a árvore (1 linha por chamada), só o intervalo de 1 s, e o medidor ficou em outro núcleo que o do programa
    medido. Medidor mais rápido ou no mesmo núcleo não foi testado.

### 3. Pico de memória: máximo amostrado × contador do sistema

- **Pergunta:** o maior valor que o medidor (a cada 1 s) viu é o pico verdadeiro? O sistema tem um contador de pico
  (`memory.peak`) que não perde nada; se a amostragem perder picos, só o contador vale.
- **Como:** RandomForest, 1 linha por chamada, uma rajada de 10.000 chamadas (cerca de 237 s) em cada um de 3
  processos, com o medidor ligado. O contador é zerado antes da rajada, e o pico dele é comparado com o maior valor
  amostrado na janela. Limite: 5%.
- **Resultado** (`figuras/3-pico-amostrado-vs-contador.png`): diferença de **0,00%, 0,28% e 0,00%** nos 3 processos
  (228 a 229 amostras por processo). Veredito: **a amostra vale**.
- **Limitações:**
  - **O teste quase não foi posto à prova.** Na janela, o pico subiu no máximo **0,25 MiB** (por exemplo, de 90,188 para
    90,438 MiB no processo 1): a memória da RandomForest quase não muda durante as predições. Os dois números
    concordam porque a memória é estável, não porque a amostragem pegaria um pico curto. O resultado vale para
    memória estável, não para picos transitórios.
  - Só a RandomForest, só 3 processos, só amostragem de 1 s.

### 4. Zerar o contador de pico de memória

- **Pergunta:** dá para zerar o contador de pico entre duas medições, no mesmo escopo, e ele voltar a contar certo? Se
  não desse, cada medição precisaria de um escopo novo.
- **Como:** 1 processo que mede a memória base, aloca 100 MiB, lê o pico, libera, zera o contador **pelo mesmo
  descritor de arquivo**, lê de novo, aloca 30 MiB e lê o pico; por fim lê o pico por um descritor novo. Há 5 conferências
  automáticas (contou a alocação, o reset zerou, o pico caiu, contou de novo, o descritor novo não ficou sombreado).
- **Resultado** (`figuras/4-zerar-contador-de-pico.png`): **todas as 5 passam.** Base 76,9 MiB, pico 177,2 MiB
  depois de alocar 100 MiB, pico 77,3 MiB logo depois de zerar, 106,9 MiB depois de alocar mais 30 MiB. Um descritor
  novo continua vendo 177,2 MiB, por isso o reset **tem de ser feito pelo mesmo descritor**.
- **Limitações:** uma única célula, um único kernel (6.18.60), alocações grandes de uma vez. Não testa zerar muitas
  vezes seguidas, nem com várias threads alocando.

### 5. SVM com 1 × 4 threads

- **Pergunta:** o SVM, que usa bibliotecas de álgebra (BLAS e OpenMP), fica mais rápido ou mais lento com 4 threads? Se
  mudasse, o número de threads teria de entrar na matriz de estresse; se não, fixar em 1 thread é justo.
- **Como:** SVM, 1 e 4 threads, nos lotes de 1 linha (2.000 chamadas, 200 de aquecimento) e de 1.024 linhas (200
  chamadas, 10 de aquecimento), 5 processos por combinação (20 células), ordem sorteada, núcleos 0 a 3. A decisão
  compara a mediana dos p50. Conferi na saída de cada célula que o ajuste de threads realmente chegou ao BLAS e ao
  OpenMP (4 threads nas de `T4`).
- **Resultado** (`figuras/5-svm-1-vs-4-threads.png`): **+0,47%** com 1 linha por chamada (6,695 contra 6,727 ms) e
  **+1,08%** com 1.024 linhas (320,325 contra 323,779 ms). Limite de ±5%. O SVM **fica fora** do subexperimento de
  threads. O p95 também não mudou (+0,49% e +1,15%).
- **Limitações:**
  - Só o SVM e só 5 processos por combinação. Com 1.024 linhas, o espalhamento entre processos (319,0 a 324,4 ms,
    cerca de 1,7%) é do tamanho da diferença medida.
  - Não medi por que 4 threads não ajudam; uma hipótese (não testada aqui) é que o SVM do scikit-learn roda em uma
    thread só. O núcleo 0, usado nas 4 threads, também recebe as interrupções de rede.

### 6. Repetições necessárias para o intervalo de confiança

- **Pergunta:** quantos processos (R) precisamos repetir para o IC 95% do p95 ter meia-largura de no máximo **1,0%**
  do p95?
- **Como:** 10 processos novos de 10.000 chamadas (1 linha por chamada, sem medidor) para a árvore e 10 para a
  RandomForest. Bootstrap em dois níveis (processos e blocos de chamadas consecutivas, para respeitar a
  autocorrelação), 2.000 reamostragens, semente 42. O tamanho do bloco vem da autocorrelação: **29** na árvore (a
  autocorrelação só cai abaixo de 0,02 no atraso 29) e **10** na RandomForest (o mínimo). Para R menor que 10, sorteia
  subconjuntos dos 10 processos (até 100 por R) e usa a **média** das meias-larguras; o R mínimo é o menor cuja média
  fica abaixo de 1,0%.
- **Resultado** (`figuras/6-repeticoes-necessarias-para-o-ic.png`; a figura `7-p95-por-processo.png` mostra o p95 de cada
  um dos 10 processos de cada modelo: mediana de 3,65 ms na árvore e 23,01 ms na RandomForest):
  - **Árvore:** R mínimo **5**, bloco 29. Com R = 5, a média é 0,998% (por pouco) e o pior subconjunto chega a 1,32%.
    Com R = 6 a média é 0,87% e o pior 1,06%; com R = 8, 0,70% e 0,78%.
  - **RandomForest:** R mínimo **3**, bloco 10. Com R = 3, a média é 0,989% (também por pouco) e o pior subconjunto
    chega a 1,77%. Com R = 4, 0,67% e 0,97%.
  - Pela regra de que vale o maior R e o maior bloco, o plano fica **R = 5 e bloco 29**, salvo decisão em contrário.
- **Limitações:**
  - **Os dois R mínimos passam com margem estreita** (média a 0,002 ponto e a 0,011 ponto do limite), e o pior caso
    passa do limite. Um R maior dá folga.
  - Para R perto de 10, os subconjuntos reaproveitam os mesmos 10 processos (R = 10 tem um só), então essas
    estimativas não são independentes. A grade começa em R = 3, e por isso não se sabe se menos de 3 serviria.
  - Vale só para o regime isolado, 1 linha por chamada, sem estresse; o R é conferido de novo no ticket seguinte.

## O que esta bateria não cobre

- **Nenhum estresse:** tudo foi no regime isolado, sem carga de CPU, memória ou rede.
- **Só em processo:** nada via HTTP.
- **Poucos modelos por experimento:** árvore, RandomForest e SVM, não os 11 da bateria de referência.
- **Um rasp, um dia, uma temperatura alta** (70 a 77 °C na maior parte).
- **Sem comparação de custo de CPU** do medidor, só da latência.

## Arquivos

| Item | O que é |
|---|---|
| `figuras/1-…` a `figuras/7-…` | uma figura por experimento (PNG, 300 dpi, texto em inglês, valores exatos escritos) e a 7 com o p95 por processo |
| `tabelas.md` | as mesmas informações em tabelas (pt-BR), incluindo as decisões |
| `dados/*.csv` | os números agregados de cada experimento, versionados |
| `gerar_dados.py` | lê as células brutas e grava `dados/` |
| `gerar_figuras.py` | lê `dados/` e grava `figuras/` e `tabelas.md` |
| `outputs/paper_protocol/device/validation/` | **dados brutos** (368 arquivos, git-ignorado): por célula `.cell.json`, `.result.json`, `.npy` e `.log`; mais `decisions.csv`, `resumo.json`, `ordem.json` e `plataforma.json` |

Reprodução: `uv run python analises-pi/validacao-do-metodo-de-medicao-2026-11-15/gerar_dados.py` e depois
`gerar_figuras.py`. Os comandos que rodaram no rasp estão na entrada 11 de
`../bateria-ref-2026-11-12/SCRIPTS_PI.md`.
