# Glossário

Linguagem do domínio do projeto. Sem detalhes de implementação.

**Registro (record)**: uma linha do dataset, um pacote MQTT capturado, com rótulo `normal` ou `DoS`.

**Feature candidata**: atributo disponível antes da seleção. São 22: 20 colunas limpas do Wireshark mais
`publish_gap` e `connect_gap`.

**Gap de publish / gap de connect**: tempo desde a mensagem anterior do mesmo tipo (PUBLISH ou CONNECT)
no fluxo completo de tráfego, em ordem temporal. É 0 para a primeira ocorrência. Não depende do rótulo.

**Seletor**: estratégia que escolhe um subconjunto de features candidatas usando apenas o treino.
Os seis são LowVariance, ANOVA, MutualInformation, Lasso, LinearSVC e ExtraTrees.

**Conjunto de features**: lista de features escolhida por um seletor.

**Modelo**: um dos sete classificadores comparados: LDA, QDA, GaussianNB, DecisionTree, RandomForest,
GradientBoosting e SVM.

**Configuração (seletor–modelo)**: um par seletor × modelo. São 42 no resultado principal.

**Baseline**: avaliação dos sete modelos com hiperparâmetros default sobre as 22 features candidatas,
sem seleção. Serve de referência.

**Pipeline de inferência**: o objeto único que recebe features brutas e devolve predição e
probabilidades, incorporando imputação, escalonamento e calibração quando o modelo precisa.

**Features brutas**: valores como saem da limpeza, antes de imputação e escalonamento.

**Partição de treino / de teste**: divisão estratificada 80/20 com seed 42 (75.700 e 18.925 registros).
O teste só é usado na avaliação final.

**Vazamento (leakage)**: informação do teste ou do rótulo influenciando o treino ou as features.

**Calibração**: ajuste das probabilidades de um modelo para que reflitam a frequência real de acerto.

**Run**: uma execução completa do esquema de treino sob um `run_name`, com todos os seus artefatos.

**Fronteira de Pareto**: conjunto de configurações que não são dominadas ao mesmo tempo em qualidade
(média de accuracy e F1 weighted) e custo de inferência por registro.

## Termos das fases 1–3 (acrescentados em 2026-10-31)

Quando um termo desta seção redefine um termo acima, vale o desta seção. Isso acontece com **Feature
candidata**, **Gap de publish / gap de connect**, **Partição de treino / de teste** e **Fronteira de Pareto**
(decisões 78, 81, 91 e 100; ADRs 0002 e 0005).

### Dados e features

**Fluxo bidirecional**: pacotes entre os mesmos dois pares IP:porta, em qualquer direção; sem IP, pelo par
de MAC.

**Feature temporal por fluxo**: tempo desde o pacote anterior, ou desde a mensagem anterior do mesmo tipo,
dentro do mesmo fluxo. O `connect_gap` é a exceção: conta desde o CONNECT anterior do mesmo host cliente,
porque cada fluxo tem um único CONNECT. Onde não se aplica, o valor é ausente.

**Feature candidata (redefinida)**: atributo disponível antes da seleção. São 22: as 20 colunas limpas menos
`frame.time_delta`, mais `flow_time_delta`, `publish_gap` e `connect_gap`. Depois do filtro de duplicatas,
restam 16 campos (decisão 119).

**Indicador de ausência**: coluna 0/1 que diz se o valor original era nulo antes da imputação.

**Duplicata exata**: registro de teste com o mesmo vetor de features de algum registro do treino.

**Vetor inédito**: registro de teste cujo vetor de features não aparece no treino.

**Ruído de rótulo**: registro cujo rótulo provavelmente não descreve o próprio registro. No dataset, "DoS"
marca quadros capturados sob ataque, e não necessariamente quadros maliciosos.

### Split e avaliação

**Unidade do split**: o que é sorteado para cada parte: o pacote (v1), o fluxo (protocolo atual) ou a posição
no tempo (ablação).

**Partição de ajuste, de validação e de teste**: respectivamente, onde o Optuna trabalha, onde a escolha é
feita e onde o resultado é reportado. Divisão por fluxo, 60/20/20.

**Split por fluxo / split temporal**: o split por fluxo é o primário; o aleatório por pacote e os temporais
(por classe e na janela de coexistência) são ablações.

**Predição fora da dobra**: predição feita por um modelo que não viu aquela linha.

**Recorte MQTT**: avaliação restrita aos pacotes que têm a camada MQTT.

**Regra "é MQTT"**: baseline principal, que classifica como DoS todo pacote com camada MQTT. O ganho de cada
modelo é a diferença de MCC sobre ela.

**MCC**: correlação entre o predito e o real numa tabela 2 × 2; escalar de qualidade do projeto.

**FPR**: fração de pacotes normais classificados como DoS.

**Teto de Bayes empírico**: o melhor MCC possível quando vetores idênticos têm rótulos diferentes.

**n efetivo de Kish**: (Σ nᵢ)² / Σ nᵢ², com nᵢ o tamanho de cada fluxo; diz quantos fluxos "independentes"
uma parte vale.

**Bootstrap por fluxo**: reamostra fluxos inteiros, com reposição, em vez de linhas.

### Escolha

**Comparação pareada**: comparação de duas configurações sobre os mesmos registros.

**ROPE (região de equivalência prática)**: faixa de diferença (±0,005 de MCC) dentro da qual duas
configurações contam como iguais. Também chamada de margem de equivalência.

**Protocolo pré-registrado**: a regra de escolha e os limiares registrados no log de decisões antes dos
resultados.

**Regra lexicográfica**: critérios aplicados em ordem, cada um só para desempatar o anterior.

**Seletor não supervisionado**: seletor que não usa o rótulo (no projeto, só o LowVariance).

**Índice de estabilidade (Nogueira)**: medida de quanto o conjunto escolhido por um seletor se repete entre
folds; 1 é totalmente estável.

**Decomposição da variância**: quanto da variação da métrica vem do modelo, do seletor e da interação; no
projeto, só descritiva.

**Orçamento de features**: número de features que a configuração usa (k).

### Dispositivo

**Bundle**: o subconjunto de artefatos de um run levado ao Pi, com hashes.

**Paridade**: a verificação de que o modelo no Pi reproduz as predições esperadas do treino.

**Regime isolado / regime operacional**: um worker, um núcleo e concorrência 1, contra o serviço com vários
workers sob carga.

**Execução L / execução R**: execução que mede latência sem instrumentação de recursos, e execução que mede
recursos.

**Memória em regime (PSS)**: memória do worker com o modelo carregado e aquecido, rateando páginas
compartilhadas.

**ΔPSS**: memória que o modelo acrescenta ao processo, comparada com um modelo nulo.

**Memória de pico**: o maior uso de memória numa janela; é o que provoca OOM.

**Escopo dedicado**: o cgroup que contém só o worker em medição.

**Efeito sombra**: um pico anterior à janela medida que esconde o pico da janela.

**Efeito do observador**: o custo da própria medição embutido no número medido.

**Linha de base de transporte (`/ping`) / canários (`/canary/cpu`, `/canary/mem`)**: as referências para
separar o custo do modelo do custo do serviço e da plataforma.

**Tamanho de lote (B)**: o número de registros por requisição; B = 1 é o caso de IDS em linha.

**SLA**: o limite de latência que o detector precisa respeitar (p95 ≤ 10 ms com B = 1, via HTTP).

**Capacidade**: a maior taxa de chegada que o detector sustenta dentro do SLA.

**Verificação de manipulação**: a checagem de que cada nível de estresse produz de fato a contenção que
promete, medida pelos canários.

**Fronteira de Pareto (redefinida)**: as configurações não dominadas em qualidade (MCC no teste), p95 do
`predict` em processo com B = 1 e ΔPSS.

**ε-dominância**: dominância de Pareto em que diferenças menores que uma margem por eixo contam como empate;
usada só na tabela de empates práticos.

**Probabilidade de pertencer à fronteira**: fração das reamostragens em que uma configuração sai não
dominada.

**Hipervolume**: o volume dominado por uma fronteira, com os eixos normalizados, usado para comparar
fronteiras.

**Ponto de referência**: o pior valor aceitável em cada eixo, fixado antes dos dados; o hipervolume mede o
volume dominado acima dele.
