# Scripts que rodam no Pi

Lista dos scripts e comandos que rodam **no Raspberry Pi** e têm relação com a obtenção de estatísticas
(latência, memória, ambiente) ou com a inferência. Serve para saber, sem abrir o código, **o que existe, como
rodar, o que sai e o que já foi executado no dispositivo**.

## Como manter esta lista

- Todo script ou comando importante que passe a rodar no Pi entra aqui, **no fim da seção "Scripts"**, no
  mesmo formato dos anteriores. "Importante" = produz uma estatística, serve a inferência ou confere o que o
  Pi roda. Um `ls` ou um `cd` não entram.
- Ao criar ou alterar um script, atualize a entrada dele (comando, saídas, última execução).
- Ao rodar um script no Pi pela primeira vez, ou de novo em outras condições, acrescente uma linha em
  "Execuções" da entrada dele.
- Nenhum número desta lista vale como resultado do artigo, a não ser que a entrada diga que foi medido nas
  condições do protocolo (governor `performance`, nada rodando ao lado, escopo dedicado).
- Quem registra a mudança é o agente que a fez, junto da decisão em `docs/decisions.md`.

Convenção dos caminhos: os comandos rodam **no Pi**, dentro de `~/mqtt-dos-edge`. O ambiente é o do
`uv sync --package edge-bench --no-dev`.

---

## Scripts

### 1. Profiler de uma configuração (`edge_bench.profile`)

Mede uma configuração (seletor × modelo) em processo novo: tamanho em disco, memória (PSS e ΔPSS contra um
modelo nulo) e a latência do `predict` em processo, com cada tamanho de lote B.

- **Código:** `edge/src/edge_bench/profile.py`
- **Comando** (com a API parada):

  ```bash
  uv run --package edge-bench python -m edge_bench.profile \
    outputs/paper_protocol/pi/configs/LowVariance__DecisionTree \
    --repeats 3 --durations-dir outputs/device/durations
  ```

- **Opções:** `--n-calls` (2.000), `--warmup` (200), `--batch-sizes` (1 1024), `--repeats` (1),
  `--durations-dir` (sem gravação), `--json-out` (sem gravação; recusa um arquivo que já existe).
  Aceita várias pastas de configuração de uma vez.
- **Lê:** a pasta da configuração em `outputs/<run>/pi/configs/` (`pipeline.joblib`, `X_test.npy`, manifesto).
- **Saída na tela:** uma linha por configuração, `config | disco | PSS | ΔPSS | B=…: p95 …`.
- **Saída em arquivo** (só com `--durations-dir`): `<dir>/<config>/latency_B<B>_rep<NN>.npy`, as durações brutas
  de cada chamada, em nanossegundos e na ordem das chamadas.
- **Saída em arquivo com `--json-out`** (decisão 156): uma linha JSON por configuração (formato JSON Lines). Traz o
  resultado completo: `measurements` (cada repetição com `pss_b`, `uss_b`, `maxrss_b`, `by_batch` e o seu
  `delta_pss_b`), `null_measurement` (o modelo nulo), as threads, as versões, `environment_before` e
  `environment_after` (temperatura do chip, governor e frequência, lidos **antes e depois**, nunca durante) e
  `finished_at`. Não leva as durações brutas, que ficam nos `.npy`.
- **Cuidados:**
  - sem `--json-out`, a linha impressa é a da **primeira repetição** e o resto se perde;
  - `--durations-dir` **sobrescreve** arquivos de mesmo nome: use uma pasta nova por execução;
  - o p95 é um percentil, não um intervalo de confiança;
  - com a API ligada a medição roda, mas sai um pouco contaminada (competição por CPU, e o PSS absoluto cai).
- **Execuções no Pi** (Pi 4, governor `ondemand`, desktop ligado; fora do protocolo):

  | Rodada | PSS | ΔPSS | p95 com B = 1 | p95 com B = 1.024 |
  |---|---|---|---|---|
  | 1 | 97,4 MiB | 1,24 MiB | 3.586,8 µs | 4.884,1 µs |
  | 2 | 97,2 MiB | 1,25 MiB | 3.623,3 µs | 4.906,7 µs |

  Disco: 26,0 KiB. As durações das repetições ficam no Pi, em `outputs/device/durations/`, e ainda **não foram
  analisadas** nem copiadas para o repositório.

### 2. API de inferência (`edge_bench.api:app_from_env`)

Serve um modelo do bundle por HTTP e **recusa subir** se os hashes, as versões de scikit-learn e NumPy, as
colunas ou as predições divergirem do treino.

- **Código:** `edge/src/edge_bench/api.py`
- **Comando** (deixa o terminal ocupado; pare com Ctrl+C):

  ```bash
  EDGE_BUNDLE=outputs/paper_protocol/pi/bundle EDGE_MODEL=LowVariance__DecisionTree \
    uv run --package edge-bench uvicorn --factory edge_bench.api:app_from_env \
    --workers 1 --host 100.97.210.57 --port 8768
  ```

- **Variáveis:** `EDGE_BUNDLE` (pasta do bundle, **não** a de `configs/`) e `EDGE_MODEL` (`<Seletor>__<Modelo>`).
- **Endpoints:** `GET /health`, `GET /meta`, `POST /predict` (binário float64 com `X-Rows` e `X-Cols`),
  `POST /predict-json`, `POST /ping`, `GET /canary/cpu`, `GET /canary/mem`.
- **Cuidados:**
  - `--host` é o IP do Tailscale do Pi, para que só a tailnet alcance a porta; sem o Tailscale ativo o servidor
    não sobe;
  - o serviço **registra** as threads (hoje 4) e não as impõe;
  - medir latência HTTP do PC pela tailnet passa por relay e não vale para o protocolo.
- **Execuções no Pi:** sobe com a paridade do startup aprovada para `LowVariance__DecisionTree`; `GET /meta`
  consultado do PC pela tailnet. `/predict`, `/ping`, `/predict-json` e os canários **ainda não foram chamados
  no Pi**.

### 3. Conferência do bundle (`verify_bundle`)

Recalcula o sha256 de cada arquivo do bundle e compara com o manifesto. Rodar depois de toda cópia para o Pi.

- **Código:** `edge/src/edge_bench/bundle.py`
- **Comando:**

  ```bash
  uv run --package edge-bench python -c "
  from pathlib import Path
  from edge_bench.bundle import verify_bundle
  print(verify_bundle(Path('outputs/paper_protocol/pi/bundle')))"
  ```

- **Saída esperada:** `[]` (nenhuma diferença). Qualquer item na lista é um arquivo adulterado, faltando ou sobrando.
- **Execuções no Pi:** `[]` na primeira cópia (bundle de 32 MB, 11 configurações).

### 4. Levantamento do host (comandos C1–C16)

Registra o hardware, o kernel, o cgroup, o PSI, o governor, a saúde (subtensão e temperatura), os serviços e a
rede do Pi. É o que diz ao ticket 18 o que o dispositivo suporta. Desde 2026-11-15 é o script
`edge/scripts/host_survey.sh` (C1 a C16 e dois blocos novos, C17 e C18, da condição de referência); a primeira
execução, de 2026-11-11, foi um bloco de comandos colado no terminal.

- **Origem:** relatório `docs/analises/claude-science-2026-10-30.md`, §5 (C1–C13), mais C14 a C16 (`ip -br addr`,
  `tailscale status`, `ps … tailscaled`), acrescentados na decisão 148.
- **Comando** (só lê; recusa sobrescrever; **antes, mova o `host.txt` antigo**, que é o de 2026-11-11, fora do
  protocolo):

  ```bash
  mv outputs/device/host.txt outputs/device/host_2026-11-11_fora-do-protocolo.txt
  edge/scripts/host_survey.sh
  ```

- **Saída em arquivo:** `outputs/device/host.txt` (variável `OUT`), **no Pi**; no PC, em
  `outputs/paper_protocol/device/host.txt`. C17 mostra o governor de cada núcleo, o `lightdm`, processos ao lado e os
  IRQs de rede; C18, os controladores e os arquivos de memória e pressão do escopo de usuário.
- **Execuções no Pi:** uma vez. Resultado resumido na decisão 148 (sem o controlador `memory` do cgroup, sem
  PSI, governor `ondemand`, Wi-Fi, 54,0 °C em repouso).
  Depois do reinício com `cgroup_enable=memory cgroup_memory=1 psi=1` no `cmdline.txt` (decisão 152), só o
  C3 e o C5 foram repetidos, com outros comandos de leitura: o `cgroup.controllers` da raiz e o de
  `user@1000.service` passaram a listar `memory`, e o `/proc/pressure/cpu` passou a existir. O `host.txt`
  **não** foi refeito. A leitura do `memory.peak` num escopo de usuário também foi conferida
  (`systemd-run --user --scope`, decisão 153): existe e devolveu um valor.

### 5. Leituras avulsas de temperatura, frequência e governor (sugeridas, ainda não executadas)

Comandos de uma linha para acompanhar o estado do Pi durante uma medição. Entram aqui porque o profiler não
registra temperatura nem frequência.

- **Temperatura e frequência a cada segundo** (em outro terminal, enquanto o profiler roda).
  **Cuidado: não use durante uma medição de latência.** Esse laço, rodando ao lado do profiler, parece criar
  rajadas de chamadas lentas a cada ~1 s (decisão 155). Use só para observar o aquecimento, fora das medições:

  ```bash
  while true; do echo "$(date +%T) $(vcgencmd measure_temp) $(vcgencmd measure_clock arm) $(vcgencmd get_throttled)"; sleep 1; done
  ```

- **Governor em `performance`** (some no reinício) e a volta ao `ondemand`:

  ```bash
  echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
  echo ondemand | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
  ```

- **Execuções no Pi:** nenhuma registrada. A leitura de `vcgencmd measure_temp` isolada já foi feita (54,0 °C
  em repouso e 46,2 °C depois da segunda rodada do profiler).

### 6. Roteiro: profiler em condições controladas (desktop e governor)

Repete o profiler da entrada 1 em duas condições novas, para separar quanto da latência vinha do desktop
ligado e quanto do governor `ondemand`. É um **roteiro de comandos**, não um arquivo. Roda em dois terminais
no Pi (`PI-1` e `PI-2`, duas sessões `ssh larces@100.97.210.57`) e termina com uma cópia no PC.

| Condição | Desktop | Governor | Origem |
|---|---|---|---|
| c0 (linha de base) | ligado | `ondemand` | rodadas já feitas (entrada 1); só as durações da **última** ficaram em `outputs/device/durations/` (a segunda rodada gravou nos mesmos nomes de arquivo) |
| c1 | desligado | `ondemand` | este roteiro |
| c2 | desligado | `performance` | este roteiro |

**Ordem (rode na sequência, sem pular):**

1. `PI-1`, estado inicial (só lê):

   ```bash
   cd ~/mqtt-dos-edge && mkdir -p outputs/device
   cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor; systemctl is-active lightdm
   vcgencmd measure_temp; vcgencmd get_throttled
   ```

   Esperado: `ondemand`, `active`, uma temperatura e `throttled=0x0`.

2. `PI-2`, registrador de ambiente (deixe rodando até o passo 6). Grava, a cada segundo, hora, temperatura,
   frequência, `throttled` e governor em `outputs/device/ambiente.log` e também mostra na tela:

   ```bash
   cd ~/mqtt-dos-edge
   while true; do echo "$(date +%T) $(vcgencmd measure_temp) $(vcgencmd measure_clock arm) $(vcgencmd get_throttled) gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"; sleep 1; done | tee -a outputs/device/ambiente.log
   ```

3. `PI-1`, condição c1. Marca o log, desliga só o desktop, confere, espera o Pi assentar 60 s e mede:

   ```bash
   echo "$(date +%T) MARCADOR c1: desktop desligado, ondemand" >> outputs/device/ambiente.log
   sudo systemctl stop lightdm
   systemctl is-active lightdm
   sleep 60
   uv run --package edge-bench python -m edge_bench.profile \
     outputs/paper_protocol/pi/configs/LowVariance__DecisionTree \
     --repeats 5 --durations-dir outputs/device/durations_c1 | tee outputs/device/profile_c1.txt
   ```

   Esperado: `inactive` depois do `stop`, e uma linha de resultado no fim.

4. `PI-1`, condição c2. Marca o log, fixa o governor em `performance`, confere (quatro linhas
   `performance`), espera 30 s e mede:

   ```bash
   echo "$(date +%T) MARCADOR c2: desktop desligado, performance" >> outputs/device/ambiente.log
   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
   cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
   sleep 30
   uv run --package edge-bench python -m edge_bench.profile \
     outputs/paper_protocol/pi/configs/LowVariance__DecisionTree \
     --repeats 5 --durations-dir outputs/device/durations_c2 | tee outputs/device/profile_c2.txt
   ```

5. `PI-1`, fim: lê o `throttled` com o Pi ainda quente e restaura o estado de antes:

   ```bash
   vcgencmd get_throttled
   echo ondemand | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
   sudo systemctl start lightdm
   echo "$(date +%T) MARCADOR fim: ondemand e desktop restaurados" >> outputs/device/ambiente.log
   ```

   `throttled` diferente de `0x0` aqui quer dizer que houve subtensão ou limitação térmica desde o boot:
   as medidas dessa sessão ficam sob suspeita.

6. `PI-2`: Ctrl+C para parar o registrador.

7. No **PC**, copiar tudo para o repositório (sem `--delete`):

   ```bash
   rsync -av larces@100.97.210.57:~/mqtt-dos-edge/outputs/device /home/william/Projetos/mqtt-dos-edge/outputs/paper_protocol/
   ```

   Sai `outputs/paper_protocol/device/` com `host.txt`, `durations/` (c0), `durations_c1/`, `durations_c2/`,
   `profile_c1.txt`, `profile_c2.txt` e `ambiente.log`.

- **Se algo ficar estranho:** `sudo reboot` devolve o governor (`ondemand`) e o desktop ao padrão. O reinício
  já foi testado remotamente (decisão 152).
- **Limitações:** c2 roda depois de c1 e com o Pi mais quente; a ordem não é sorteada (a bateria do protocolo
  sorteia). O resultado é exploratório e **não vale para o artigo**. Uma frequência fixa no máximo esquenta
  mais; o `ambiente.log` mostra quanto.
- **Análise depois:** com os arquivos no PC, comparar p50, p95, p99, a variação entre os processos e a
  autocorrelação das três condições (c0, c1, c2).
- **Execuções no Pi (c1 e c2, 5 processos cada; `ambiente.log` rodando ao lado, ver "Problema" abaixo):**

  | Condição | p50 B = 1 | p95 B = 1 (mediana dos processos) | p99 B = 1 | autocorrelação lag 1 | p95 B = 1.024 |
  |---|---|---|---|---|---|
  | c0 (desktop ligado, `ondemand`; **antes do reinício**, sem registrador) | ~3.510 µs | 3.623 µs | ~3.730 µs | 0,15 a 0,23 | 4.952 µs |
  | c1 (desktop desligado, `ondemand`) | ~3.500 µs | 3.716 µs | ~5.170 µs | ~0,72 | 4.994 µs |
  | c2 (desktop desligado, `performance`) | ~3.510 µs | 3.714 µs | ~5.260 µs | ~0,73 | 5.047 µs |

  - **O governor não mudou a latência:** c1 e c2 têm o mesmo p50 e o mesmo p95 (diferença de 1 µs em B = 1, dentro da variação entre processos). Na c1 o `ondemand` já estava em 1.800 MHz durante toda a medição (leitura do registrador).
  - **Problema do roteiro (meu):** c1 e c2 foram medidas com o registrador de 1 s rodando ao lado e **depois do reinício** (com `memory` e PSI ligados), e a c0 sem registrador e antes dele. Nas c1 e c2, 1,9% das chamadas passam de 4,3 ms (na c0, 0,1%), e essas chamadas lentas vêm em aglomerados a cada **~1,016 s**, o período do laço de 1 s do registrador. Por isso o p99 sobe cerca de 40% e a autocorrelação passa de ~0,2 para ~0,7. É o efeito do observador. **Não dá para atribuir a diferença entre c0 e c1 ao desktop.**
  - **Não é "rodar tudo de novo":** o que vale (governor sem efeito; linha de base c0) fica. Falta separar três coisas com duas execuções curtas, **sem registrador ao lado** (roteiro 6b).
  - Temperatura nas medições (do registrador): c1 de 53 a 63 °C e c2 de 57 a 65 °C; `throttled=0x0` em todo o registro e no fim (nunca perto de 80 °C).

**Roteiro 6b (corrigido): c3 e c4, sem registrador.** Só `PI-1`. A temperatura é lida **antes e depois** de cada
medição, nunca durante.

1. Estado de partida (só lê; deve estar `ondemand`, `active`, `throttled=0x0`). **Antes**, confira que nenhum
   registrador ficou vivo de uma execução anterior (uma sessão SSH que caiu pode deixá-lo rodando) e, se houver,
   pare-o com `kill PID`:

   ```bash
   cd ~/mqtt-dos-edge
   pgrep -fa 'tee -a outputs/device/ambiente.log' || echo "nenhum registrador rodando"
   cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor; systemctl is-active lightdm
   vcgencmd measure_temp; vcgencmd get_throttled
   ```

2. c3 (desktop ligado, `ondemand`, depois do reinício):

   ```bash
   sleep 30
   echo "antes: $(date +%T) $(vcgencmd measure_temp)" | tee outputs/device/temp_c3.txt
   uv run --package edge-bench python -m edge_bench.profile \
     outputs/paper_protocol/pi/configs/LowVariance__DecisionTree \
     --repeats 5 --durations-dir outputs/device/durations_c3 | tee outputs/device/profile_c3.txt
   echo "depois: $(date +%T) $(vcgencmd measure_temp) $(vcgencmd get_throttled)" | tee -a outputs/device/temp_c3.txt
   ```

3. c4 (desktop desligado, `ondemand`, sem registrador): desliga o desktop, espera 60 s e repete:

   ```bash
   sudo systemctl stop lightdm
   systemctl is-active lightdm
   sleep 60
   echo "antes: $(date +%T) $(vcgencmd measure_temp)" | tee outputs/device/temp_c4.txt
   uv run --package edge-bench python -m edge_bench.profile \
     outputs/paper_protocol/pi/configs/LowVariance__DecisionTree \
     --repeats 5 --durations-dir outputs/device/durations_c4 | tee outputs/device/profile_c4.txt
   echo "depois: $(date +%T) $(vcgencmd measure_temp) $(vcgencmd get_throttled)" | tee -a outputs/device/temp_c4.txt
   ```

4. Restaura o desktop e, no **PC**, copia (sem `--delete`):

   ```bash
   sudo systemctl start lightdm
   ```

   ```bash
   rsync -av larces@100.97.210.57:~/mqtt-dos-edge/outputs/device /home/william/Projetos/mqtt-dos-edge/outputs/paper_protocol/
   ```

- **O que cada comparação responde:** c0 contra c3 (os dois com desktop e sem registrador): o efeito do reinício com `memory` e PSI ligados. c3 contra c4: o efeito do desktop. c1 contra c4 (os dois com desktop desligado): o efeito do registrador ao lado.
- **Execuções no Pi:** c1 e c2 feitas (resultados acima). c3 e c4 também (linhas impressas, primeira repetição):
  c3 com p95 de 3.593,6 µs (B = 1) e 4.924,0 µs (B = 1.024), 55,5 °C antes e 62,8 °C depois; c4 com 3.619,6 e
  4.950,9 µs, 57,4 °C antes e 64,2 °C depois; `throttled=0x0` nas duas. As durações do c4 ainda não foram
  copiadas nem analisadas. O roteiro 7 refaz tudo com a gravação completa.

### 7. Roteiro: bateria balanceada com gravação completa (`--json-out`)

Refaz as três condições (desktop e governor) **sem registrador ao lado**, com a gravação completa do profiler e
em ordem balanceada. É um roteiro de comandos. Roda só no terminal `PI-1`; **nada no `PI-2`**.

- **Condições:** `on_ondemand` (desktop ligado), `off_ondemand` (desligado) e `off_performance` (desligado e governor
  `performance`). Ordem **ABCCBA** para que o aquecimento do Pi pese igual em todas: `on_ondemand_a`,
  `off_ondemand_a`, `off_performance_a`, `off_performance_b`, `off_ondemand_b`, `on_ondemand_b`. Tempo total
  de uns 20 minutos.
- **Cada execução:** espera 60 s, lê temperatura e `throttled`, roda o profiler com 5 processos e grava, por nome:
  `profile_<nome>.jsonl` (o resultado completo), `durations_<nome>/` (as durações brutas), `profile_<nome>.txt` (a
  linha impressa) e `temp_<nome>.txt` (temperatura e `throttled` antes e depois).

**Ordem:**

1. No **PC**, levar o `profile.py` novo (só ele mudou; não precisa de `uv sync`):

   ```bash
   rsync -av --exclude __pycache__ edge larces@100.97.210.57:~/mqtt-dos-edge/
   ```

2. No `PI-1`, conferir que o profiler novo chegou e que nada ficou rodando (deve listar `--json-out` e responder
   `nenhum registrador rodando`, `ondemand`, `active`, `throttled=0x0`):

   ```bash
   cd ~/mqtt-dos-edge
   uv run --package edge-bench python -m edge_bench.profile --help | grep json-out
   pgrep -fa 'tee -a outputs/device/ambiente.log' || echo "nenhum registrador rodando"
   cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor; systemctl is-active lightdm
   vcgencmd get_throttled
   ```

3. Definir a função `rodar` (uma vez por sessão; ela roda uma condição inteira):

   ```bash
   rodar() {
     sleep 60
     echo "antes: $(date +%T) $(vcgencmd measure_temp) $(vcgencmd get_throttled)" | tee outputs/device/temp_$1.txt
     uv run --package edge-bench python -m edge_bench.profile \
       outputs/paper_protocol/pi/configs/LowVariance__DecisionTree \
       --repeats 5 --durations-dir outputs/device/durations_$1 \
       --json-out outputs/device/profile_$1.jsonl | tee outputs/device/profile_$1.txt
     echo "depois: $(date +%T) $(vcgencmd measure_temp) $(vcgencmd get_throttled)" | tee -a outputs/device/temp_$1.txt
   }
   ```

4. As seis execuções, **nesta ordem** (cada linha de `rodar` leva uns 3 minutos):

   ```bash
   rodar on_ondemand_a
   sudo systemctl stop lightdm; systemctl is-active lightdm
   rodar off_ondemand_a
   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
   rodar off_performance_a
   rodar off_performance_b
   echo ondemand | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
   rodar off_ondemand_b
   sudo systemctl start lightdm
   rodar on_ondemand_b
   ```

5. No **PC**, copiar (sem `--delete`):

   ```bash
   rsync -av larces@100.97.210.57:~/mqtt-dos-edge/outputs/device /home/william/Projetos/mqtt-dos-edge/outputs/paper_protocol/
   ```

- **Se uma execução falhar no meio:** repetir com **outro nome** (por exemplo `..._a2`); o profiler recusa um
  `.jsonl` que já existe, e as durações de uma pasta antiga seriam sobrescritas.
- **Se algo ficar estranho:** `sudo reboot` devolve governor e desktop ao padrão.
- **Limitações:** exploratório, sem valor para o artigo. A ordem é fixa, não sorteada (o ABCCBA só compensa uma
  deriva linear). Os demais serviços (`docker`, `bluetooth`, `avahi` etc.) continuam ligados.
- **Execuções no Pi:** feitas em 2026-11-11 (23:40) a 2026-11-12 (00:02), seis execuções com 5 repetições cada; o
  `--json-out` rodou pela primeira vez no Pi e funcionou. Resumo na decisão 158. Os dados consolidados para gráficos
  estão em `outputs/paper_protocol/device/csv/` (cinco CSVs e o prompt `PROMPT_para_agente_de_graficos.md`).

### 8. Roteiro: os outros 10 modelos na condição de referência (desktop desligado e `performance`)

Mede as 10 configurações que faltam (todas menos `LowVariance__DecisionTree`, já medida no roteiro 7). Roda só no
terminal `PI-1`; **nada no `PI-2`**. A bateria leva uns 2h15 (faixa de 2h a 2h20), por isso roda num script com `nohup`, que
sobrevive à queda do SSH.

- **Condição:** desktop desligado e governor `performance`, a de referência da decisão 159 (proposta, aguardando
  confirmação da autora).
- **Método:** B=1 (a latência do Pareto) sempre com 2000 chamadas, 5 repetições e aquecimento de 200, como a
  árvore; p95 e p99 pedem isso (decisão 161). A árvore abre e fecha a bateria como controle de deriva (3 repetições).
  Só o SVM precisa de duas execuções (B=1 e B=1024), porque o B=1024 dele leva ~0,34 s por chamada e estouraria o
  timeout de 600 s por processo, que o profiler não expõe. O B=1024 do SVM roda com 1000 chamadas e **10 repetições**,
  em duas metades de 5 com 5 minutos de descanso entre elas (decisão 164): as 10 000 chamadas dão ~100 pontos acima
  do p99, e as duas metades mostram a deriva térmica.
- **Intervalos de confiança:** o script não calcula nenhum; grava as durações brutas. O IC exploratório sai depois da
  cópia dos dados, pelo bootstrap em dois níveis com blocos fixado na decisão 164.
- **Teste curto (feito em 2026-11-12, 20 chamadas, 5 de aquecimento, 1 repetição; não é resultado):** p95 em ms,
  B=1 / B=1024: GaussianNB 5,85 / 8,93; GradientBoosting 4,40 / 9,37; LDA 4,08 / 5,86; QDA 5,99 / 9,76;
  RandomForest 22,81 / 37,92; SVM 6,84 / 341,08; MI-k5 GB 4,44 / 8,79; MI-k5 RF 22,87 / 36,59; MI-k8 GB
  4,31 / 9,08; MI-k8 RF 22,71 / 36,86. Cada processo levou 10 a 11 s (SVM, 18 s).
- **Arquivos por configuração:** `profile_ref_<rótulo>.jsonl`, `profile_ref_<rótulo>.txt`, `temp_ref_<rótulo>.txt` e
  `durations_ref_<rótulo>/`, em `outputs/device/`; o log da bateria fica em `outputs/device/bateria_ref.log`.

1. No `PI-1`, conferir que as 11 configurações estão lá, que nada roda ao lado e preparar a condição:

   ```bash
   cd ~/mqtt-dos-edge
   ls outputs/paper_protocol/pi/configs | wc -l          # 11
   pgrep -fa 'tee -a outputs/device/ambiente.log' || echo "nenhum registrador rodando"
   sudo systemctl stop lightdm; systemctl is-active lightdm
   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
   vcgencmd get_throttled
   ```

2. Teste curto (cada configuração, 1 repetição, 20 chamadas; serve para estimar o tempo de cada uma):

   ```bash
   for c in $(ls outputs/paper_protocol/pi/configs | grep -v DecisionTree); do
     echo "== $c"; time uv run --package edge-bench python -m edge_bench.profile \
       outputs/paper_protocol/pi/configs/$c --n-calls 20 --warmup 5 --json-out outputs/device/smoke_$c.jsonl
   done
   ```

3. Criar o script da bateria (`medir <config> <n-calls> <repetições> <warmup> [rótulo]`; `BATCH` escolhe os tamanhos
   de lote, por padrão `1 1024`). O script imprime no início o governor e o estado do desktop, para o log provar a
   condição:

   ```bash
   cat > ~/mqtt-dos-edge/bateria_ref.sh <<'EOF'
   cd ~/mqtt-dos-edge
   echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) lightdm=$(systemctl is-active lightdm) inicio=$(date +%T)"
   medir() {
     r=${5:-$1}; sleep 30
     echo "antes: $(date +%T) $(vcgencmd measure_temp) $(vcgencmd get_throttled)" | tee outputs/device/temp_ref_$r.txt
     uv run --package edge-bench python -m edge_bench.profile outputs/paper_protocol/pi/configs/$1 \
       --n-calls $2 --repeats $3 --warmup $4 --batch-sizes ${BATCH:-1 1024} \
       --durations-dir outputs/device/durations_ref_$r \
       --json-out outputs/device/profile_ref_$r.jsonl | tee outputs/device/profile_ref_$r.txt
     echo "depois: $(date +%T) $(vcgencmd measure_temp) $(vcgencmd get_throttled)" | tee -a outputs/device/temp_ref_$r.txt
   }
   medir LowVariance__DecisionTree 2000 3 200 controle_inicio
   medir LowVariance__LDA 2000 5 200
   medir LowVariance__GaussianNB 2000 5 200
   medir LowVariance__QDA 2000 5 200
   medir LowVariance__GradientBoosting 2000 5 200
   medir MutualInformation-k5__GradientBoosting 2000 5 200
   medir MutualInformation-k8__GradientBoosting 2000 5 200
   medir LowVariance__RandomForest 2000 5 200
   medir MutualInformation-k5__RandomForest 2000 5 200
   medir MutualInformation-k8__RandomForest 2000 5 200
   BATCH=1 medir LowVariance__SVM 2000 5 200 LowVariance__SVM_B1
   BATCH=1024 medir LowVariance__SVM 1000 5 20 LowVariance__SVM_B1024_a
   sleep 300
   BATCH=1024 medir LowVariance__SVM 1000 5 20 LowVariance__SVM_B1024_b
   medir LowVariance__DecisionTree 2000 3 200 controle_fim
   echo "fim=$(date +%T)"
   EOF
   ```

4. Lançar e acompanhar (a bateria continua se o SSH cair; para voltar a ver, `tail -f` de novo):

   ```bash
   cd ~/mqtt-dos-edge
   nohup bash bateria_ref.sh > outputs/device/bateria_ref.log 2>&1 &
   tail -f outputs/device/bateria_ref.log        # Ctrl+C sai do tail e não para a bateria
   ```

   A primeira linha do log deve ser `governor=performance lightdm=inactive`. O fim é a linha `fim=...`.

5. Depois da linha `fim=`, devolver o padrão no `PI-1` e, no **PC**, copiar (sem `--delete`):

   ```bash
   echo ondemand | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
   sudo systemctl start lightdm
   ```

   ```bash
   rsync -av larces@100.97.210.57:~/mqtt-dos-edge/outputs/device /home/william/Projetos/mqtt-dos-edge/outputs/paper_protocol/
   ```

- **Se uma execução falhar ou estourar o timeout** (o profiler imprime o status e não grava o `.jsonl`): o log mostra
  qual foi. O profiler recusa um `.jsonl` que já existe, então, para repetir só aquela, rode `medir` com um rótulo
  novo (quinto argumento) em vez de relançar o script inteiro.
- **Se parar a bateria:** `pkill -f bateria_ref.sh; pkill -f edge_bench.profile`.
- **Limitações:** a ordem não é balanceada (o controle da árvore no início e no fim só mostra a deriva), e a
  bateria dura mais de 2h num Pi sem ventoinha: a temperatura fica nos `temp_ref_*.txt` e no `environment_before/after`
  de cada `.jsonl`. O B=1024 do SVM tem 1000 chamadas por repetição (o p99 de cada uma tem ~10 pontos; juntas, ~100) e
  aquecimento de 20; ele não entra no Pareto. As outras configurações têm só 5 repetições. Exploratório, sem valor para o artigo.
- **Memória do SVM:** o profiler lê a memória depois de todos os lotes da execução; os números de memória do SVM vêm
  das execuções `LowVariance__SVM_B1024_a` e `_b` (o estado mais parecido com o das outras, que rodam B=1 e depois B=1024), e a
  latência de B=1 vem da `LowVariance__SVM_B1`. Dividir não muda a latência de B=1, que na execução junta também é
  medida primeiro, antes do B=1024.
- **Execuções no Pi:** teste curto feito em 2026-11-12 (resultados acima). **Bateria feita em 2026-11-12, das 18:56 às
  20:57 (2h01)**: 14 execuções, nenhuma falhou nem estourou o timeout; `throttled=0x0` e 1,8 GHz do começo ao fim; a
  temperatura foi de 51 °C (início) a 75,4 °C (fim do SVM B=1024). Os dados estão em
  `outputs/paper_protocol/device/` e os CSVs consolidados em `.../csv/ref_*.csv` (decisão 165).

### 9. Roteiro: latência via HTTP em loopback (B = 1)

**Nomes antigos:** a execução de 13/11 rodou com `sla_http.sh` e saídas em `outputs/device/sla_http*`, e a pasta de análise era
`analises-pi/sla-http-2026-11-12`. Hoje são `latencia_http.sh`, `outputs/device/latencia_http_loopback*` e
`analises-pi/latencia-http-loopback-2026-11-12`; os comandos abaixo usam os nomes novos (no rasp, copie de novo antes de rodar).

Mede o que a bateria da entrada 8 não mediu: a latência **via HTTP** (`/ping`, `/predict`, `/predict-json` e os dois
canários) de 7 modelos, com o cliente de carga **no próprio Pi, em loopback**. Escolhas da autora em 2026-11-12:
desktop desligado e loopback (decisão 170). Roda só no terminal `PI-1`, mais dois passos no **PC**. Cada rodada de
5 repetições leva, por estimativa minha (não medida), **cerca de 1h15 (faixa de 1h05 a 1h35)**, corrigida na decisão
171; o teste curto do passo 3 mede melhor.

- **Condição:** desktop desligado, governor `performance` (a de referência, decisão 159), 1 thread no servidor
  (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` e `MKL_NUM_THREADS` = 1, conferidas pelo `/meta`; o cliente **aborta** se
  o `/meta` mostrar outro número). **Servidor no núcleo 2 e cliente no núcleo 3** (`taskset`); os núcleos 0 e 1 ficam
  para o sistema. A bateria da entrada 8 **não** fixou núcleos: isso muda a condição e entra como limitação.
- **Código:** `analises-pi/latencia-http-loopback-2026-11-12/cliente_http.py` (o cliente) e `latencia_http.sh` (o laço). O cliente só usa
  a biblioteca padrão e o NumPy. Ele serve até o ticket 20 criar o `loadgen.py` oficial.
- **O que cada processo faz:** o `latencia_http.sh` sobe o servidor (`uvicorn`, 1 worker, `127.0.0.1:8768`, **novo a cada
  execução**), chama o cliente e derruba o servidor. O cliente espera o `/health`, confere o `/meta`, faz 10 chamadas de
  aquecimento e 100 medidas em cada canário (CPU e memória, antes), depois 200 de aquecimento e 2000 medidas em
  `/ping`, `/predict` e `/predict-json` (B = 1, uma requisição por vez, conexão persistente), e de novo os canários
  (depois). As linhas de X_test são percorridas em ciclo; os corpos (binário e JSON) são montados **antes** de cronometrar,
  então a serialização do cliente fica fora. O cliente confere que as predições do `/predict` batem com as esperadas
  pelo treino e aborta se algo diferir ou se um status não for 200.
- **Ordem:** 5 rodadas; em cada uma, os 7 modelos (`DecisionTree`, `LDA`, `GaussianNB`, `QDA`, `GradientBoosting`,
  `SVM`, `RandomForest`, todos com `LowVariance`). Nas rodadas 2 e 4 a ordem é inversa, para a temperatura não coincidir
  sempre com o mesmo modelo. A árvore **não** abre nem fecha a bateria como controle de deriva (a deriva sai da
  comparação entre rodadas).
- **Saídas** (em `outputs/device/latencia_http_loopback/`): `<modelo>/<endpoint>_rep<NN>.npy` (durações em ns, na ordem das
  chamadas), `<modelo>/rep<NN>.json` (p50, p95 e p99 de cada endpoint, versões, governor, temperatura e frequência
  antes e depois) e `servidor_<modelo>_rep<N>.log`. O log da bateria fica ao lado, em `outputs/device/latencia_http_loopback.log`
  (com temperatura e `throttled` antes e depois de cada execução). O cliente recusa um `rep<NN>.json` que já existe.
- **Método estatístico (pré-registrado em 2026-11-12, antes dos dados; decisão 170):**
  - Desfecho principal: o p95 do `/predict` com B = 1, por modelo; IC pelo método da decisão 164 (bootstrap de dois
    níveis com blocos circulares, 2000 reamostragens, semente 42; no p95, a união com o IC-t das repetições).
  - Decomposição, descritiva (sem teste): custo do HTTP = p50 do `/ping`; custo do modelo via HTTP = p50 do `/predict`
    menos p50 do `/ping`, comparado ao p50 em processo da bateria; custo do JSON = p50 do `/predict-json` menos p50 do
    `/predict`.
  - Os canários servem de linha de base e de detector de deriva (antes e depois, por execução). Uma execução com
    `throttled` diferente de `0x0` é descartada e repetida; a temperatura só é registrada.
- **O que NÃO cobre:** rede (Wi-Fi, Tailscale, um cliente em outra máquina), concorrência (um cliente, sem fila),
  a serialização do JSON no cliente, a extração de variáveis, a qualidade da predição e outras máquinas. A latência
  daqui **não** é a que um cliente remoto veria. Exploratório, de um Pi e um boot; sem valor para o artigo.
- **Limitações:** o cliente divide o Pi com o servidor (núcleos separados, mas o mesmo chip, cache e temperatura); o
  piso de custo do cliente está dentro do `/ping`, igual para todos os modelos, e some na subtração, mas não é
  medido separadamente; a API não tem cronômetro interno do servidor. Os núcleos fixos mudam a condição em relação à
  entrada 8 (pode mudar a cauda, ver a decisão 158).

1. No **PC**, copiar a pasta para o Pi (a pasta `analises-pi` pode não existir no Pi, por isso o `mkdir`):

   ```bash
   ssh larces@100.97.210.57 'mkdir -p ~/mqtt-dos-edge/analises-pi'
   rsync -av /home/william/Projetos/mqtt-dos-edge/analises-pi/latencia-http-loopback-2026-11-12 larces@100.97.210.57:~/mqtt-dos-edge/analises-pi/
   ```

2. No `PI-1`, conferir que o bundle e os arquivos estão lá, que nada roda ao lado, e preparar a condição de referência:

   ```bash
   cd ~/mqtt-dos-edge
   ls analises-pi/latencia-http-loopback-2026-11-12                 # cliente_http.py  latencia_http.sh
   ls outputs/paper_protocol/pi/bundle/configs | wc -l   # 11
   pgrep -fa 'uvicorn|edge_bench|tee -a outputs/device/ambiente.log' || echo "nada rodando ao lado"
   sudo systemctl stop lightdm; systemctl is-active lightdm
   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
   vcgencmd get_throttled; vcgencmd measure_temp
   ```

   Esperado: `nada rodando ao lado`, `inactive`, `performance` (quatro vezes), `throttled=0x0`. Se a API estiver ligada em
   outro terminal, pare-a (Ctrl+C) antes.

3. No `PI-1`, **teste curto** (1 modelo, 1 repetição, 50 chamadas; leva uns 2 minutos; confere o `/meta`, a predição e
   os arquivos, e serve para estimar o tempo de cada endpoint; não é resultado):

   ```bash
   cd ~/mqtt-dos-edge
   OUT=outputs/device/latencia_http_loopback_smoke N_CALLS=50 WARMUP=10 REPS=1 MODELS=LowVariance__DecisionTree \
     bash analises-pi/latencia-http-loopback-2026-11-12/latencia_http.sh
   ```

   A primeira linha deve ser `governor=performance lightdm=inactive`; devem sair sete linhas de p50/p95/p99
   (`canary_cpu_before` … `canary_mem_after`) e depois `fim=`. Se aparecer `FALHOU` ou `o /meta mostra threads`, cole a
   saída para eu olhar **antes** de lançar a bateria. Cole também as linhas `ping`, `predict` e `predict_json`: com
   elas eu calculo melhor a duração.

4. No `PI-1`, lançar a bateria (continua se o SSH cair) e acompanhar:

   ```bash
   cd ~/mqtt-dos-edge
   nohup bash analises-pi/latencia-http-loopback-2026-11-12/latencia_http.sh > outputs/device/latencia_http_loopback.log 2>&1 &
   tail -f outputs/device/latencia_http_loopback.log          # Ctrl+C sai do tail e não para a bateria
   ```

   O fim é a linha `fim=...`. Linhas `FALHOU:` indicam execuções a repetir (veja abaixo).

5. Depois de `fim=`, no `PI-1`, devolver o padrão:

   ```bash
   echo ondemand | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
   sudo systemctl start lightdm
   ```

6. No **PC**, trazer os dados (sem `--delete`; traz também o log e o teste curto):

   ```bash
   rsync -av larces@100.97.210.57:~/mqtt-dos-edge/outputs/device /home/william/Projetos/mqtt-dos-edge/outputs/paper_protocol/
   ```

- **Se uma execução falhar:** o `latencia_http_loopback.log` mostra qual. O cliente recusa um `rep<NN>.json` que já existe, então
  para repetir só aquela, apague os arquivos dela (`outputs/device/latencia_http_loopback/<modelo>/*_rep<NN>.*`) e rode, no `PI-1`,
  `REP_LIST=<N> MODELS=<modelo> nohup bash analises-pi/latencia-http-loopback-2026-11-12/latencia_http.sh >> outputs/device/latencia_http_loopback.log 2>&1 &`
  (a repetição e o modelo vêm do log).
- **Se parar a bateria:** `pkill -f latencia_http.sh; pkill -f cliente_http.py; pkill -f 'uvicorn --factory edge_bench.api'`.
- **Execuções no Pi:** antes, o cliente e o script foram testados na máquina de desenvolvimento (2 modelos, 2
  repetições, 50 chamadas); esses números (PC, sem valor) não vão para nenhuma tabela. **Bateria feita em 2026-11-13,
  das 18:28 às 19:31 (63 min; a estimativa era 75)**: 35 execuções (7 modelos × 5 rodadas), nenhuma falhou,
  `throttled=0x0` nas 70 leituras, governor `performance` e 1,8 GHz em todas, 1 thread conferida no `/meta`, temperatura
  de 52,1 °C (início) a 68,6 °C (maior leitura final, `vcgencmd` antes e depois de cada execução). Os dados estão em `outputs/paper_protocol/device/latencia_http_loopback/` e os CSVs agregados em
  `analises-pi/latencia-http-loopback-2026-11-12/dados/` (gerados por `gerar_dados.py`; decisão 173).

### 10. Instrumentação de recursos e controle da plataforma (`platform_setup.sh`, `run_cell.sh`, `sampler`)

Roda uma célula de medição com o worker num **escopo do systemd** (memória contada), o **amostrador** num processo à
parte, fora desse escopo, e a plataforma fixada (governor `performance`, IRQs de rede fora do núcleo do worker,
desktop desligado), com o estado de antes guardado para devolver. Código do ticket 18 (decisão 178). **Rodou no rasp
em 2026-11-14** (veja "Execuções no rasp").

- **Pré-requisitos no rasp** (o amostrador **recusa** rodar sem o primeiro):
  - controlador `memory` do cgroup v2 ativo e delegado ao usuário. No Raspberry Pi OS ele vem desligado:
    `cgroup_enable=memory cgroup_memory=1` no `/boot/firmware/cmdline.txt` e reinício. Confira com:

    ```bash
    systemd-run --user --scope --quiet -p MemoryAccounting=yes bash -c \
      'd=/sys/fs/cgroup$(sed "s/^0:://" /proc/self/cgroup); cat $d/cgroup.controllers; ls $d/memory.peak $d/cpu.pressure'
    ```

    Esperado: `memory` na lista e `memory.peak` presente. `cpu.pressure` só existe com o PSI ligado; sem ele os
    campos `*_cpu_psi_some_us` saem vazios, e a medição segue;
  - kernel 6.12 ou mais para **zerar** o `memory.peak` (`peak_resettable` no cabeçalho do log). Abaixo disso cada
    medição pede um escopo novo, e o `run_cell.sh` já cria um por célula;
  - `curl` (o script confere o `/health` e o `/meta` com ele).
- **Comandos** (terminal `PI-1`, em `~/mqtt-dos-edge`):

  ```bash
  edge/scripts/platform_setup.sh status    # só lê: governor de cada núcleo, afinidade dos IRQs de rede, lightdm
  edge/scripts/platform_setup.sh apply     # performance, IRQs para o núcleo 0, desktop desligado; guarda o estado de antes
  edge/scripts/run_cell.sh LowVariance__DecisionTree -- \
    taskset -c 3 uv run --package edge-bench python analises-pi/latencia-http-loopback-2026-11-12/cliente_http.py \
      --port 8768 --bundle outputs/paper_protocol/pi/bundle --model LowVariance__DecisionTree \
      --out outputs/device/celula_teste --rep 1 --n-calls 200 --warmup 20
  edge/scripts/platform_setup.sh restore   # devolve o governor, os IRQs e o lightdm como estavam
  ```

  Variáveis do `platform_setup.sh`: `WORKER_CORE` (2), `IRQ_CORES` (0), `STOP_DESKTOP` (1; 0 deixa o lightdm),
  `STATE` (`outputs/device/platform_before.txt`) e `DRY_RUN` (qualquer valor: imprime os comandos de escrita em vez de
  rodá-los; ele ainda grava o `STATE`, então use um `STATE` de teste). Ele recusa `apply` se o `STATE` já existe
  (senão guardaria o estado já alterado) e recusa `IRQ_CORES` que inclua o núcleo do worker. Variáveis do
  `run_cell.sh`: `EDGE_BUNDLE`, `OUT`, `PORT` (8768), `WORKER_CORE` (2), `SAMPLER_CORE` (1), `STRESS_CORES` (só
  conferida: worker, amostrador e estressores precisam de núcleos distintos) e `INTERVAL` (1 s).
- **O que o `run_cell.sh` faz:** sobe `uvicorn --workers 1` com `taskset` dentro de `systemd-run --user --scope -p
  MemoryAccounting=yes` e com `*_NUM_THREADS=1`; espera o `/health`; salva o `/meta` em `run_meta.json` e **aborta** se
  ele mostrar mais de 1 thread; acha o pid do worker; sobe o amostrador (`python -m edge_bench.sampler`) no núcleo
  dele e confere que ele não morreu; roda o comando do cliente; derruba o worker e o amostrador. A saída do script é o
  código de saída do cliente.
- **Saídas** (em `outputs/device/cells/<modelo>_<hora>/`, ou em `OUT`): `resources.ndjson` (uma linha `meta` com o
  cgroup, o kernel, o governor e os IRQs; uma linha `sample` por intervalo, com o cgroup do worker, as faltas de página,
  o PSS, a temperatura, a frequência, o `throttled` e a maior ocupação de um núcleo; uma linha `end` com o motivo),
  `run_meta.json`, `server.log` e `sampler.log`. **Cada campo está em `edge/metrics_dictionary.csv`**, e um teste falha
  se algum campo gravado não estiver lá. O campo `tick` é o índice do intervalo: um salto indica amostras perdidas
  (a regra de descarte do estresse usa isso).
- **O que NÃO cobre:** os estressores e a matriz de carga (ticket 20); a validação do protocolo (V1 a V5, ticket 19);
  o `cg_nr_throttled` fica vazio quando o controlador `cpu` não está delegado ao usuário, como no escopo de usuário
  padrão. Os IRQs só são movidos se o nome do dispositivo em `/proc/interrupts` for `eth*`, `en*` ou `wl*`; com o Wi-Fi
  do rasp a lista pode vir vazia, e `status` mostra isso.
- **Execuções no PC (teste, sem valor):** 2026-11-14, DecisionTree, um cliente de brinquedo (`sleep 4`): o escopo foi
  criado, o worker subiu com 3 bibliotecas de BLAS em 1 thread, o amostrador gravou 13 amostras e terminou com
  `worker_exited`, e nenhum processo sobrou. `platform_setup.sh` só foi rodado com `status` e `DRY_RUN`.
- **Execuções no rasp:** 2026-11-14, 17:04, DecisionTree com o `cliente_http.py` (200 chamadas, 20 de aquecimento).
  - **Pré-requisitos:** o rasp já tinha o controlador `memory` (`cgroup.controllers` do escopo: `memory pids`), o
    `memory.peak` e o `cpu.pressure`; o **PSI estava ligado** (`/proc/pressure` com `cpu`, `io` e `memory`; kernel
    `6.18.60+rpt-rpi-v8`, então `peak_resettable` é verdadeiro).
  - **`platform_setup.sh`:** `apply` passou os 4 núcleos de `ondemand` para `performance`, moveu os IRQs 29 e 30 de
    `0-3` para o núcleo 0 e desligou o `lightdm`; `restore` devolveu os três.
  - **`run_cell.sh`:** o worker subiu no núcleo 2, o cliente (núcleo 3) saiu com 0 e o `throttled` ficou em `0x0`
    (temperatura de 55,0 a 58,4 °C). `resources.ndjson` com 35 linhas: 1 `meta`, 33 amostras (`tick` de 0 a 32, sem
    buracos) e 1 `end` com `worker_exited`. Na última amostra: `cg_anon_b` 117 MiB, `cg_peak_b` 118 MiB,
    `proc_pss_b` 144 MiB, `proc_majflt` 0, `cg_cpu_psi_some_us` 2,2 s, `freq_khz` 1,8 GHz, `cpu_core_util_max_pct`
    100 (o núcleo do worker); `cg_file_b` 0 e `cg_nr_throttled` vazio (sem o controlador `cpu` delegado).
  - Os números do cliente nesta execução (por exemplo `/predict` p50 6,82 ms) vieram de uma célula de teste com 200
    chamadas e não entram em nenhuma tabela.

### 11. Validação do método de medição: cinco experimentos e a repetição necessária para o IC (`edge_bench.validation`)

Os cinco experimentos que dizem se a régua mede o que diz medir, e a escolha do número de repetições e do bloco do
intervalo de confiança (IC) da latência. O critério de cada um (e o limite da meia-largura do IC) foi **escrito antes
do dado** na decisão 182 e aprovado na 184. Cada célula roda num **processo novo**, num escopo `systemd-run --user
--scope`, com o worker no núcleo 2 e o medidor de memória (nos experimentos "custo do medidor" e "pico amostrado ×
contador") no núcleo 1; a ordem das células é sorteada (semente 42) e fica em `ordem.json`. O código só **mede** no
rasp: a análise (cerca de 4 minutos, por causa do bootstrap) roda no PC.

**Nomes antigos:** os comandos de 2026-11-15 foram rodados com `v1`, `v2`, `v3`, `v4`, `v5` e `calibrate`; hoje são
`mesmo-vs-novo-processo`, `custo-do-medidor`, `pico-amostrado-vs-contador`, `zerar-contador-de-pico`, `svm-1-vs-4-threads` e
`repeticoes-para-ic`. Os arquivos brutos no PC foram renomeados da mesma forma (`v5__B1__T4__r1` virou
`svm_1_vs_4_threads__lote1__threads4__rep1`). A tabela completa está no README de
`analises-pi/validacao-do-metodo-de-medicao-2026-11-15/`.

- **Código:** `edge/src/edge_bench/validation.py` (testes em `edge/tests/test_validation.py`).
- **Pré-requisitos:** os da entrada 10 (controlador `memory`, PSI, kernel >= 6.12) e a condição de referência
  (`platform_setup.sh apply`). O comando **recusa começar** se algum núcleo não estiver em `performance`
  (`--skip-platform-check` só para testar fora do rasp).
- **Comandos** (terminal `PI-1`, em `~/mqtt-dos-edge`; um experimento por vez, cada um com `--no-analyze`):

  ```bash
  uv run --package edge-bench python -m edge_bench.validation zerar-contador-de-pico --no-analyze      # segundos
  uv run --package edge-bench python -m edge_bench.validation repeticoes-para-ic --no-analyze          # 10 processos x 10.000 chamadas, árvore e Random Forest
  uv run --package edge-bench python -m edge_bench.validation mesmo-vs-novo-processo --no-analyze      # árvore e Random Forest
  uv run --package edge-bench python -m edge_bench.validation custo-do-medidor --no-analyze            # 10 blocos, com e sem medidor
  uv run --package edge-bench python -m edge_bench.validation pico-amostrado-vs-contador --no-analyze  # 3 rajadas da Random Forest
  uv run --package edge-bench python -m edge_bench.validation svm-1-vs-4-threads --no-analyze          # SVM com 1 e 4 threads
  uv run --package edge-bench python -m edge_bench.validation analyze                                  # (no PC) tabela de decisões
  ```

  Opções: `--out` (`outputs/device/validation`), `--configs-dir` (`outputs/paper_protocol/pi/configs`),
  `--worker-cpus` (2; "SVM com 1 × 4 threads" usa sempre 0-3), `--sampler-cpu` (1), `--interval` (1 s), `--no-scope`,
  `--config` (repetições para o IC; repetível; padrão árvore e Random Forest), `--n-calls`, `--warmup`,
  `--rounds` (mesmo vs novo), `--blocks` (custo do medidor), `--processes` (pico amostrado e repetições para o IC),
  `--reps` (SVM) e `--first` (repetições para o IC: `--first 11` numera a coleta extra de mais 10 processos). Os
  padrões são os da decisão 182.
- **Retomar e refazer:** uma célula **válida** já gravada não se repete (pode-se relançar o mesmo comando depois de uma
  queda). Uma célula que falhou ou foi descartada (`throttled` mudou ou com bit de "agora" ligado) vira
  `<rótulo>.invalida.json` e é refeita **uma vez**, no fim do plano.
- **Saídas** (por célula, em `outputs/device/validation/`): `<rótulo>.npy` (durações em ns, laços x chamadas),
  `<rótulo>.result.json` (o que o filho mediu: `threadpool_info`, relógios, pico), `<rótulo>.cell.json` (comando,
  sensores antes e depois, `throttled`, validade), `<rótulo>.resources.ndjson` (o medidor de memória) e
  `<rótulo>.log`. Da análise: `decisions.csv` (uma linha por resultado, com o limite e o efeito no protocolo) e
  `resumo.json` (todos os números, inclusive a repetição necessária por bloco e por R), lidos pela seção 11 do
  `experiments.ipynb`.
- **O que cada um mede:**
  - **Zerar o contador de pico:** aloca 100 MiB, libera, zera o `memory.peak` pelo **mesmo descritor**, aloca 30 MiB;
    cinco conferências. Também lê o pico por um descritor novo (informativo).
  - **Repetições para o IC** (árvore e Random Forest, cada uma com seus 10 processos): autocorrelação, `l_acf`, `n`
    efetivo, meia-largura do IC95% do p95 (união do bootstrap com o IC-t) por bloco de {10, 25, 50, 100, 200} e por R
    de {3, 4, 5, 6, 8, 10}.
  - **Mesmo processo × processo novo:** 2 rodadas de 1 processo com 5 laços seguidos e 5 processos novos, em ordem sorteada.
  - **Custo do medidor:** 10 blocos de (com medidor, sem medidor), 10.000 chamadas da árvore.
  - **Pico amostrado × contador:** 3 rajadas de 10.000 chamadas B = 1 da Random Forest, com o `memory.peak` zerado antes e lido depois.
  - **SVM com 1 × 4 threads:** `LowVariance__SVM`, B = 1 e B = 1.024, 1 e 4 threads, 5 processos por braço, núcleos 0 a 3.
- **O que NÃO cobre:** estresse (as repetições valem para o regime isolado), outros modelos além dos citados, rede e HTTP.
  **"Pico amostrado × contador" só discrimina se o pico variar durante a rajada:** o `resumo.json` traz a primeira
  amostra da janela, e se ela for igual ao pico o teste passa sem ter testado nada; esse caso é dito, não escondido.
- **Execuções no PC (teste, sem valor):** 2026-11-15, árvore e Random Forest com 1.500 a 10.000 chamadas, escopo e
  medidor reais; os números do PC não entram em nenhuma tabela.
- **Execuções no rasp:** 2026-11-15, na condição de referência (`apply`, governor `performance`, desktop desligado), por SSH
  pelo Tailscale. **88 células válidas, nenhuma descartada, `throttled` sempre `0x0`**; a placa ficou entre 54,0 e 77,4 °C
  (a regra de 55 °C de temperatura inicial foi relaxada para esta bateria, decisão 184). Soma dos tempos das células,
  medida: 106,1 min (repetições para o IC 45,9; mesmo vs novo 20,0; SVM 14,9; custo do medidor 13,4; pico amostrado 11,8;
  zerar o contador 0,1). A análise no PC levou 4 min 6 s. Antes dos comandos, `host_survey.sh` gravou `host.txt`.
  Resultados e figuras em `analises-pi/validacao-do-metodo-de-medicao-2026-11-15/`.

### 12. Rodada final sem estresse: latência em processo, latência via HTTP em loopback e memória (`edge_bench.isolated_round`, `run_isolated_round.sh`)

A bateria que gera os números de latência e memória para o Pareto, **só no regime isolado** (sem estresse, sem MQTT),
com o método validado na entrada 11: cada célula é um **processo novo** num escopo `systemd-run --user --scope`, 1
thread, ordem sorteada (semente 42), **R = 6 processos por configuração** e IC (intervalo de confiança) do p95 com
**bloco de 29** chamadas (decisões 187 e 188). As configurações são as 7 com seletor LowVariance (DecisionTree, LDA,
GradientBoosting, GaussianNB, QDA, SVM, RandomForest), lidas do **bundle** (`outputs/paper_protocol/pi/bundle/configs/`).
O código só **mede** no rasp; a análise (bootstrap) roda no PC.

- **Código:** `edge/src/edge_bench/isolated_round.py` (testes em `edge/tests/test_isolated_round.py`) e
  `edge/scripts/run_isolated_round.sh`, que roda as três partes em sequência com `--no-analyze`. O executor de células
  (escopo, núcleos, `throttled`, segunda passada) é o de `edge_bench.validation`.
- **As três partes** (cada uma com seu subcomando, sua pasta e sua `ordem.json`):

  | Parte (subcomando; pasta) | O que mede | Por processo | Núcleos |
  |---|---|---|---|
  | Latência em processo (`latencia-em-processo`; `latencia_em_processo/`) | duração de cada `predict` de 1 linha, **sem o medidor de memória** | 200 de aquecimento + 10.000 chamadas | worker no 2 |
  | Latência via HTTP em loopback (`latencia-http-loopback`; `latencia_http_loopback/`) | duração de cada `POST /predict` binário de 1 linha, do envio até a resposta lida, um pedido por vez numa conexão persistente; um **servidor novo** por processo, e as predições recebidas são conferidas contra as do treino | 200 + 10.000 | servidor no 2, cliente no 3 |
  | Memória (`memoria`; `memoria/`) | PSS, USS e pico do `memory.peak` (zerado pelo **mesmo descritor** depois do aquecimento, lido depois das chamadas), também do **modelo nulo**; o medidor de memória (núcleo 1, 1 s) amostra ao lado só como conferência | 200 + 2.000 | worker no 2, medidor no 1 |

  Ficam 42 células em cada parte de latência e 48 na de memória (7 configurações e o modelo nulo × 6).
- **Rótulos:** `latencia_em_processo__LowVariance-RandomForest__processo03`,
  `latencia_http_loopback__LowVariance-SVM__processo01`, `memoria__modelo-nulo__processo06`.
- **Comandos:**

  ```bash
  nohup edge/scripts/run_isolated_round.sh > outputs/device/rodada_final_sem_estresse.log 2>&1 &   # no rasp, as três partes
  uv run --package edge-bench python -m edge_bench.isolated_round latencia-em-processo --no-analyze  # no rasp, uma parte só
  uv run --package edge-bench python -m edge_bench.isolated_round analyze --out outputs/paper_protocol/device/rodada_final_sem_estresse  # no PC
  ```

  Variáveis do script: `OUT` (`outputs/device/rodada_final_sem_estresse`), `PARTS` (as três, na ordem em que rodam) e
  `EXTRA` (opções passadas a todas as partes). Opções dos subcomandos: `--bundle`, `--out`, `--config` (repetível),
  `--processes` (6), `--n-calls` (10.000 nas latências, 2.000 na memória), `--warmup` (200), `--worker-cpus` (2; na parte
  HTTP é o núcleo do servidor), `--client-cpu` (3) e `--port` (8768) na parte HTTP, `--sampler-cpu` (1) e `--interval`
  (1 s) na memória, `--no-scope`, `--skip-platform-check` (só fora do rasp) e `--no-analyze`. O `analyze` aceita
  `--block` (29) e `--n-boot` (2.000).
- **Pré-requisitos:** os da entrada 10 (controlador `memory`, kernel >= 6.12) e a condição de referência
  (`platform_setup.sh apply`); cada parte **recusa começar** se algum núcleo não estiver em `performance`.
- **Retomar e refazer:** relançar o mesmo comando retoma de onde parou (uma célula válida não se repete). Uma célula que
  falhou ou foi descartada (`throttled` mudou ou com algum dos 4 bits baixos ligado) vira `<rótulo>.invalida.json` e é
  refeita **uma vez**, no fim da parte. A temperatura é registrada e não descarta nada (decisão 184).
- **Saídas no rasp** (`outputs/device/rodada_final_sem_estresse/`): `host.txt` (`host_survey.sh`, uma vez); por parte,
  `ordem.json`, `plataforma.json` e, por célula, `<rótulo>.cell.json` (sensores antes e depois, `throttled`, validade,
  segundos), `<rótulo>.result.json`, `<rótulo>.log` e, nas latências, `<rótulo>.npy` (durações em ns, 1 × 10.000); na
  memória, `<rótulo>.resources.ndjson` (o medidor).
- **Saídas da análise no PC** (na mesma pasta): `latencia_em_processo_por_configuracao.csv` e
  `latencia_http_loopback_por_configuracao.csv` (estimativa, IC95% e meia-largura de p50, p95, p99 e média; no p95, a
  união do bootstrap de dois níveis com o IC-t dos p95 por processo; a coluna `p95_dentro_do_limite` confere a
  meia-largura contra 1,0%), os `*_por_processo.csv` (percentis, temperatura, `throttled` e segundos de cada processo),
  `memoria_por_configuracao.csv` (mediana e amplitude entre processos do PSS, do ΔPSS, do pico e do Δpico; maior lacuna
  entre o pico do contador e o máximo amostrado), `memoria_por_processo.csv` e `resumo.json`. ΔPSS e Δpico de cada
  processo = o valor dele menos a **mediana do modelo nulo**.
- **O que NÃO cobre:** estresse e MQTT (ticket 20); os 4 modelos com seletor MutualInformation; lotes maiores que 1
  linha; `/ping`, `/predict-json` e os canários (medidos na entrada 9). O bloco de 29 foi calibrado **em processo**; no
  HTTP ele é reusado sem calibração própria, e a meia-largura é conferida depois.
- **Se alguma configuração passar de 1,0%** na meia-largura do p95: não se ajusta nada em silêncio; a autora decide (decisão
  nova) se coleta mais processos só para ela, com `--config <ela> --processes <R maior>` (as células já feitas não se
  repetem; as novas recebem os números seguintes).
- **Estimativa de duração (conta minha, não medida):** latência em processo ~55 min (as 7 configurações somam ≈ 54 ms
  por chamada em processo, × 10.200 × 6); via HTTP ~80 min (a bateria HTTP de 13/11 levou 63 min para 35 execuções de
  três endpoints); memória ~12 min (≈ 54 ms × 2.200 × 6, mais o modelo nulo); e o início dos 132 processos (carregar o
  modelo; o servidor ainda confere o bundle), uns 15 a 30 min. Total de **2,5 a 3 h**.
- **Execuções no PC (teste, sem valor):** 2026-11-15, árvore e Random Forest, 2 processos, 100 a 300 chamadas, as três
  partes pelo script e pela CLI, com escopo `systemd-run` e medidor reais; a trava de `performance` recusou começar no
  PC (governor `powersave`), como esperado. Nenhum número do PC entra em tabela.
- **Execuções no rasp:** 2026-11-15 às 23:04 até 2026-11-16 às 01:42, na condição de referência, por SSH pelo Tailscale,
  com o teste curto antes. **132 células válidas, nenhuma descartada, `throttled` sempre `0x0`**; temperatura de 62,8 a
  73,5 °C nas latências. Soma dos tempos das células, medida: latência em processo 56,9 min e via HTTP 85,3 min (as
  estimativas eram 55 e 80). Dados brutos no PC em `outputs/paper_protocol/device/rodada_final_sem_estresse/`, analisados
  no PC com `analyze`. Na conferência contra 1,0%, só a RandomForest em processo passou (meia-largura de 1,14%).
  **2026-11-16, coleta extra (decisão 189):** mais 4 processos da RandomForest em processo (`--config
  LowVariance__RandomForest --processes 10`), log em `outputs/device/rodada_final_randomforest_mais_4_processos.log`;
  a `ordem.json` de antes foi guardada em `ordem_rodada_com_6_processos.json`. 4 células válidas (235 a 241 s cada,
  `throttled` `0x0`); com R = 10 a meia-largura do p95 caiu para 0,92%.

#### Roteiro para a autora (PC e rasp)

Dois terminais: `PC` (em `/home/william/Projetos/mqtt-dos-edge`) e `PI-1` (`ssh larces@100.97.210.57`, em
`~/mqtt-dos-edge`). A rodada roda com `nohup`, então continua se o SSH cair.

1. No **PC**, levar o código novo (`edge/` inteiro: `validation.py` mudou numa linha e há módulo e script novos; sem
   dependência nova, não precisa de `uv sync`):

   ```bash
   rsync -av --exclude __pycache__ edge larces@100.97.210.57:~/mqtt-dos-edge/
   ```

2. No `PI-1`, conferir que o código chegou, que o bundle tem as 7 configurações e que nada roda ao lado; depois preparar a
   condição de referência:

   ```bash
   cd ~/mqtt-dos-edge
   ls edge/src/edge_bench/isolated_round.py edge/scripts/run_isolated_round.sh
   ls outputs/paper_protocol/pi/bundle/configs | grep -c LowVariance          # 7
   pgrep -fa 'uvicorn|edge_bench' || echo "nada rodando ao lado"
   edge/scripts/platform_setup.sh apply
   vcgencmd get_throttled; vcgencmd measure_temp
   ```

   Esperado: `nada rodando ao lado`, os quatro núcleos em `performance`, os IRQs de rede no núcleo 0, `lightdm=inactive`
   e `throttled=0x0`.

3. No `PI-1`, **teste curto** (árvore, 2 processos, 200 chamadas, as três partes; uns 2 a 3 minutos, estimativa; não é
   resultado, fica numa pasta à parte):

   ```bash
   OUT=outputs/device/rodada_final_sem_estresse_teste \
     EXTRA="--config LowVariance__DecisionTree --processes 2 --n-calls 200 --warmup 20" \
     edge/scripts/run_isolated_round.sh
   ```

   Devem sair 2 + 2 + 4 linhas `ok` e a linha `fim=`. Se aparecer `DESCARTADA` ou `falhou`, cole a saída e o
   `<rótulo>.log` da célula **antes** de lançar a rodada.

4. No `PI-1`, lançar a rodada e acompanhar:

   ```bash
   nohup edge/scripts/run_isolated_round.sh > outputs/device/rodada_final_sem_estresse.log 2>&1 &
   tail -f outputs/device/rodada_final_sem_estresse.log     # Ctrl+C sai do tail e não para a rodada
   ```

   Cada célula escreve `[passada:n/total] <rótulo> ok <segundos> s <temperatura> °C`. O fim é a linha `fim=`.
   Se a rodada parar no meio (queda de energia, por exemplo), relance o mesmo comando `nohup`: ela retoma.

5. Depois de `fim=`, no `PI-1`, devolver o estado de antes:

   ```bash
   vcgencmd get_throttled; vcgencmd measure_temp
   edge/scripts/platform_setup.sh restore
   ```

6. No **PC**, trazer os dados (sem `--delete`) e analisar (uns minutos de bootstrap, estimativa):

   ```bash
   rsync -av larces@100.97.210.57:~/mqtt-dos-edge/outputs/device /home/william/Projetos/mqtt-dos-edge/outputs/paper_protocol/
   uv run --package edge-bench python -m edge_bench.isolated_round analyze --out outputs/paper_protocol/device/rodada_final_sem_estresse
   ```

   A análise imprime uma linha por configuração e parte (p95, IC95%, meia-largura e se ela cabe em 1,0%; ΔPSS e pico).

- **Se precisar parar a rodada:** `pkill -f run_isolated_round.sh; pkill -f edge_bench.isolated_round; pkill -f 'edge_bench.validation child'; pkill -f 'uvicorn --factory edge_bench.api'`, e depois o `restore`.

### 13. Matriz de estresse: verificação de manipulação, níveis de carga, perfis de dispositivo, lotes e capacidade (`edge_bench.matrix`, `run_matrix.sh`)

A bateria do ticket 20 (decisão 191): a latência de cada modelo sob **carga concorrente** e sob **perfis de dispositivo**,
a varredura de lote e a **capacidade** em loop aberto. Usa o mesmo executor de células da entrada 11: processo novo
num escopo `systemd-run --user --scope`, 1 thread, ordem sorteada (semente 42). Também valem R = 6 e o bloco de 29 nas
latências. As 7 configurações LowVariance são lidas do **bundle**. O código só **mede** no rasp; a análise roda no PC.

- **Código:** `edge/src/edge_bench/matrix.py` (orquestrador, filhos, descarte e análise), `stress.py` (níveis e perfis
  declarados uma vez, estressores e publicador MQTT) e `loadgen.py` (loop aberto, fila e capacidade); testes em
  `edge/tests/test_matrix.py` e `test_loadgen.py`; `edge/scripts/run_matrix.sh` roda as partes em sequência com
  `--no-analyze`.
- **As seis partes** (subcomando; pasta), na ordem do script:

  | Parte | O que mede | Por processo | R |
  |---|---|---|---|
  | `verificacao-de-manipulacao` (`verificacao_de_manipulacao/`) | os dois canários em cada um dos 7 níveis; confere a ordem nos 5 sem MQTT e grava `verificacao_de_manipulacao.json`; **se não passar, o script para** | 200 chamadas de cada canário | 3 |
  | `niveis-de-carga` (`niveis_de_carga/`) | latência B = 1 de cada modelo em cada nível, perfil sem limite | 200 + 10.000 chamadas, 25 de cada canário antes e depois | 6 |
  | `perfis-de-dispositivo` (`perfis_de_dispositivo/`) | latência B = 1 de cada modelo em cada perfil (e a referência sem limite), sem carga | idem | 6 |
  | `lotes-sem-carga` (`lotes_sem_carga/`) | latência com B = 32, 1.024 e 18.925, sem carga e sem limite | 2.000, 200 e 20 chamadas | 6 |
  | `capacidade-em-processo` (`capacidade_em_processo/`) | varredura de taxa em loop aberto chamando o modelo direto | janelas de 10 s, 12 taxas de 10 a 20.000/s e 5 refinos | 3 |
  | `capacidade-http-loopback` (`capacidade_http_loopback/`) | a mesma varredura via `POST /predict` (servidor novo no núcleo 2, cliente com 32 conexões no núcleo 3) | idem | 3 |

- **Níveis** (nos núcleos 0 e 3): `sem-carga`; `cpu-dois-nucleos-50pct`; `cpu-dois-nucleos-100pct`;
  `cpu-100pct-e-mqtt-130-msg-s` e `cpu-100pct-e-mqtt-2000-msg-s` (mais `mosquitto -p 18830` e o publicador
  `python -m edge_bench.stress publish`); `cpu-100pct-e-1536-mib-ocupados`; `cpu-ram-banda-de-memoria-e-cartao`. **Perfis**
  (propriedades do escopo): `sem-limite`; `um-nucleo-1024-mib` (`MemoryMax=1024M`); `meio-nucleo-512-mib`
  (`CPUQuota=50%`, `MemoryMax=512M`); `um-quinto-de-nucleo-256-mib` (`CPUQuota=20%`, `MemoryMax=256M`).
- **Rótulos:** `niveis_de_carga__LowVariance-SVM__cpu-dois-nucleos-100pct__sem-limite__lote1__processo03`,
  `verificacao_de_manipulacao__sem-carga__processo01`, `capacidade_http_loopback__LowVariance-LDA__processo02`.
- **Comandos:**

  ```bash
  nohup edge/scripts/run_matrix.sh > outputs/device/matriz_de_estresse.log 2>&1 &                 # no rasp, as seis partes
  PARTS="niveis-de-carga" nohup edge/scripts/run_matrix.sh > outputs/device/matriz_niveis.log 2>&1 &   # no rasp, uma parte
  uv run --package edge-bench python -m edge_bench.matrix analyze --out outputs/paper_protocol/device/matriz_de_estresse  # no PC
  ```

  Variáveis do script: `OUT` (`outputs/device/matriz_de_estresse`), `PARTS` e `EXTRA`. Opções: `--bundle`, `--out`,
  `--config` (repetível), `--processes`, `--worker-cpus` (2), `--stress-cpus` (`0,3`), `--mqtt-port` (18830), `--settle`
  (5 s), `--no-scope`, `--skip-platform-check` (só fora do rasp), `--no-analyze`; nos níveis e perfis, `--n-calls`,
  `--warmup`, `--level`/`--profile` (repetíveis) e `--skip-manipulation-check` (usar é decisão nova); na verificação,
  `--calls`; na capacidade, `--window`, `--rate-min`, `--rate-max`, `--rate-points`, `--refine-steps`, `--arrivals`
  (`constante` ou `poisson`) e, via HTTP, `--client-cpu` (3), `--port` (8769) e `--connections` (32).
- **Pré-requisitos:** os da entrada 10 e a condição de referência (`platform_setup.sh apply`); **`stress-ng` e
  `mosquitto`** instalados, com o serviço `mosquitto` do sistema parado; o controlador **`cpu`** delegado ao usuário (as
  cotas dos perfis dependem dele; a parte recusa começar sem ele).
- **Descarte por regime** (decisão 191): **sem carga e sem limite**, a célula é descartada por uma falta de página
  maior no laço medido ou por throttling. **Nas outras**, esses dois viram colunas de resposta. A subtensão descarta
  sempre. A temperatura é só registrada. Uma célula descartada ou que falhou vira `<rótulo>.invalida.json` e é refeita
  **uma vez**, no fim da parte. Um processo que morre duas vezes num perfil entra como `processos_que_nao_terminaram`.
- **Saídas no rasp** (`outputs/device/matriz_de_estresse/`): `host.txt`; `verificacao_de_manipulacao.json`; por parte,
  `ordem.json`, `plataforma.json`, `estressores/` (logs da última célula) e, por célula, `<rótulo>.cell.json` (sensores,
  hora de início, validade, motivo, estressores vivos no fim, taxa MQTT obtida), `<rótulo>.result.json` (canários, faltas
  de página; na capacidade, a curva) e, nas latências, `<rótulo>.npy` (durações em ns).
- **Saídas da análise no PC:** `<parte>_por_condicao.csv` e `<parte>_por_processo.csv` nas três partes de latência (IC
  do p50, p95, p99 e média; conferência da meia-largura do p95 contra 1,0%; `degradacao_p95` com IC95%; razões dos
  canários; faltas de página, throttling e temperatura); `deriva_termica.csv`; `capacidade_*_por_configuracao.csv`
  (mediana, mínimo e máximo, contra 2.035 e a faixa de 1.611 a 2.761) e `capacidade_*_curva.csv` (uma linha por taxa:
  chegadas, concluídos, vazão, crescimento da fila, fila estável, percentis do tempo de resposta e, via HTTP, atraso do
  cliente); `resumo.json`.
- **O que NÃO cobre:** o fatorial completo (só um fator por vez); a memória sob estresse; os 4 modelos com seletor
  MutualInformation; a figura de capacidade (sai depois, com os dados, numa pasta de `analises-pi/`).
- **Estimativa de duração (conta minha, não medida):** verificação de alguns minutos; níveis ~6,5 h sem contar a
  lentidão sob carga; perfis ~8,5 h; capacidade ~2 h nos dois modos (cada varredura levou ~3 min no PC); a varredura de
  lote não foi estimada. Dá para dividir em noites com `PARTS`.
- **Execuções no PC (teste, sem valor):** 2026-11-17, árvore, 1 processo, `lotes-sem-carga`, `capacidade-em-processo` e
  `capacidade-http-loopback` pelo script, com escopo `systemd-run` real; as três terminaram `ok`. A
  `verificacao-de-manipulacao` recusou começar sem `stress-ng` e `mosquitto`, como esperado. Nenhum número do PC entra
  em tabela.
- **Execuções no rasp:** 2026-11-18, só a `verificacao-de-manipulacao`, sem ventoinha, com `platform_setup.sh apply`
  (um `apply` anterior sem `restore` fez o primeiro `apply` recusar; resolvido com `restore` e `apply`).
  (1) Teste com árvore e 1 processo por nível (`matriz_de_estresse_teste/`), 00:30: `passou = False`. O canário de
  memória passou (último nível 1,67× o sem carga); o de CPU ficou plano (0,95 a 0,96 nos níveis com carga) e o
  processo do `sem-carga` caiu entre os mais lentos (~4,7% acima dos outros), quebrando a ordem relaxada: variação
  entre processos, não efeito da carga. (2) Verificação real, 3 processos por nível (`matriz_de_estresse/`), 00:35:
  `passou = False`. A placa foi de 65 a 84,2 °C; a partir da 6ª célula o `throttled` passou a `0x80000`, e várias
  células terminaram com `0x80008` ou `0xe0008` (limite de temperatura ativo; frequência reduzida pelo firmware),
  sem subtensão. O canário de CPU subiu nas células quentes (1,09 em `cpu-dois-nucleos-100pct`, 1,02 em
  `cpu-100pct-e-1536-mib-ocupados`, 1,15 no último) e quebrou a ordem; o de memória passou de novo (1,64). Causa: 3
  núcleos a 100% (2 do estressor e 1 do processo medido) em 1,8 GHz fixos, células emendadas e nenhuma ventoinha.
  Os bits 16 a 19 do `throttled` só zeram com reboot, então depois da primeira ocorrência a regra "ligou durante a
  célula" fica cega. **Nenhuma célula de modelo rodou;** a solução (resfriamento ou pausa entre células) espera
  decisão da autora. Antes da próxima tentativa: reboot e renomear `matriz_de_estresse/` para não reaproveitar as
  células desta.

#### Roteiro para a autora (PC e rasp)

Dois terminais: `PC` (em `/home/william/Projects/mqtt-dos-edge`) e `PI-1` (`ssh larces@100.97.210.57`, em
`~/mqtt-dos-edge`). As partes rodam com `nohup`, então continuam se o SSH cair.

1. No **PC**, levar o código novo (`edge/` inteiro; sem dependência Python nova, não precisa de `uv sync`):

   ```bash
   rsync -av --exclude __pycache__ edge larces@100.97.210.57:~/mqtt-dos-edge/
   ```

2. No `PI-1`, instalar as ferramentas dos estressores, parar o broker do sistema e conferir o controlador `cpu`:

   ```bash
   sudo apt install -y stress-ng mosquitto
   sudo systemctl disable --now mosquitto
   cat /sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/cgroup.controllers   # precisa ter "cpu" e "memory"
   ```

   Se faltar `cpu`, pare e cole a saída: delegar o controlador é uma mudança no rasp que pede decisão.

3. No `PI-1`, a condição de referência, como na entrada 12:

   ```bash
   cd ~/mqtt-dos-edge
   pgrep -fa 'uvicorn|edge_bench|stress-ng|mosquitto' || echo "nada rodando ao lado"
   edge/scripts/platform_setup.sh apply
   vcgencmd get_throttled; vcgencmd measure_temp
   ```

4. No `PI-1`, **teste curto** (árvore, 1 processo, poucas chamadas, todas as partes; não é resultado, fica numa pasta à
   parte):

   ```bash
   OUT=outputs/device/matriz_de_estresse_teste \
     EXTRA="--config LowVariance__DecisionTree --processes 1" \
     PARTS="verificacao-de-manipulacao" edge/scripts/run_matrix.sh
   OUT=outputs/device/matriz_de_estresse_teste \
     EXTRA="--config LowVariance__DecisionTree --processes 1 --n-calls 200 --warmup 20" \
     PARTS="niveis-de-carga perfis-de-dispositivo" edge/scripts/run_matrix.sh
   OUT=outputs/device/matriz_de_estresse_teste \
     EXTRA="--config LowVariance__DecisionTree --processes 1 --window 2 --rate-points 4 --refine-steps 1" \
     PARTS="capacidade-em-processo capacidade-http-loopback" edge/scripts/run_matrix.sh
   ```

   Esperado: a linha `verificação de manipulação: passou = True` e só `ok` nas células. Se a verificação não passar
   ou aparecer `DESCARTADA`/`falhou`, cole a saída, o `verificacao_de_manipulacao.json` e o `<rótulo>.log` antes de seguir.

5. No `PI-1`, lançar a matriz (ou uma parte por noite, com `PARTS`) e acompanhar:

   ```bash
   nohup edge/scripts/run_matrix.sh > outputs/device/matriz_de_estresse.log 2>&1 &
   tail -f outputs/device/matriz_de_estresse.log     # Ctrl+C sai do tail e não para a matriz
   ```

   Relançar o mesmo comando depois de uma queda retoma de onde parou.

6. Depois de `fim=`, no `PI-1`: `vcgencmd get_throttled; vcgencmd measure_temp; edge/scripts/platform_setup.sh restore`.

7. No **PC**, trazer os dados (sem `--delete`) e analisar:

   ```bash
   rsync -av larces@100.97.210.57:~/mqtt-dos-edge/outputs/device /home/william/Projects/mqtt-dos-edge/outputs/paper_protocol/
   uv run --package edge-bench python -m edge_bench.matrix analyze --out outputs/paper_protocol/device/matriz_de_estresse
   ```

- **Se precisar parar:** `pkill -f run_matrix.sh; pkill -f 'edge_bench.matrix'; pkill -f 'uvicorn --factory edge_bench.api'; pkill stress-ng; pkill -f 'mosquitto -p 18830'; pkill -f 'edge_bench.stress publish'`, e depois o `restore`.

#### Rodar sem ninguém olhando (2026-11-18, ainda não executado)

Três coisas que o `nohup` não resolve e que precisam ser conferidas antes de deixar a matriz rodando com o SSH fechado:

- **Linger do usuário.** Cada célula roda em `systemd-run --user --scope`, que depende do systemd do usuário. Sem linger,
  ele pode ser encerrado quando o último SSH fecha, e daí em diante todas as células falham. Conferir com
  `loginctl show-user larces -p Linger`; se der `Linger=no`, `sudo loginctl enable-linger larces` (mudança permanente
  no rasp, decisão da autora).
- **`/usr/sbin` no PATH.** O Debian instala o `mosquitto` em `/usr/sbin`, que pode não estar no PATH de um usuário
  comum; aí a matriz recusa começar ("faltam ferramentas no PATH"). Os comandos abaixo acrescentam `/usr/sbin`.
- **`sudo` sem terminal.** O `platform_setup.sh apply` usa `sudo`; num `ssh` com comando, só funciona com `ssh -t`.

Teste de desconexão (com o teste curto do passo 4, numa pasta à parte): lançar com `nohup`, fechar o SSH na hora,
voltar em ~10 min e conferir que o log termina em `fim=` sem `falhou`.

Lançar de qualquer máquina com acesso SSH ao rasp, com as partes na ordem pedida (a verificação de manipulação vem
antes e, se não passar, nada é medido; relançar o mesmo comando retoma de onde parou). O comando recusa se a matriz já
estiver rodando e, se `platform_before.txt` existir (um `apply` sem `restore`, ou um relançamento depois de queda ou
reboot), faz `restore` e `apply` de novo, porque o `apply` sozinho recusa quando o arquivo existe:

```bash
ssh -t larces@100.97.210.57 'cd ~/mqtt-dos-edge && if pgrep -f edge_bench.matrix > /dev/null; then echo "a matriz já está rodando"; exit 1; fi; { [ ! -e outputs/device/platform_before.txt ] || edge/scripts/platform_setup.sh restore; } && edge/scripts/platform_setup.sh apply && PARTS="verificacao-de-manipulacao niveis-de-carga perfis-de-dispositivo" setsid nohup bash -lc "PATH=\$PATH:/usr/sbin edge/scripts/run_matrix.sh" > outputs/device/matriz_de_estresse.log 2>&1 < /dev/null & sleep 5; tail -3 outputs/device/matriz_de_estresse.log'
ssh larces@100.97.210.57 'tail -5 ~/mqtt-dos-edge/outputs/device/matriz_de_estresse.log; vcgencmd measure_temp; vcgencmd get_throttled'   # acompanhar
```

#### Roteiro curto: só lotes e capacidade, sem estresse (2026-11-22; executado em 2026-11-24)

As duas partes que não sobem estressor (um núcleo ocupado, como na rodada final da entrada 12). Não precisam de
`stress-ng`, `mosquitto`, controlador `cpu` nem da verificação de manipulação. Pasta nova, separada da matriz de 18/11.
Lotes: as 7 configurações, R = 6 (126 células). Capacidade em processo: só árvore, Gradient Boosting e LDA, R = 3
(9 células). Estimativa (conta minha, não medida): ~1 h de lotes (2/3 no SVM) e ~25 min de capacidade.

```bash
# PC
rsync -av --exclude __pycache__ edge larces@100.97.210.57:~/mqtt-dos-edge/
# rasp: reboot antes, para zerar os bits de throttling que só o reboot limpa (18/11)
sudo reboot
# rasp, depois do reboot
cd ~/mqtt-dos-edge
pgrep -fa 'uvicorn|edge_bench|stress-ng|mosquitto' || echo "nada rodando ao lado"
vcgencmd get_throttled; vcgencmd measure_temp          # esperado throttled=0x0
{ [ ! -e outputs/device/platform_before.txt ] || edge/scripts/platform_setup.sh restore; } && edge/scripts/platform_setup.sh apply
nohup bash -c 'export OUT=outputs/device/lotes_e_capacidade_sem_estresse
PARTS=lotes-sem-carga edge/scripts/run_matrix.sh &&
PARTS=capacidade-em-processo EXTRA="--config LowVariance__DecisionTree --config LowVariance__GradientBoosting --config LowVariance__LDA" edge/scripts/run_matrix.sh' \
  > outputs/device/lotes_e_capacidade_sem_estresse.log 2>&1 &
tail -f outputs/device/lotes_e_capacidade_sem_estresse.log
# rasp, depois do segundo fim=
vcgencmd get_throttled; vcgencmd measure_temp; edge/scripts/platform_setup.sh restore
# PC
rsync -av larces@100.97.210.57:~/mqtt-dos-edge/outputs/device/lotes_e_capacidade_sem_estresse outputs/paper_protocol/device/
uv run --package edge-bench python -m edge_bench.matrix analyze --out outputs/paper_protocol/device/lotes_e_capacidade_sem_estresse
```

- **Execução no rasp:** 2026-11-24 (decisão 192), pelo SSH, depois de reboot e `apply`. Lotes das 21:47 às 22:50 (126
  células válidas), capacidade das 22:50 às 23:08 (9 válidas); nenhuma descartada, nenhum throttling, temperatura antes
  das células de 57 a 77 °C. Análise no PC e tabelas e figuras em
  `analises-pi/lotes-e-capacidade-sem-estresse-2026-11-24/` (`gerar_tabelas_e_figuras.py`, decisão 193).
- **Complemento (decisão 196, executado em 26 e 27/11):** R = 30 nas 9 condições acima de 1% e a capacidade com o Pipeline
  dos outros 4 modelos, na mesma pasta (`outputs/device/lotes_e_capacidade_sem_estresse/`). Rodar de novo com
  `--processes 30` só mede os processos que faltam (as células válidas já gravadas são puladas; conferido no PC em
  2026-11-26). Antes, copiar `ordem.json` de cada parte para `ordem_2026-11-24.json`, porque cada lançamento o reescreve.
  O comando está na entrada 14 (rodada conjunta com o preditor direto dos 5 modelos).

#### Roteiro do estresse em etapas, com espera de resfriamento (decisões 197 e 198; 2026-12-01, etapa 0 executada)

`--cool-to` (°C) e `--cool-max-wait` (s, padrão 600) fazem o executor esperar o chip esfriar antes de subir os
estressores de cada célula, e gravam a espera em cada `.cell.json`. Sem `--cool-to`, nada muda. Alvo de 65 °C e teto
de 600 s, fixados pela etapa 0 (decisão 198).

- **Etapa 0, medir o resfriamento (~17 min):** depois de `apply`, 5 min parado, 2 min com 3 núcleos a 100% (núcleos 0,
  2 e 3, como na verificação de 18/11) e 10 min esfriando, uma leitura a cada 10 s em
  `outputs/device/resfriamento_do_rasp.csv`:

  ```bash
  L=outputs/device/resfriamento_do_rasp.csv; echo "segundos,fase,temperatura_c,throttled" > $L
  medir() { for i in $(seq $2); do echo "$SECONDS,$1,$(vcgencmd measure_temp | tr -dc '0-9.'),$(vcgencmd get_throttled | cut -d= -f2)" | tee -a $L; sleep 10; done; }
  SECONDS=0; medir parado 30
  taskset -c 0,2,3 stress-ng --cpu 3 --timeout 120s > /dev/null & medir aquecendo 12; wait
  medir esfriando 60
  ```

- **Etapa 1, verificação de manipulação** (depois de reboot e `apply`; pasta nova): se não passar, o `run_matrix.sh` para.
- **Etapas 2a a 2f:** `niveis-de-carga` e depois `perfis-de-dispositivo`, cada um com `--processes` 2, 4 e 6, na mesma
  pasta. Cada etapa só mede os processos que faltam. **Reboot no começo de cada sessão:** os bits de throttling "já
  ocorreu" só zeram com reboot, e depois que um acende o executor fica cego a throttling novo nas células seguintes.

  ```bash
  export PATH=$PATH:/usr/sbin
  OUT=outputs/device/matriz_de_estresse_com_resfriamento
  C="--cool-to 65 --cool-max-wait 600"   # alvo e teto da decisão 198
  bloco() { log=$1; shift; nohup "$@" > "$log" 2>&1 & echo "rodando (pid $!), log em $log"; tail -n +1 -f --pid=$! "$log"; echo "== terminou: $(grep -c ' ok ' "$log") ok, $(grep -cE 'falhou|DESCARTADA' "$log") com problema"; }
  bloco outputs/device/estresse_etapa1_verificacao_de_manipulacao.log env OUT=$OUT PARTS=verificacao-de-manipulacao EXTRA="$C" edge/scripts/run_matrix.sh
  bloco outputs/device/estresse_etapa2a_niveis_de_carga_processos_1_e_2.log env OUT=$OUT PARTS=niveis-de-carga EXTRA="$C --processes 2" edge/scripts/run_matrix.sh
  # 2b: --processes 4 ; 2c: --processes 6 ; 2d, 2e e 2f: PARTS=perfis-de-dispositivo com --processes 2, 4 e 6
  ```

- **Estimativa (do agente, não medida), sem contar a espera:** etapa 1, ~15 min (21 células); cada etapa de níveis,
  ~2 h 10 min (98 células); cada etapa de perfis, ~2 h 50 min (56 células). Pela etapa 0, a espera deve ficar em
  segundos por célula (de 72 °C a 65 °C em ~10 s), não nos 1 a 3 min estimados antes dela.
- **Execuções no rasp:**
  - **Etapa 0, 2026-12-01** (sem ventoinha): `outputs/device/resfriamento_do_rasp.csv` (copiado para
    `outputs/paper_protocol/device/`), 102 leituras. Parado 49,6 a 52,1 °C; com 3 núcleos a 100% por 2 min, até
    71,5 °C (ainda subindo; 72,0 °C na leitura seguinte); esfriando, 64,7 °C em 10 s, 60,3 °C em 1 min, ~55 °C em
    ~3 min, depois 52,5 a 56,4 °C. `throttled` 0x0 em todas. Resultado na decisão 198.
  - Etapas 1 e 2a–2f: ainda não.

#### Roteiro noturno do estresse, com pausa entre as etapas (decisões 199 a 202; 2026-12-02)

As etapas rodam em sequência num script (`outputs/device/estresse_noite.sh`, criado no rasp pelo bloco abaixo, não
versionado). Proteções:

- **Pausa de resfriamento entre etapas:** no mínimo 5 min e depois até a temperatura cair a 55 °C (o patamar de
  repouso da etapa 0 depois de `apply`), com teto de 15 min. A espera de 65 °C antes de cada célula (decisão 198)
  continua.
- **Nada interrompe a corrida (decisão 201):** verificação de manipulação reprovada, throttling e erro de uma etapa viram
  `AVISO` no log da corrida, e o script segue para a próxima etapa. As etapas 2 usam `--skip-manipulation-check`; o
  resultado da verificação (etapa 1, 2026-12-01) entra na análise final. Depois do primeiro throttling, os bits de "já
  ocorreu" ficam acesos até um reboot e o throttling novo deixa de ser detectado; as células gravam o `throttled` de
  antes, então a análise separa as medidas depois do primeiro aviso.
- **Uma corrida só (decisão 200):** as etapas 2a a 2f em sequência (a etapa 1 já rodou), ~15 h com as pausas
  (estimativa do agente, não medida; a RandomForest com um quinto de núcleo pode alongar). Começa à noite e termina no
  dia seguinte.
- O `restore` fica para depois do fim: ele usa `sudo`, que pode pedir senha sem terminal.

Testado no PC (2026-12-01) com `vcgencmd` e `run_matrix.sh` falsos: sequência normal com pausas, parada por erro,
parada por throttling e etapa desconhecida.

```bash
# rasp: reboot antes
sudo reboot
```

```bash
# rasp, depois de reconectar
cd ~/mqtt-dos-edge
vcgencmd get_throttled                                   # esperado 0x0
systemctl is-active mosquitto                            # esperado: inactive
cat /sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/cgroup.controllers   # precisa ter cpu e memory
{ [ ! -e outputs/device/platform_before.txt ] || edge/scripts/platform_setup.sh restore; } && edge/scripts/platform_setup.sh apply
cat > outputs/device/estresse_noite.sh <<'EOF'
#!/bin/bash
# Etapas do estresse em sequência, sem parar: uso `bash outputs/device/estresse_noite.sh 2a 2b 2c 2d 2e 2f`.
# Nada interrompe a corrida: verificação reprovada, throttling e erro viram aviso no log, para a análise.
cd "$(dirname "$0")/../.." || exit 1
export PATH=$PATH:/usr/sbin
OUT=outputs/device/matriz_de_estresse_com_resfriamento
C="--cool-to 65 --cool-max-wait 600"
SEM_TRAVA="--skip-manipulation-check${COM_MEDIDOR:+ --sampler}"   # COM_MEDIDOR=1 liga o medidor nas etapas 2
PAUSA_MIN_S=${PAUSA_MIN_S:-300}; PAUSA_MAX_S=${PAUSA_MAX_S:-900}; ALVO_PAUSA_C=${ALVO_PAUSA_C:-55}
temp() { vcgencmd measure_temp | tr -dc '0-9.'; }
throttled() { vcgencmd get_throttled | cut -d= -f2; }
esfriar() {
  local t0=$SECONDS
  sleep "$PAUSA_MIN_S"
  while awk "BEGIN{exit !($(temp) > $ALVO_PAUSA_C)}" 2>/dev/null && [ $((SECONDS - t0)) -lt "$PAUSA_MAX_S" ]; do sleep 15; done
  echo "   pausa de $((SECONDS - t0)) s; temperatura $(temp) °C"
}
for e in "$@"; do
  case $e in
    1)  parte=verificacao-de-manipulacao; extra="";                          log=estresse_etapa1_verificacao_de_manipulacao ;;
    2a) parte=niveis-de-carga;            extra="--processes 2 $SEM_TRAVA"; log=estresse_etapa2a_niveis_de_carga_processos_1_e_2 ;;
    2b) parte=niveis-de-carga;            extra="--processes 4 $SEM_TRAVA"; log=estresse_etapa2b_niveis_de_carga_processos_3_e_4 ;;
    2c) parte=niveis-de-carga;            extra="--processes 6 $SEM_TRAVA"; log=estresse_etapa2c_niveis_de_carga_processos_5_e_6 ;;
    2d) parte=perfis-de-dispositivo;      extra="--processes 2 $SEM_TRAVA"; log=estresse_etapa2d_perfis_de_dispositivo_processos_1_e_2 ;;
    2e) parte=perfis-de-dispositivo;      extra="--processes 4 $SEM_TRAVA"; log=estresse_etapa2e_perfis_de_dispositivo_processos_3_e_4 ;;
    2f) parte=perfis-de-dispositivo;      extra="--processes 6 $SEM_TRAVA"; log=estresse_etapa2f_perfis_de_dispositivo_processos_5_e_6 ;;
    *)  echo "== etapa desconhecida: $e"; exit 2 ;;
  esac
  log=outputs/device/$log.log
  t=$(throttled)
  [ "$t" = 0x0 ] || echo "== AVISO antes da etapa $e: throttled $t; throttling novo não é mais detectado até um reboot"
  echo "== etapa $e começou $(date +%T), $(temp) °C; log em $log"
  if ! env OUT=$OUT PARTS=$parte EXTRA="$C $extra" edge/scripts/run_matrix.sh > "$log" 2>&1; then
    echo "== AVISO: a etapa $e terminou com erro $(date +%T); seguindo para a próxima. Final do log:"; tail -n 3 "$log"
  fi
  echo "== etapa $e terminou $(date +%T): $(grep -c ' ok ' "$log") ok, $(grep -cE 'falhou|DESCARTADA' "$log") com problema"
  esfriar
done
echo "== fim $(date +%T); throttled $(throttled)"
EOF
nohup bash outputs/device/estresse_noite.sh 2a 2b 2c 2d 2e 2f > outputs/device/estresse_noite.log 2>&1 &
tail -f outputs/device/estresse_noite.log                # Ctrl+C só para de olhar; a bateria continua
```

```bash
# rasp, quando o log terminar em "== fim"
cd ~/mqtt-dos-edge
cat outputs/device/estresse_noite.log
grep AVISO outputs/device/estresse_noite.log
vcgencmd get_throttled
edge/scripts/platform_setup.sh restore
```

```bash
# PC, depois da corrida
cd ~/Projects/mqtt-dos-edge
rsync -av larces@100.97.210.57:~/mqtt-dos-edge/outputs/device/matriz_de_estresse_com_resfriamento outputs/paper_protocol/device/
rsync -av larces@100.97.210.57:~/mqtt-dos-edge/outputs/device/estresse_*.log outputs/paper_protocol/device/
uv run --package edge-bench python -m edge_bench.matrix analyze --out outputs/paper_protocol/device/matriz_de_estresse_com_resfriamento
```

Para refazer etapas (por exemplo, se o rasp desligar no meio): `restore`, `sudo reboot`, `apply` e o mesmo `nohup` só
com as etapas que faltam (o script já existe no rasp), por exemplo
`bash outputs/device/estresse_noite.sh 2d 2e 2f > outputs/device/estresse_noite_retomada.log`. As células válidas já
gravadas são puladas. Para pausas mais longas: `PAUSA_MIN_S=600 nohup bash ...`.

- **Perfis com o medidor (decisão 202):** `COM_MEDIDOR=1` acrescenta `--sampler` às etapas 2. Troca automática da
  corrida de 2026-12-02, sem reboot (o medidor lê o throttling "acontecendo agora" a cada segundo, então os bits presos
  não cegam a detecção): `rsync` do `edge` do PC (o `rsync` troca cada arquivo de uma vez, e o padrão não muda as
  células da 2c), depois no rasp:

  ```bash
  cd ~/mqtt-dos-edge
  sed 's|^SEM_TRAVA="--skip-manipulation-check"$|SEM_TRAVA="--skip-manipulation-check --sampler"|' outputs/device/estresse_noite.sh > outputs/device/estresse_perfis.sh
  cat > outputs/device/trocar_para_perfis.sh <<'EOF'
  #!/bin/bash
  # Espera a etapa 2c terminar, para a corrida antiga na pausa e roda os perfis com o medidor.
  cd "$(dirname "$0")/../.." || exit 1
  until grep -q "etapa 2c terminou" outputs/device/estresse_noite.log; do sleep ${ESPERA_S:-30}; done
  pkill -f '^bash outputs/device/estresse_noite\.sh' && echo "== corrida antiga parada $(date +%T)"
  sleep ${PAUSA_S:-300}
  COM_MEDIDOR=1 bash outputs/device/estresse_perfis.sh 2d 2e 2f
  EOF
  nohup bash outputs/device/trocar_para_perfis.sh > outputs/device/estresse_noite_perfis.log 2>&1 &
  ```

  Testado no PC (2026-12-02) com scripts de mentira: a corrida antiga parou na pausa depois de "2c terminou" e a nova
  começou com `--sampler`. Nunca sobrescrever o `estresse_noite.sh` enquanto ele roda: o bash lê o script aos poucos.
- **Execuções no rasp:**
  - **2026-12-01, 22:32 – 23:06, etapa 1 pela primeira versão do script** (que parava na reprovação), sem ventoinha,
    com `--cool-to 65`: 21 células, todas `ok`, `throttled` 0x0 do começo ao fim, células terminando entre 66 e 78 °C.
    `passou = False`. Canário de memória (× sem carga, na ordem dos 5 níveis): 1,00; 1,02; 1,05; 1,05; 1,72, ordem
    respeitada. Canário de CPU: 1,00; 1,00; 1,04; 0,996; 1,01, quase plano (o núcleo medido não tem estressor);
    `cpu-dois-nucleos-100pct` ficou 4,2% acima de `cpu-100pct-e-1536-mib-ocupados`, mais que os 2% de tolerância, e
    só isso reprovou. O script parou antes da etapa 2a. Seguimento na decisão 201.

### 14. Preditor direto da árvore e do LDA na matriz (`edge_bench.direct`, `--predictor direto`)

As mesmas partes `lotes-sem-carga` e `capacidade-em-processo` da entrada 13, chamando o modelo sem o scikit-learn na
chamada (decisão 194). O preditor é montado a partir do Pipeline do bundle no início de cada processo e recusa subir se
divergir dele em alguma linha do teste. Só `LowVariance__DecisionTree` e `LowVariance__LDA`.

- **Código:** `edge/src/edge_bench/direct.py`; opções `--predictor` e `--batch` em `matrix.py`; testes em
  `edge/tests/test_direct.py`.
- **Opções novas:** `--predictor pipeline|direto` (padrão `pipeline`, igual a antes) nas duas partes; `--batch`
  (repetível: 1, 32, 1024, 18925; padrão 32, 1024 e 18925) em `lotes-sem-carga`. Com o preditor direto, usar
  `--rate-max 200000` na capacidade. Uma pasta já medida com um preditor recusa o outro.
- **Saídas:** as da entrada 13, com `preditor.txt` em cada parte e o campo `preditor` em cada `<rótulo>.result.json`.
- **Comandos (no rasp, pelo SSH, depois de `apply`):**

  ```bash
  nohup bash -c 'OUT=outputs/device/preditor_direto_sem_estresse
  C="--config LowVariance__DecisionTree --config LowVariance__LDA --predictor direto"
  uv run --package edge-bench python -m edge_bench.matrix lotes-sem-carga --out $OUT --no-analyze $C --batch 1 --batch 32 --batch 1024 --batch 18925 &&
  uv run --package edge-bench python -m edge_bench.matrix capacidade-em-processo --out $OUT --no-analyze $C --rate-max 200000' \
    > outputs/device/preditor_direto_sem_estresse.log 2>&1 &
  uv run --package edge-bench python -m edge_bench.matrix analyze --out outputs/paper_protocol/device/preditor_direto_sem_estresse   # no PC
  ```

- **Execuções no PC (teste, sem valor):** 2026-11-26, árvore e LDA, 1 processo, `--no-scope`: predições idênticas ao
  Pipeline; p50 com 1 pacote por chamada de 4,8 µs (árvore) e 7,0 µs (LDA), contra 247 e 348 µs do Pipeline na mesma
  máquina; capacidade da árvore direta ~155 mil pedidos/s. A pasta já medida com o Pipeline recusou o preditor direto.
- **Execuções no rasp:** 2026-11-26, pelo SSH, depois de `apply`, com o comando acima. Lotes das 00:31 às 00:40 (48
  células válidas), capacidade das 00:40 às 00:55 (6 válidas); paridade com o Pipeline conferida em todos os processos;
  `throttled` 0x0, temperatura de 56 a 69 °C. Tabelas e figuras em
  `analises-pi/preditor-direto-sem-estresse-2026-11-26/` (`gerar_tabelas_e_figuras.py`).
- **Os outros 5 modelos (decisão 195):** `direct.py` passou a cobrir GaussianNB, QDA e SVM (com a calibração sigmoide),
  Gradient Boosting e Random Forest, e a conferir também 100 linhas do teste chamadas uma a uma. Comandos (no rasp, pelo
  SSH, depois de `apply`; o SVM só com 1 e 32 pacotes por chamada, numa pasta própria):

  ```bash
  nohup bash -c 'C="--predictor direto"
  M="--config LowVariance__GaussianNB --config LowVariance__QDA --config LowVariance__GradientBoosting --config LowVariance__RandomForest"
  OUT=outputs/device/preditor_direto_cinco_modelos_sem_estresse
  uv run --package edge-bench python -m edge_bench.matrix lotes-sem-carga --out $OUT --no-analyze $C $M --batch 1 --batch 32 --batch 1024 --batch 18925 &&
  uv run --package edge-bench python -m edge_bench.matrix lotes-sem-carga --out outputs/device/preditor_direto_svm_lotes_pequenos_sem_estresse --no-analyze $C --config LowVariance__SVM --batch 1 --batch 32 &&
  uv run --package edge-bench python -m edge_bench.matrix capacidade-em-processo --out $OUT --no-analyze $C $M --config LowVariance__SVM --rate-max 200000' \
    > outputs/device/preditor_direto_cinco_modelos_sem_estresse.log 2>&1 &
  ```

  Execuções no PC (teste, sem valor): 2026-11-26, 1 processo por condição, `--no-scope`: as 20 células de lote e as 5
  de capacidade terminaram `ok`, sem recusa de paridade. Execuções no rasp: nenhuma ainda.
- **Rodada conjunta no rasp (decisões 195 e 196; executada em blocos, ver abaixo):** os 5 modelos com o preditor direto, a
  capacidade com o Pipeline dos outros 4 e os processos 07 a 30 das 9 condições acima de 1%. Estimativa: ~3 h 30 min.

  ```bash
  Q=outputs/device/lotes_e_capacidade_sem_estresse
  for p in lotes_sem_carga capacidade_em_processo; do cp -n $Q/$p/ordem.json $Q/$p/ordem_2026-11-24.json; done
  nohup bash -c 'run() { uv run --package edge-bench python -m edge_bench.matrix "$@" --no-analyze; }
  D=outputs/device/preditor_direto_cinco_modelos_sem_estresse
  Q=outputs/device/lotes_e_capacidade_sem_estresse
  M="--config LowVariance__GaussianNB --config LowVariance__QDA --config LowVariance__GradientBoosting --config LowVariance__RandomForest"
  echo "== preditor direto, lotes, 4 modelos $(date +%T)"; run lotes-sem-carga --out $D --predictor direto $M --batch 1 --batch 32 --batch 1024 --batch 18925
  echo "== preditor direto, lotes, SVM $(date +%T)"; run lotes-sem-carga --out outputs/device/preditor_direto_svm_lotes_pequenos_sem_estresse --predictor direto --config LowVariance__SVM --batch 1 --batch 32
  echo "== preditor direto, capacidade, 5 modelos $(date +%T)"; run capacidade-em-processo --out $D --predictor direto $M --config LowVariance__SVM --rate-max 200000
  echo "== Pipeline, capacidade, 4 modelos $(date +%T)"; run capacidade-em-processo --out $Q --config LowVariance__GaussianNB --config LowVariance__QDA --config LowVariance__SVM --config LowVariance__RandomForest
  echo "== Pipeline, processos 07 a 30 $(date +%T)"
  run lotes-sem-carga --out $Q --processes 30 --config LowVariance__DecisionTree --config LowVariance__LDA --batch 1024 --batch 18925
  run lotes-sem-carga --out $Q --processes 30 --config LowVariance__QDA --batch 32 --batch 1024 --batch 18925
  run lotes-sem-carga --out $Q --processes 30 --config LowVariance__GaussianNB --batch 18925
  run lotes-sem-carga --out $Q --processes 30 --config LowVariance__SVM --batch 1024
  echo "fim=$(date --iso-8601=seconds)"' > outputs/device/preditor_direto_capacidade_e_mais_processos.log 2>&1 &
  ```

  **Forma em blocos, com o progresso no terminal (usada a partir de 2026-11-26):** a mesma rodada em 5 blocos, um por
  vez. A função `bloco` lança com `nohup` e mostra o log até o processo terminar (`Ctrl+C` só sai da visualização):

  ```bash
  R="uv run --package edge-bench python -m edge_bench.matrix"
  bloco() { log=$1; shift; nohup "$@" > "$log" 2>&1 & echo "rodando (pid $!), log em $log"; tail -n +1 -f --pid=$! "$log"; echo "== terminou: $(grep -c ' ok ' "$log") ok, $(grep -cE 'falhou|DESCARTADA' "$log") com problema"; }
  bloco outputs/device/bloco2_preditor_direto_lotes_svm.log $R lotes-sem-carga --out outputs/device/preditor_direto_svm_lotes_pequenos_sem_estresse --no-analyze --predictor direto --config LowVariance__SVM --batch 1 --batch 32
  ```

  Blocos: (1) preditor direto, lotes de GNB, QDA, GB e RF; (2) preditor direto, lotes do SVM; (3) preditor direto,
  capacidade dos 5; (4) Pipeline, capacidade de GNB, QDA, SVM e RF; (5) Pipeline, processos 07 a 30 das 9 condições.
  Logs em `outputs/device/blocoN_*.log` e `blocos_2_a_5.log` (os blocos 2 a 5 rodaram em sequência num só `nohup`,
  pela função `rodar_2_a_5`, que espera o bloco 1 e no fim roda o `restore`).
- **Execução no rasp (blocos 1 a 5):** 2026-11-26 21:26 a 2026-11-27 00:37, pelo SSH, depois de `apply`. Bloco 1: 96
  células (21:26 – 21:56); bloco 2: 12 (22:02 – 22:17); bloco 3: 15 (22:19 – 22:56); bloco 4: 12 (22:59 – 23:23);
  bloco 5: 216 processos novos (23:25 – 00:37). Todas válidas, nenhuma recusa de paridade, `throttled` 0x0; temperatura
  de 54 a 80 °C (o máximo, 79,9 °C, no fim de uma célula do bloco 5). Análises em
  `analises-pi/preditor-direto-sem-estresse-2026-11-26/` (os 7 modelos) e
  `analises-pi/lotes-e-capacidade-sem-estresse-2026-11-24/` (refeita com R = 30 nas 9 condições e a capacidade dos 7).

### 15. Bateria completa de inferência no rasp 5 (`run_complete_battery.sh`, `edge_bench.matrix` com `--batch` e `--sampler`)

Decisão 203. Custo do medidor, verificação de manipulação e, com o medidor ligado em todas as células, os perfis de
dispositivo (4) e os níveis de carga (8) × 7 modelos × lotes 1, 32, 1.024 e 18.925 × 6 processos, em três rodadas
alternadas. Nada interrompe a corrida; relançar o mesmo comando retoma de onde parou.

- **Código:** `edge/scripts/run_complete_battery.sh`; `--batch` em `niveis-de-carga` e `perfis-de-dispositivo`
  (`edge/src/edge_bench/matrix.py`); medidor ampliado em `edge/src/edge_bench/metrics.py` e `sampler.py` (campos novos
  em `edge/metrics_dictionary.csv`); nível `cpu-100pct-e-6144-mib-ocupados` em `stress.py`.
- **Saídas no rasp:** `outputs/device/bateria_completa_rasp5/` (`host.txt`, `custo_do_medidor/`,
  `verificacao_de_manipulacao/`, `perfis_de_dispositivo/`, `niveis_de_carga/`, um `etapa_*.log` por etapa) e o log
  geral `outputs/device/bateria_completa.log`. No PC, o `analyze` grava `*_por_condicao.csv`, `*_por_processo.csv` e
  `*_linha_do_tempo.csv`.

```bash
# PC: levar o código novo ao rasp
cd ~/Projects/mqtt-dos-edge
rsync -av --exclude __pycache__ edge/ larces@100.97.210.57:~/mqtt-dos-edge/edge/
```

```bash
# rasp: preparar e rodar o teste rápido (~10 min; só a árvore, 1 processo, poucas chamadas)
cd ~/mqtt-dos-edge
vcgencmd get_throttled                                   # esperado 0x0
systemctl is-active mosquitto                            # esperado: inactive
which stress-ng mosquitto                                # os dois precisam existir
cat /sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/cgroup.controllers   # precisa ter cpu e memory
{ [ ! -e outputs/device/platform_before.txt ] || edge/scripts/platform_setup.sh restore; } && edge/scripts/platform_setup.sh apply
TESTE_RAPIDO=1 edge/scripts/run_complete_battery.sh 2>&1 | tee outputs/device/bateria_completa_teste_rapido.log
```

```bash
# PC: trazer o teste rápido para conferir antes da corrida longa
rsync -av larces@100.97.210.57:~/mqtt-dos-edge/outputs/device/bateria_completa_rasp5_teste_rapido outputs/paper_protocol/device/
rsync -av larces@100.97.210.57:~/mqtt-dos-edge/outputs/device/bateria_completa_teste_rapido.log outputs/paper_protocol/device/
```

```bash
# rasp: corrida inteira, depois do teste rápido conferido
cd ~/mqtt-dos-edge
nohup edge/scripts/run_complete_battery.sh > outputs/device/bateria_completa.log 2>&1 &
tail -f outputs/device/bateria_completa.log              # Ctrl+C só para de olhar
# quando o log terminar em "== fim":
grep AVISO outputs/device/bateria_completa.log
edge/scripts/platform_setup.sh restore
```

```bash
# PC, depois da corrida
rsync -av larces@100.97.210.57:~/mqtt-dos-edge/outputs/device/bateria_completa_rasp5 outputs/paper_protocol/device/
rsync -av larces@100.97.210.57:~/mqtt-dos-edge/outputs/device/bateria_completa.log outputs/paper_protocol/device/
uv run --package edge-bench python -m edge_bench.matrix analyze --out outputs/paper_protocol/device/bateria_completa_rasp5
uv run --package edge-bench python -m edge_bench.validation analyze --out outputs/paper_protocol/device/bateria_completa_rasp5/custo_do_medidor
```

- **Execuções no rasp:**
  - **2026-12-08, 10:52 – 11:01, teste rápido (`TESTE_RAPIDO=1`)**, rasp 5 com ventoinha, governor `performance`: 58
    células, todas válidas, `throttled` 0x0, 48,5 a 60,1 °C, cobertura do medidor de 95% a 99,6%. Todos os campos novos
    preenchidos (relógio real 2.400 MHz, ventoinha ~2.600 rpm, potência do PMIC 1,8 a 5,0 W, ocupação de cada núcleo,
    rede). MQTT obtido 130,1 e 2.000,1 msg/s. Árvore com B = 1 sem carga: média 447 µs (rasp 4: 3.556 µs). Pico de RSS
    da árvore até 200 MiB (B = 18.925). Verificação de manipulação `passou = True` (1 processo, 20 chamadas: só teste).
  - **2026-12-08 11:37 – 2026-12-09 00:55, bateria completa**, rasp 5 com ventoinha, governor `performance`, rodando
    com `nohup` (sobreviveu a uma queda do SSH). Custo do medidor 20 células, verificação de manipulação 24, perfis
    672 e níveis 1.344, **todas válidas, nenhuma com problema**, nenhum AVISO. Temperatura de 45,8 a 68,3 °C,
    `throttled` 0x0 em todas as células, relógio real 2.400 MHz o tempo todo, espera de resfriamento total de 21 min,
    ventoinha de ~2.650 rpm (perfis) a ~5.000 rpm (níveis com carga). Custo do medidor +0,17 µs no p95 da árvore
    (fundir); manipulação `passou = True`. Análise, tabelas, figuras e relatório (WordCraft, template de relatório
    livre) em `analises-pi/bateria-completa-rasp5-2026-12-08/` (`gerar_tabelas_e_figuras.py` e `gerar_relatorio.py`).
- Testado no PC (2026-12-05): perfil sem limite e meio núcleo, lotes 1 e
  18.925, com escopo do systemd e medidor; a cota de meio núcleo apareceu como ~54% de ocupação no núcleo 2.

---

## Planejados (ainda não existem)

Previsto no ticket 22, **sem código**. Quando for escrito, passa para a seção "Scripts": `extract.py`. Os do ticket
20 já existem (entrada 13).


