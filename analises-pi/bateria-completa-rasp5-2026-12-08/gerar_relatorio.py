## Relatório da bateria completa do rasp 5 com a comparação com o rasp 4, montado no WordCraft sobre o template de
## relatório livre (`~/Downloads/templates/template_relatorio_livre.odt`). Gera `relatorio-bateria-completa-rasp5.docx`
## e `.pdf` nesta pasta. Rode antes `gerar_tabelas_e_figuras.py`.
## Uso: uv run python analises-pi/bateria-completa-rasp5-2026-12-08/gerar_relatorio.py

import html
import importlib.util
import json
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).parent
TEMPLATE = Path.home() / "Downloads/templates/template_relatorio_livre.odt"
SAIDA = AQUI / "relatorio-bateria-completa-rasp5"
_spec = importlib.util.spec_from_file_location("analise", AQUI / "gerar_tabelas_e_figuras.py")
an = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(an)
TITULO = "Bateria completa de inferência no Raspberry Pi 5 e comparação com o Raspberry Pi 4"
SUBTITULO = "Detecção de DoS em MQTT na borda · 7 modelos · sessão de 08/12/2026 a 09/12/2026"


def wordcraft(pasta: Path, *args: str) -> str:  ## Roda o `wordcraft-cli` do Flatpak com acesso à pasta de trabalho.
    cmd = ["flatpak", "run", f"--filesystem={pasta}", "--command=wordcraft-cli", "ai.storyteller.wordcraft", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def p(texto: str) -> str:  ## Parágrafo; aceita <b> e <i> no texto já escapado à mão.
    return f"<p>{texto}</p>"


def titulo(nivel: int, texto: str) -> str:  ## Marcador de título, trocado pelo estilo do template na segunda passada.
    return p(f"§{nivel} {html.escape(texto)}")


def lista(itens: list[str]) -> str:  ## Lista com marcadores.
    return "<ul>" + "".join(f"<li>{i}</li>" for i in itens) + "</ul>"


NUMERO_DA_TABELA = [0]
TABELAS_DO_RELATORIO = {}  ## número → (legenda, tabela), para exportar em PNG


def tabela(df: pd.DataFrame, legenda: str, colunas: list[int] | None = None) -> str:  ## Legenda numerada acima e tabela (só as `colunas` pedidas), com o estilo azul do template.
    if colunas is not None:
        df = df.iloc[:, colunas]
    NUMERO_DA_TABELA[0] += 1
    legenda = f"Tabela {NUMERO_DA_TABELA[0]} – {legenda}"
    TABELAS_DO_RELATORIO[NUMERO_DA_TABELA[0]] = (legenda, df)
    cab = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    linhas = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r) + "</tr>" for r in df.values)
    return p(f"¤ {html.escape(legenda)}") + f"<table><tr>{cab}</tr>{linhas}</table>" + p("")


def figura(nome: str, legenda: str) -> str:  ## Marcador de figura, trocado pela imagem e pela legenda na segunda passada.
    return p(f"[[FIG:{nome}|{html.escape(legenda)}]]")


GLOSSARIO = [  ## (termo, explicação), em ordem alfabética
    ("Aquecimento", "chamadas feitas antes da medição e descartadas, para que o processo já esteja com o código e os dados carregados quando a medição começa."),
    ("Bateria", "o conjunto completo de medições de uma sessão: todos os modelos, condições, lotes e repetições."),
    ("Bootstrap em dois níveis", "forma de calcular o intervalo de confiança: sorteei muitas vezes, com reposição, os processos e os blocos de chamadas de cada processo e recalculei o p95 a cada sorteio. A variação entre os sorteios mostra quanto o número poderia mudar só por acaso."),
    ("Canário de CPU e canário de memória", "pequenos testes padrão rodados junto com a medição. O de CPU só depende do processador e o de memória só depende do acesso à memória; se um deles fica mais lento, sei qual recurso estava sendo disputado."),
    ("Cenário de carga (nível de carga)", "situação em que outros programas disputam o aparelho com o modelo ao mesmo tempo que eu meço a latência, como aconteceria num dispositivo real que faz várias coisas ao mesmo tempo. Esses programas rodam nos núcleos 0 e 3, e a medição fica no núcleo 2. Medi oito cenários: (1) sem carga: nada além da medição, é a referência; (2) CPU a 50%: os núcleos 0 e 3 ficam ocupados metade do tempo; (3) CPU a 100%: os núcleos 0 e 3 ficam ocupados o tempo todo; (4 e 5) CPU a 100% e MQTT a 130 ou a 2.000 msg/s: além da CPU cheia, um broker MQTT no próprio aparelho recebe 130 ou 2.000 mensagens por segundo, como se muitos sensores enviassem dados; (6 e 7) CPU a 100% e 1.536 ou 6.144 MiB ocupados: além da CPU cheia, um programa reserva essa quantidade de RAM e a deixa parada, o que testa se ter pouca memória livre atrapalha; (8) CPU a 100%, banda de memória e cartão SD: além da CPU cheia, programas leem e escrevem sem parar na memória e no cartão SD, disputando o caminho entre o processador e a memória. O cenário de 6.144 MiB só existe no rasp 5, que tem 8 GB."),
    ("Célula", "uma unidade de medição: um processo novo que mede um modelo, em uma condição e com um tamanho de lote. A bateria do rasp 5 teve 2.016 células."),
    ("cgroup", "recurso do Linux que agrupa processos para medir e limitar a CPU e a memória que eles usam. Usei o cgroup para impor os perfis de dispositivo e para medir o pico de memória."),
    ("Chamada", "um pedido de classificação feito ao modelo. Cada chamada leva um lote de pacotes e devolve, para cada pacote, se ele é ataque ou tráfego normal."),
    ("Condição", "o cenário em que medi: um nível de carga ou um perfil de dispositivo."),
    ("Cota de CPU", "fração de um núcleo que o processo pode usar. O Linux aplica a cota em janelas de 100 ms: com meio núcleo, o processo roda 50 ms e fica parado os outros 50 ms de cada janela."),
    ("Degradação do p95", "o p95 numa condição dividido pelo p95 da referência, com o mesmo lote. 1,00× quer dizer que nada mudou; 2,00× quer dizer que a resposta lenta típica ficou duas vezes mais lenta."),
    ("Deriva térmica", "mudança das medidas ao longo da sessão por causa do aquecimento da placa. Verifiquei se a temperatura no início de cada célula altera o resultado."),
    ("Dispositivo de borda", "aparelho pequeno instalado perto dos sensores, que processa os dados no próprio local em vez de enviá-los a um servidor."),
    ("DoS (negação de serviço)", "ataque que tenta derrubar um serviço inundando-o de mensagens. Os modelos medidos aqui detectam esse tipo de ataque no MQTT."),
    ("Espera de resfriamento", "pausa antes de cada célula até a temperatura cair a 60 °C (no máximo 300 s), para que uma célula não herde o calor da anterior."),
    ("Governor performance", "configuração do Linux que mantém o processador sempre na frequência máxima, em vez de variar conforme o uso, para que a velocidade não mude entre as medições."),
    ("Intervalo de confiança de 95% (IC)", "faixa de valores em que o valor verdadeiro deve estar, com 95% de confiança, considerando a variação entre repetições. Quanto mais estreita a faixa, mais firme é a medida."),
    ("KiB e MiB", "unidades de memória: 1 KiB = 1.024 bytes e 1 MiB = 1.024 KiB (cerca de 1 milhão de bytes)."),
    ("Latência", "tempo que uma chamada leva do pedido à resposta, medido dentro do processo. Aparece em microssegundos (µs, milionésimos de segundo) ou milissegundos (ms, milésimos de segundo); 1 ms = 1.000 µs."),
    ("Lote", "quantos pacotes vão juntos numa mesma chamada: 1, 32, 1.024 ou 18.925. Em lotes maiores, o custo fixo de cada chamada se divide entre mais pacotes."),
    ("Loopback", "interface de rede interna do próprio aparelho. O MQTT local trafegou por ela, sem passar pelo Wi-Fi."),
    ("Média", "a soma dos tempos de todas as chamadas dividida pelo número de chamadas."),
    ("Medidor de recursos", "programa que roda no núcleo 1 e anota, a cada segundo, temperatura, frequência do processador, ventoinha, potência, memória, ocupação de cada núcleo, pressão e tráfego de rede."),
    ("Meia-largura do IC", "metade da largura do intervalo de confiança, em porcentagem do valor medido. Por exemplo, um p95 de 447 µs com meia-largura de 1% quer dizer que o valor verdadeiro está entre cerca de 443 µs e 451 µs."),
    ("Modelo", "o programa treinado que classifica cada pacote como ataque ou normal. Medi sete: árvore de decisão (decision tree), LDA, gradient boosting, Gaussian naive Bayes, QDA, SVM e random forest."),
    ("MQTT e broker", "MQTT é um protocolo leve de mensagens usado por aparelhos da Internet das Coisas; o broker é o servidor que recebe e repassa essas mensagens. Em dois níveis de carga, um broker local recebeu 130 ou 2.000 mensagens por segundo (msg/s)."),
    ("MQTT_UAD", "conjunto de dados público (MQTT Under Attack Dataset) com tráfego MQTT normal e de ataque, usado para treinar os modelos."),
    ("Nível de carga", "o mesmo que cenário de carga (ver acima): um dos oito cenários em que outros programas disputam o aparelho com o modelo."),
    ("Núcleo", "cada unidade de processamento do processador. Os dois rasps têm 4 núcleos (numerados de 0 a 3), e a medição fica sempre no núcleo 2."),
    ("p95 (percentil 95)", "o tempo que 95% das chamadas não ultrapassam; só as 5% mais lentas ficam acima dele. Mostra a resposta lenta típica, que a média esconde."),
    ("p99 (percentil 99)", "o tempo que 99% das chamadas não ultrapassam. Mostra as respostas raras e muito lentas."),
    ("Pacote", "uma mensagem MQTT que passou pela rede, descrita por um conjunto de números (as features) que o modelo usa para decidir se ela faz parte de um ataque."),
    ("Página de memória", "o menor bloco em que o sistema reserva memória para um programa. O rasp 5 usa páginas de 16 KiB e o rasp 4, de 4 KiB, o que provavelmente explica a memória maior no rasp 5."),
    ("Perfil de dispositivo", "limite de CPU e de RAM imposto ao processo para imitar um aparelho mais fraco: sem limite; 1 núcleo e 1.024 MiB; meio núcleo e 512 MiB; um quinto de núcleo e 256 MiB."),
    ("Pico de memória", "a maior quantidade de memória que o processo usou durante a célula. A memória residente é a memória física do processo; o pico do cgroup inclui também o que o sistema reservou para ele."),
    ("PMIC", "chip de gerenciamento de energia da placa, de onde li a potência consumida, em watts (W)."),
    ("Pressão (PSI)", "indicador do Linux que mostra a porcentagem do tempo em que os programas ficaram esperando CPU, memória ou disco (E/S)."),
    ("Processo", "um programa em execução. Cada célula usa um processo novo, e repeti cada combinação de modelo, condição e lote em 6 processos."),
    ("rasp", "apelido do Raspberry Pi, computador de uma placa só usado aqui como dispositivo de borda. Rasp 4 é o Raspberry Pi 4 e rasp 5, o Raspberry Pi 5."),
    ("Referência", "a condição usada como base de comparação, medida com o mesmo lote: sem carga, para os níveis de carga, e sem limite, para os perfis de dispositivo."),
    ("Throttling (limite térmico)", "redução automática da frequência do processador quando a placa passa de cerca de 80 °C, para não superaquecer. Deixa tudo mais lento."),
    ("Verificação de manipulação", "teste feito antes da bateria para confirmar que os níveis de carga disputam mesmo o recurso esperado: os canários precisam piorar na ordem prevista."),
]


def glossario() -> str:  ## Seção com os termos do relatório explicados para quem não acompanhou o projeto.
    return titulo(1, "TERMOS USADOS NESTE RELATÓRIO") + p(
        "Esta seção explica, em ordem alfabética, os termos técnicos que aparecem no relatório, para que qualquer pessoa "
        "consiga acompanhar os resultados sem ter participado do projeto."
    ) + lista([f"<b>{html.escape(t)}:</b> {html.escape(e)}" for t, e in GLOSSARIO])


def tabela_como_imagem(df: pd.DataFrame, titulo_da_tabela: str, nota: str, caminho: Path) -> None:  ## Tabela em PNG com o visual das tabelas do relatório, título e nota, para compartilhar fora dele.
    import textwrap

    import matplotlib.pyplot as plt

    cab = ["\n".join(textwrap.wrap(str(c), 14)) for c in df.columns]
    fig, ax = plt.subplots(figsize=(11, 0.36 * (len(df) + 2.2)))
    ax.axis("off")
    tab = ax.table(cellText=df.values, colLabels=cab, bbox=[0, 0, 1, 1], cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(10)
    tab.auto_set_column_width(list(range(len(df.columns))))
    altura = 1 / (len(df) + 2.2)
    for (linha, coluna), celula in tab.get_celld().items():
        celula.set_edgecolor("#8EAADB")
        celula.set_height(altura * (2.2 if linha == 0 else 1))
        if linha == 0:
            celula.set_facecolor("#4472C4")
            celula.set_text_props(color="white", fontweight="bold")
        else:
            celula.set_facecolor("#D9E2F3" if linha % 2 else "white")
            if coluna == 0:
                celula.set_text_props(fontweight="bold", ha="left")
                celula.PAD = 0.04
    ax.set_title(titulo_da_tabela, loc="left", fontsize=12, fontweight="bold", pad=10)
    ax.text(0, -0.04, "\n".join(textwrap.wrap(nota, 150)), transform=ax.transAxes, fontsize=8.5, color="#444444", ha="left", va="top")
    fig.savefig(caminho, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def dados() -> dict:  ## As mesmas leituras do `gerar_tabelas_e_figuras.py`.
    b, d4 = an.BATERIA, an
    n5, p5 = an.ler(b / "niveis_de_carga_por_condicao.csv"), an.ler(b / "perfis_de_dispositivo_por_condicao.csv")
    pp5, rp5 = an.ler(b / "niveis_de_carga_por_processo.csv"), an.ler(b / "perfis_de_dispositivo_por_processo.csv")
    n4, p4 = an.ler(d4.NIVEIS4 / "niveis_de_carga_por_condicao.csv"), an.ler(d4.PERFIS4 / "perfis_de_dispositivo_por_condicao.csv")
    pp4, rp4 = an.ler(d4.NIVEIS4 / "niveis_de_carga_por_processo.csv"), an.ler(d4.PERFIS4 / "perfis_de_dispositivo_por_processo.csv")
    l4 = an.ler(d4.LOTES4 / "lotes_sem_carga_por_condicao.csv")
    return {
        "n5": n5, "p5": p5, "pp5": pp5, "rp5": rp5, "n4": n4, "p4": p4, "pp4": pp4, "rp4": rp4, "l4": l4,
        "cel5": an.celulas5(),
        "medidor": json.loads((b / "custo_do_medidor/resumo.json").read_text()),
        "manip": json.loads((b / "verificacao_de_manipulacao.json").read_text()),
        "deriva": pd.read_csv(b / "deriva_termica.csv"),
    }  # fmt: skip


def tabela_ganho_por_lote(d: dict) -> pd.DataFrame:  ## Quantas vezes o rasp 5 é mais rápido, modelo × lote (média por chamada).
    t = an.tabela_lotes(d["p5"], d["l4"], d["p4"], "pt")
    t = t.pivot(index="Modelo", columns="pacotes por chamada", values="rasp 5 mais rápido")
    t = t[["1", "32", "1.024", "18.925"]].reindex([an.NOME[m] for m in an.MODELOS]).reset_index()
    t.columns = ["Modelo", "1 pacote", "32 pacotes", "1.024 pacotes", "18.925 pacotes"]
    return t


def tabela_por_pacote(d: dict) -> pd.DataFrame:  ## Rasp 5: média por chamada e por pacote em cada lote, sem carga.
    t = an.tabela_lotes(d["p5"], d["l4"], d["p4"], "pt")
    t["valor"] = t["média por chamada, rasp 5 (ms)"] + " ms (" + t["por pacote, rasp 5 (µs)"] + " µs/pacote)"
    t = t.pivot(index="Modelo", columns="pacotes por chamada", values="valor")
    t = t[["1", "32", "1.024", "18.925"]].reindex([an.NOME[m] for m in an.MODELOS]).reset_index()
    t.columns = ["Modelo", "1 pacote", "32 pacotes", "1.024 pacotes", "18.925 pacotes"]
    return t


def corpo(d: dict) -> str:  ## O texto do relatório depois do título "Introdução" do template.
    s = []
    s.append(p(
        "Neste relatório, apresento a bateria completa de inferência que rodei no <b>Raspberry Pi 5</b> (8 GB, Cortex-A76 a "
        "2,4 GHz, com ventoinha) de 08/12/2026 às 11:37 a 09/12/2026 às 00:55 e a comparo com as baterias de estresse "
        "que fiz no <b>Raspberry Pi 4</b> (4 GB, Cortex-A72 a 1,8 GHz) em 02/12 e 03/12 e com a varredura de lote do "
        "rasp 4 de 24/11. Os sete modelos são os do seletor LowVariance (árvore de decisão, LDA, gradient boosting, "
        "Gaussian naive Bayes, QDA, SVM e random forest), cada um um Pipeline do scikit-learn que recebe as features "
        "brutas do MQTT_UAD."
    ))
    s.append(p(
        "Quero responder à mesma pergunta das baterias anteriores: quanto custa classificar um pacote no dispositivo de borda e "
        "quanto esse custo piora quando o aparelho divide o processador e a memória com outros programas ou quando o "
        "processo recebe só uma fração de núcleo e pouca RAM. Nesta bateria, acrescentei o que faltava na anterior: "
        "lotes de 1, 32, 1.024 e 18.925 pacotes por chamada em todas as condições, e um medidor que registra a cada "
        "segundo temperatura, relógio real do processador, ventoinha, potência da placa, memória, ocupação de cada "
        "núcleo, pressão de CPU, memória e E/S e tráfego de rede."
    ))
    s.append(p(
        "Quem não acompanhou o projeto encontra os termos técnicos (pacote, lote, p95, meia-largura do intervalo de "
        "confiança e outros) explicados na seção <b>Termos usados neste relatório</b>, logo depois desta introdução."
    ))
    s.append(titulo(2, "Resumo dos resultados"))
    s.append(lista([
        "<b>Rodei a bateria inteira, sem falhas:</b> 2.016 células de medição, todas válidas, nenhuma com limitação de "
        "frequência por calor, nenhum processo morto por falta de memória e nenhuma falta de página maior.",
        "<b>O rasp 5 é de 4 a 8 vezes mais rápido</b> com 1 pacote por chamada: a árvore cai de 3,59 ms para 0,435 ms "
        "por chamada (8,3×) e o random forest de 22,9 ms para 5,77 ms (4,0×). Com lotes grandes o ganho encolhe para "
        "2,2× a 4,0×.",
        "<b>O calor deixou de ser um problema:</b> a temperatura máxima foi 68,3 °C, o relógio ficou em 2.400 MHz o "
        "tempo todo e a espera de resfriamento somou 21 minutos nas 1.344 células de níveis de carga, contra 716 "
        "minutos nas 294 do rasp 4, que passou de 80 °C em 86 células.",
        "<b>Os vizinhos atrapalham bem menos:</b> CPU a 100% nos núcleos 0 e 3 piora o p95 em 1% a 3% (rasp 4: 14% a "
        "17%); MQTT a 2.000 msg/s, em 4% a 8% (rasp 4: 25% a 33%). O pior caso, disputa de banda de memória e cartão "
        "SD, ainda multiplica o p95 por 2,2 a 3,8 (rasp 4: 4,9 a 6,7).",
        "<b>A cota de CPU mudou de lugar na cauda:</b> a média continua crescendo na proporção da cota (2× com meio "
        "núcleo, 5× com um quinto), mas no rasp 5 as chamadas são tão curtas que as pausas da cota atingem menos de "
        "5% delas nos modelos rápidos. O p95 da árvore sobe no máximo 6%; o atraso aparece no p99 (80,7 ms com um quinto).",
        "<b>A memória do processo subiu:</b> pico de 142 a 150 MiB no cgroup (rasp 4: 111 a 119), provavelmente por "
        "causa das páginas de memória de 16 KiB do kernel do rasp 5 (o rasp 4 usa 4 KiB). Nenhum perfil chegou perto do teto de RAM.",
        "<b>A placa consome de 1,8 W a 4,7 W</b> durante a medição (mediana), e o MQTT local trafegou 24 kB/s e "
        "359 kB/s pela interface de loopback nos dois níveis de MQTT.",
    ]))

    s.append(glossario())

    s.append(titulo(1, "METODOLOGIA"))
    s.append(p(
        "Segui o protocolo das baterias de estresse do rasp 4 e corrigi as lacunas delas. Prendi o processo "
        "que mede a latência ao <b>núcleo 2</b>; os programas de carga rodam nos <b>núcleos 0 e 3</b>; o "
        "medidor de recursos fica no <b>núcleo 1</b>. Fixei o governor do processador em <i>performance</i> e "
        "desliguei o desktop. Cada célula é um processo novo, com aquecimento antes das chamadas medidas; sorteei a "
        "ordem das células (semente 42) e, antes de cada uma, esperei a temperatura cair a 60 °C (no máximo "
        "300 s). Calculei os intervalos de confiança de 95% por bootstrap em dois níveis (processos e blocos de chamadas)."
    ))
    s.append(titulo(2, "Condições medidas"))
    s.append(lista([
        "<b>Níveis de carga</b> (8): sem carga; CPU a 50% e a 100% em 2 núcleos; CPU a 100% com um broker MQTT local "
        "recebendo 130 ou 2.000 mensagens por segundo; CPU a 100% com 1.536 ou 6.144 MiB de RAM ocupados; CPU a 100% "
        "com disputa de banda de memória e leitura e escrita no cartão SD. O nível de 6.144 MiB é novo e só existe no "
        "rasp 5, que tem 8 GB.",
        "<b>Perfis de dispositivo</b> (4), que impus pelo cgroup com <i>systemd-run</i>: sem limite; 1 núcleo e "
        "1.024 MiB; meio núcleo e 512 MiB; um quinto de núcleo e 256 MiB.",
        "<b>Lotes</b>: 1 pacote (10.000 chamadas por processo), 32 pacotes (2.000), 1.024 pacotes (200) e 18.925 "
        "pacotes (20) por chamada.",
        "<b>Repetição</b>: rodei 6 processos novos por combinação de modelo, condição e lote, em três rodadas alternadas "
        "(2, 4 e 6 processos), o que dá 1.344 células de níveis e 672 de perfis.",
        "<b>Antes da bateria</b>: medi o custo do medidor (10 blocos pareados com e sem medidor) e fiz a verificação de "
        "manipulação (os canários de CPU e de memória precisam subir na ordem esperada).",
    ]))
    s.append(p(
        "Comparei cada condição com a referência <b>do mesmo lote</b>: sem carga para os níveis e sem limite para os "
        "perfis. A degradação do p95 é o p95 da condição dividido pelo p95 da referência. Para comparar com o rasp 4, "
        "usei os dados já versionados das baterias de 02/12 (níveis, 1 pacote, sem medidor por segundo), de "
        "03/12 (perfis, 1 pacote, com medidor) e de 24/11 (lotes de 32, 1.024 e 18.925 sem carga, 30 processos). "
        "Sistema operacional, kernel (6.18.60), Python 3.13 e scikit-learn 1.9.1 são os mesmos nas duas placas."
    ))
    s.append(tabela(an.tabela_sessoes(d["cel5"], d["pp4"], d["rp4"], "pt"), "As duas baterias lado a lado"))

    s.append(titulo(1, "PRINCIPAIS CONCLUSÕES"))
    s.append(titulo(2, "Conclusão n.º 1 – O rasp 5 é de 4 a 8 vezes mais rápido"))
    s.append(p(
        "Sem carga e sem limite, com 1 pacote por chamada, todos os modelos ficaram mais rápidos, e o ganho é maior "
        "nos modelos leves: 8,3× na árvore, 7,1× a 7,3× no LDA e no gradient boosting, 5,3× a 5,7× no naive Bayes, no "
        "QDA e no SVM e 4,0× no random forest. A árvore continua a mais barata, com média de 435 µs e p95 de 447 µs. "
        "Os intervalos de confiança são estreitos: a meia-largura do p95 fica entre 0,5% e 2,2%."
    ))
    s.append(tabela(an.tabela_modelos(d["p5"], d["p4"], "pt"), "Latência por chamada, 1 pacote, sem carga e sem limite"))
    s.append(figura("latencia-por-modelo-rasp4-e-rasp5", "Média e p95 por chamada em cada modelo, em ms. O número sobre cada barra é o valor medido; abaixo do nome do modelo, quantas vezes o rasp 5 é mais rápido."))
    s.append(p(
        "Com lotes, o ganho encolhe: na árvore cai de 8,3× (1 pacote) para 4,0× (18.925 pacotes), e no SVM de 5,3× "
        "para 2,2×. Com 1 pacote, o tempo é dominado pelo custo fixo de cada chamada (validação e conversão da "
        "entrada, passagem pelo Pipeline), que o processador novo corta muito; com lotes grandes, o que pesa é a "
        "conta por pacote, em que a diferença entre as duas placas é menor. No rasp 5, um lote de 18.925 pacotes "
        "custa 0,46 µs por pacote na árvore, mil vezes menos que uma chamada de 1 pacote. O SVM é a exceção: seu "
        "custo por pacote para de cair a partir de 32 pacotes (cerca de 140 µs por pacote), e uma chamada de 18.925 "
        "pacotes leva 2,6 s."
    ))
    s.append(tabela(tabela_ganho_por_lote(d), "Quantas vezes o rasp 5 é mais rápido que o rasp 4, por lote (média por chamada, sem carga)"))
    s.append(tabela(tabela_por_pacote(d), "Rasp 5: média por chamada e custo por pacote em cada lote, sem carga"))
    s.append(figura("custo-por-pacote-por-lote-rasp4-e-rasp5", "Custo médio por pacote, em µs, em função do lote, um painel por modelo; laranja: rasp 4; azul: rasp 5. Cada ponto traz o valor medido."))

    s.append(titulo(2, "Conclusão n.º 2 – O calor deixou de influenciar a medição"))
    s.append(p(
        "No rasp 4, a temperatura no fim das células de carga ficou entre 72 e 85 °C; 86 células passaram de 80 °C e o "
        "firmware relatou limite térmico ativo no fim de 43 delas. Por isso, na bateria do rasp 4, gastei 716 minutos "
        "só esperando a placa esfriar, e a degradação dos níveis mais pesados pode incluir um efeito térmico. No rasp "
        "5, com ventoinha, a temperatura máxima que registrei a cada segundo foi 68,3 °C, nenhuma célula terminou acima "
        "de 65 °C, o registro de throttling ficou em 0x0 em todas as 2.016 células e o relógio real do processador, "
        "lido do firmware, ficou em 2.400 MHz o tempo todo. A espera de resfriamento somou 21 minutos."
    ))
    s.append(p(
        "A ventoinha muda de degrau sozinha com a temperatura: cerca de 2.650 rpm nos perfis e cerca de 5.000 rpm com "
        "os programas de carga ligados, com picos curtos de até 7.350 rpm. A linha do tempo da sessão mostra a "
        "temperatura subindo nas etapas de níveis de carga (faixas amarelas) e voltando nas de perfis, sem tendência "
        "de alta ao longo das 13 horas, e o p95 da árvore em cada célula estável do começo ao fim. A análise de deriva "
        "confirma o que vi: a temperatura no início da célula muda o canário de CPU em 0,04% por grau, sem significância."
    ))
    s.append(figura("temperatura-ao-longo-da-sessao-rasp4-e-rasp5", "Temperatura no começo (cinza) e no fim de cada célula ao longo das duas sessões; a linha vermelha marca 80 °C. O quadro de cada painel traz a mediana, o máximo e quantas células terminaram acima de 80 °C."))
    s.append(figura("temperatura-no-fim-das-celulas-rasp4-e-rasp5", "Temperatura no fim das células por condição: rasp 4 (laranja) e rasp 5 (azul). O número sobre cada caixa é a mediana, em °C."))
    s.append(figura("linha-do-tempo-da-sessao-rasp5", "Rasp 5 ao longo da sessão: p95 da árvore em cada célula (a legenda traz a mediana por condição) e temperatura, ventoinha e potência da placa a cada segundo (o quadro traz mínimo, mediana e máximo)."))

    s.append(titulo(2, "Conclusão n.º 3 – Os programas vizinhos atrapalham pouco, exceto na disputa de memória"))
    s.append(p(
        "Com 1 pacote por chamada, ocupar os núcleos 0 e 3 a 100% piorou o p95 em 1% a 3% no rasp 5, contra 14% a 17% "
        "no rasp 4. O broker MQTT a 2.000 msg/s (taxa que obtive: 1.999 a 2.000 msg/s) custou 4% a 8%, contra 25% a 33%. "
        "Ocupar 1.536 ou 6.144 MiB de RAM sem mexer nela não muda nada além do efeito da CPU: mesmo com só 876 MiB "
        "livres no sistema, não houve swap nem morte por falta de memória."
    ))
    s.append(p(
        "O pior caso continua sendo a disputa pelo subsistema de memória e pelo cartão SD. Ele multiplica o p95 por "
        "2,2 a 3,8 no rasp 5 (random forest 2,2×, demais 3,3× a 3,8×), contra 4,9 a 6,7 no rasp 4. O canário de "
        "memória sobe o mesmo nas duas placas (1,66× e 1,67×), e o canário de CPU fica em 1,00: o núcleo 2 não perde "
        "CPU, perde acesso à memória (cache e barramento). Nesse nível, a pressão de CPU do sistema chega a 34% e a "
        "de E/S a 25%. Com lotes maiores a degradação diminui (1,1× a 2,5× com 18.925 pacotes), porque a chamada "
        "longa dilui as interrupções."
    ))
    niveis = an.tabela_niveis(d["n5"], d["n4"], d["pp5"], d["pp4"], "pt")
    s.append(tabela(niveis, "Níveis de carga nos núcleos 0 e 3, 1 pacote: degradação do p95 (faixa entre os 7 modelos) e canário de memória", [0, 1, 2, 3, 4]))
    s.append(tabela(niveis, "Níveis de carga, 1 pacote: temperatura no fim das células e células acima de 80 °C", [0, 5, 6, 7, 8]))
    s.append(figura("degradacao-do-p95-por-nivel-rasp4-e-rasp5", "Degradação do p95 de cada modelo em cada nível de carga. Em negrito, o p95 da condição dividido pelo da referência; abaixo, o IC de 95%."))

    s.append(titulo(2, "Conclusão n.º 4 – A cota de CPU passou do p95 para o p99"))
    s.append(p(
        "Nos perfis, o perfil de 1 núcleo e 1.024 MiB é igual ao sem limite (±1%) e a média cresce na proporção da "
        "cota, como no rasp 4: 2,01× a 2,04× com meio núcleo e 5,08× a 5,16× com um quinto. A cauda, porém, se "
        "comportou de outro jeito. A cota é aplicada em janelas de 100 ms: o processo roda até gastar a cota e fica "
        "parado o resto da janela, e a chamada que cai na pausa espera 50 a 80 ms. No rasp 4, a árvore levava 3,6 ms "
        "por chamada, cabiam cerca de 14 chamadas numa janela de meio núcleo e mais de 5% delas caíam numa pausa, então "
        "o p95 virava o tempo da pausa (53 ms). No rasp 5, a árvore leva 0,44 ms, cabem mais de 100 chamadas na mesma "
        "janela e menos de 1% delas esperam: o p95 fica em 0,45 a 0,48 ms e o atraso só aparece no p99 (0,68 ms com meio núcleo "
        "e 80,7 ms com um quinto)."
    ))
    s.append(p(
        "Por isso a faixa da degradação do p95 ficou mais larga no rasp 5 (1,1× a 74,6× com um quinto de núcleo): os "
        "modelos rápidos (árvore, LDA, gradient boosting) quase não mudam no p95, enquanto naive Bayes, QDA e SVM "
        "(cerca de 1 ms por chamada) chegam a 61× a 75×, porque a pausa passa de 5% das chamadas e o p95 vira 78 a "
        "81 ms. O random forest fica em 15×. A memória não foi problema: o pico do cgroup ficou em 142 a 150 MiB em "
        "todos os perfis, 59% do teto de 256 MiB no perfil mais apertado, sem swap."
    ))
    perfis = an.tabela_perfis(d["p5"], d["p4"], "pt")
    s.append(tabela(perfis, "Perfis de dispositivo, 1 pacote: média relativa e degradação do p95 (faixa entre os 7 modelos)", [0, 1, 2, 3, 4]))
    s.append(tabela(perfis, "Perfis de dispositivo, 1 pacote: cauda da árvore de decisão e pico de memória do cgroup", [0, 5, 6, 7, 8, 9, 10]))
    s.append(figura("degradacao-do-p95-por-perfil-rasp4-e-rasp5", "Degradação do p95 de cada modelo em cada perfil de dispositivo. Em negrito, o p95 do perfil dividido pelo da referência; abaixo, o IC de 95%."))
    s.append(figura("linha-do-tempo-svm-lote-18925-perfis-rasp5", "Rasp 5, SVM com 18.925 pacotes por chamada: p95, temperatura, ventoinha e potência a cada segundo de uma célula por perfil; a legenda traz as medianas de cada célula."))

    s.append(titulo(2, "Conclusão n.º 5 – Lotes sob estresse e custo de recursos"))
    s.append(p(
        "Na tabela abaixo, juntei todos os lotes. Nos níveis de CPU e MQTT a degradação fica abaixo de 13% em qualquer "
        "lote. Nos perfis com cota, os lotes grandes deixam a degradação do p95 próxima da proporção da cota (2× e "
        "5× a 10× com 18.925 pacotes), porque a chamada inteira passa a atravessar várias janelas da cota."
    ))
    s.append(tabela(an.tabela_lotes_sob_estresse(d["n5"], d["p5"], "pt"), "Rasp 5: degradação do p95 por lote em cada condição (faixa entre os 7 modelos)"))
    s.append(p(
        "A potência da placa, que li do controlador de energia (PMIC), vai de 1,8 W com um quinto de núcleo a 2,9 W "
        "medindo sem carga e a 4,3–4,7 W com os programas de carga ligados, com picos de 6,3 W. O tráfego de rede pelo "
        "Wi-Fi ficou em cerca de 0,2 kB/s em todas as condições (só o controle remoto), e o MQTT local apareceu na "
        "interface de loopback (24 kB/s a 130 msg/s e 359 kB/s a 2.000 msg/s). A memória residente do processo "
        "medido ficou em 192 a 201 MiB com até 1.024 pacotes e chegou a 207 MiB com 18.925."
    ))
    recursos = an.tabela_recursos(d["pp5"], d["rp5"], "pt")
    s.append(tabela(recursos, "Rasp 5, 1 pacote: calor, ventoinha, potência e relógio medidos a cada segundo", [0, 1, 2, 3, 4]))
    s.append(tabela(recursos, "Rasp 5, 1 pacote: ocupação dos núcleos, pressão, rede local e memória (medianas entre células; mínimos e máximos onde indicado)", [0, 5, 6, 7, 8, 9, 10]))
    s.append(figura("potencia-da-placa-por-condicao-rasp5", "Potência mediana da placa durante a medição em cada condição, 1 pacote por chamada; o número sobre cada barra é o valor em W."))
    s.append(figura("pico-de-memoria-por-modelo-rasp4-e-rasp5", "Pico de memória por modelo: cgroup no rasp 4 e no rasp 5 e memória residente do rasp 5 por lote; o número sobre cada barra é o pico em MiB."))

    s.append(titulo(1, "VALIDADE E LIMITAÇÕES"))
    s.append(p(
        "As conferências da bateria passaram. O medidor por segundo custa 0,17 µs no p95 da árvore, com IC de "
        "−0,74 a 4,02 µs, dentro do limite de 9 µs; por isso o deixei ligado em todas as células. A "
        "verificação de manipulação passou: o canário de memória sobe na ordem esperada até 1,67× no pior nível. "
        "Das 84 condições com 1 pacote, 71 têm meia-largura do p95 de até 2%."
    ))
    s.append(tabela(an.tabela_validade(d["n5"], d["p5"], d["cel5"], d["medidor"], d["manip"], d["deriva"], "pt"), "Conferências da bateria do rasp 5"))
    s.append(lista([
        "<b>Leitura post hoc:</b> como nas baterias do rasp 4, o estresse é uma análise adicional, e ainda não decidi "
        "se ele entra no artigo.",
        "<b>Comparação entre placas com protocolos parecidos, não idênticos:</b> no rasp 4, medi os níveis sem o medidor "
        "por segundo e os lotes com 30 processos e sem medidor; no rasp 5, medi tudo com o medidor ligado e 6 processos. "
        "O custo do medidor é desprezível, mas a comparação de lotes tem precisão diferente nas duas placas.",
        "<b>IC largo em parte dos lotes grandes:</b> com 200 ou 20 chamadas por processo e pausas de cota, algumas "
        "condições de 1.024 pacotes com cota têm meia-largura do p95 acima de 100%; esses p95 servem como ordem de "
        "grandeza.",
        "<b>Células curtas têm poucas amostras do medidor:</b> uma célula da árvore com 1 pacote dura cerca de 5 s; a "
        "cobertura mínima do medidor foi 58%, nas células mais curtas.",
        "<b>A cota imita um aparelho que roda e para.</b> Um processador de fato mais lento teria média parecida, mas "
        "não a cauda em degraus de 50 a 80 ms.",
        "<b>Interferência de um mesmo aparelho:</b> não medi tráfego de rede vindo de fora nem outros "
        "aparelhos; gerei o MQTT localmente.",
    ]))

    s.append(titulo(1, "CONCLUSÃO"))
    s.append(p(
        "Ao trocar o rasp 4 pelo rasp 5 com ventoinha, vi três mudanças. A latência por pacote caiu de 4 a 8 vezes com "
        "1 pacote por chamada e de 2 a 4 vezes com lotes grandes. A temperatura deixou de ser uma variável escondida: "
        "nenhuma célula teve redução de frequência, o que torna os números do rasp 5 mais limpos que os do rasp 4. E "
        "a interferência de programas vizinhos ficou pequena, salvo na disputa de memória e cartão, que ainda dobra "
        "ou quadruplica o p95. A árvore de decisão segue como o modelo mais barato em todas as condições, e o SVM "
        "como o pior para lotes grandes."
    ))
    s.append(p("<b>Principais conclusões</b>"))
    s.append(lista([
        "Rasp 5: 0,44 ms por chamada na árvore e 5,8 ms no random forest, com 1 pacote; 4× a 8× mais rápido que o rasp 4.",
        "Zero throttling e máximo de 68,3 °C em 13 horas de carga, contra 43 células com limite térmico no rasp 4.",
        "Programas nos outros núcleos custam até 8% no p95, exceto a disputa de memória e cartão (2,2× a 3,8×).",
        "Com cota de CPU, o efeito das pausas sai do p95 e vai para o p99 nos modelos rápidos; a média segue a cota.",
        "Memória de 142 a 207 MiB, folgada em todos os perfis; potência de 1,8 a 4,7 W.",
    ]))
    s.append(titulo(2, "Em linguagem simples"))
    s.append(p(
        "Testei sete programas que detectam ataques numa rede de aparelhos conectados, rodando num computador "
        "pequeno e barato, o Raspberry Pi. Troquei o modelo 4 pelo modelo 5, que tem ventoinha, e repeti os "
        "testes, agora com mais situações e anotando tudo a cada segundo: calor, ventoinha, energia, memória e rede."
    ))
    s.append(p(
        "O resultado: o computador novo responde de 4 a 8 vezes mais rápido, nunca esquentou a ponto de perder "
        "velocidade (no antigo, isso acontecia com frequência) e quase não se atrapalha quando outros programas "
        "dividem o processador com ele. O que ainda atrapalha é quando outro programa usa muito a memória e o cartão "
        "ao mesmo tempo: aí a resposta mais lenta fica de 2 a 4 vezes pior. Quando limito o programa a uma "
        "fração do processador, ele fica proporcionalmente mais lento na média, mas, como é muito rápido, a maioria "
        "das respostas ainda sai na hora, e só algumas poucas esperam a vez."
    ))
    return "".join(s)


def largura_no_relatorio(png: Path) -> int:  ## 450 pt (largura do texto), menos se a figura ficaria alta demais para uma página.
    largura, altura = struct.unpack(">II", png.read_bytes()[16:24])
    return int(min(450, 590 * largura / altura))


def montar() -> None:  ## Primeira passada cola o texto no template; a segunda aplica estilos, figuras e o índice.
    d = dados()
    with tempfile.TemporaryDirectory(dir=Path.home() / ".cache") as tmp:
        tmp = Path(tmp)
        shutil.copy(TEMPLATE, tmp / "template.odt")
        for f in (AQUI / "figuras").glob("*.png"):
            shutil.copy(f, tmp / f.name)
        cmds = [
            {"command": "select.text", "params": {"text": "Clique ou toque aqui para introduzir o texto."}},
            {"command": "text.insert", "params": {"text": TITULO}},
            "text.newParagraph",
            {"command": "text.insert", "params": {"text": SUBTITULO}},
            {"command": "caret.set", "params": {"pos": {"off": 0, "path": [35], "story": "body"}}},
            {"command": "caret.docEnd", "params": {"extend": True}},
            "text.delete",
            {"command": "para.style", "params": {"style": "Normal"}},
            {"command": "edit.paste", "params": {"html": corpo(d)}},
        ]
        (tmp / "passo1.json").write_text(json.dumps({"file": "template.odt", "commands": cmds, "save": ["passo1.docx"]}))
        wordcraft(tmp, "run", "--script", str(tmp / "passo1.json"))
        blocos = json.loads(wordcraft(tmp, "inspect", str(tmp / "passo1.docx")))["blocks"]
        cmds = []
        for b in reversed(blocos):  ## de trás para frente: legendas novas não mudam os índices que faltam
            pos = {"off": 0, "path": [b["index"]], "story": "body"}
            texto = b.get("text", "")
            if b["type"] == "table":
                cmds += [{"command": "caret.set", "params": {"pos": {"off": 0, "path": [b["index"], 0, 0, 0], "story": "body"}}},
                         {"command": "table.style", "params": {"style": "Grid Table 4 – Blue"}},
                         {"command": "table.autofit", "params": {"mode": "window"}},
                         "table.selectTable", {"command": "format.size", "params": {"size": 9}}]  # fmt: skip
            elif texto.startswith("[[FIG:"):
                nome, legenda = texto[6:-2].split("|", 1)
                fim = {"off": b["len"], "path": [b["index"]], "story": "body"}
                cmds += [{"command": "select.range", "params": {"anchor": pos, "focus": fim}}, "text.delete",
                         {"command": "para.align", "params": {"value": "center"}},
                         {"command": "insert.picture", "params": {"path": str(tmp / f"{nome}.png"), "width": largura_no_relatorio(tmp / f"{nome}.png"), "alt": legenda}},
                         {"command": "references.caption", "params": {"label": "Figura", "text": legenda, "position": "below"}}]  # fmt: skip
            elif texto in (TITULO, SUBTITULO):
                fim = {"off": b["len"], "path": [b["index"]], "story": "body"}
                cmds += [{"command": "select.range", "params": {"anchor": pos, "focus": fim}}, "format.clear", {"command": "para.style", "params": {"style": "Title" if texto == TITULO else "Subtitle"}},
                         {"command": "para.align", "params": {"value": "center"}}]  # fmt: skip
            elif b["index"] == 35:
                cmds += [{"command": "caret.set", "params": {"pos": pos}}, "para.reset", {"command": "para.style", "params": {"style": "Normal"}}]
            elif texto.startswith("¤ "):
                cmds += [{"command": "caret.set", "params": {"pos": pos}}, {"command": "para.style", "params": {"style": "Caption"}},
                         {"command": "para.keepNext", "params": {"value": True}}]  # fmt: skip
            elif texto.startswith(("§1 ", "§2 ")) and b["index"] > 33:
                estilo = "Título 1" if texto.startswith("§1") else "Título 2"
                cmds += [{"command": "caret.set", "params": {"pos": pos}}, {"command": "para.style", "params": {"style": estilo}}]
                if estilo == "Título 1":
                    cmds.append({"command": "para.pageBreakBefore", "params": {"value": True}})
        cmds += [
            {"command": "edit.replaceAll", "params": {"text": "§1 ", "with": ""}},
            {"command": "edit.replaceAll", "params": {"text": "§2 ", "with": ""}},
            {"command": "edit.replaceAll", "params": {"text": "¤ ", "with": ""}},
            {"command": "caret.set", "params": {"pos": {"off": 0, "path": [16], "story": "body"}}},
            "references.updateToc",
            {"command": "references.updateFields", "params": {"all": True}},
        ]
        (tmp / "passo2.json").write_text(json.dumps({"file": "passo1.docx", "commands": cmds, "save": ["relatorio.docx", "relatorio.pdf"]}))
        wordcraft(tmp, "run", "--script", str(tmp / "passo2.json"))
        shutil.copy(tmp / "relatorio.docx", SAIDA.with_suffix(".docx"))
        shutil.copy(tmp / "relatorio.pdf", SAIDA.with_suffix(".pdf"))
    legenda, df = TABELAS_DO_RELATORIO[2]
    tabela_como_imagem(
        df, legenda,
        "Média: tempo médio de uma chamada. p95: tempo que 95% das chamadas não ultrapassam. Meia-largura do IC: metade do "
        "intervalo de confiança de 95% do p95, em % do valor. µs: microssegundo (1 ms = 1.000 µs). Rasp 5: bateria completa "
        "de 08–09/12/2026; rasp 4: bateria de perfis de 03/12/2026. Sem carga e sem limite de CPU ou RAM.",
        AQUI / "figuras/tabela-2-latencia-por-modelo-rasp4-e-rasp5-em-portugues.png",
    )  # fmt: skip


if __name__ == "__main__":
    montar()
